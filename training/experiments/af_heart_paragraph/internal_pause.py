"""One continuous reading of the paragraph, stopped inside the comma after goodbye."""
import argparse
import json
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper
import onnxruntime as ort
import soundfile as sf

from render import ACOUSTICS, HERE, HOP, SAMPLE_RATE, TRAINING, input_feed, prosody_graph, session


def harmonic_band_filter(graph, wave, comma_start):
    """Expose the harmonic gain before it is applied to the real and imaginary filters."""
    gain = "/head/Exp_output_0"
    index, node = next((i, node) for i, node in enumerate(graph.graph.node) if gain in node.output)
    node.output[0] = "original_harmonic_gain"
    graph.graph.input.append(helper.make_tensor_value_info("harmonic_mask", TensorProto.FLOAT, [1, 301, "frames"]))
    graph.graph.node.insert(index + 1, helper.make_node(
        "Mul", ["original_harmonic_gain", "harmonic_mask"], [gain]))

    def raised_cosine(value):
        return .5 - .5 * np.cos(np.pi * np.clip(value, 0, 1))

    # /baɪ/ begins before its vowel token. Use the measured interval of this take.
    times = (np.arange(wave.size // 150 + 1) * 150 - comma_start) / SAMPLE_RATE
    strength = raised_cosine((times + .50) / .05) * raised_cosine((-times - .18) / .05)
    frequency = np.arange(301) * SAMPLE_RATE / 600
    band = raised_cosine((frequency - 850) / 250) * raised_cosine((2600 - frequency) / 400)
    mask = np.power(10, -5 * band[:, None] * strength[None, :] / 20)
    return mask[None, ...].astype(np.float32)


def smooth_source_phase(graph, f0, comma_start):
    """Interpolate cumulative phase with a continuous derivative at frame centers."""
    phase = "/head/Add_3_output_0"
    index, node = next((i, node) for i, node in enumerate(graph.graph.node) if phase in node.output)
    node.output[0] = "linear_source_phase"
    graph.graph.input.append(helper.make_tensor_value_info("phase_offset", TensorProto.FLOAT, [1, "samples"]))
    graph.graph.node.insert(index + 1, helper.make_node(
        "Add", ["linear_source_phase", "phase_offset"], [phase]))

    # The export advances by the next frame's F0 between successive centers.
    # Use monotone cubic slopes at the centers while retaining their phases.
    advance = f0[0, 1:].astype(np.float64) * HOP / SAMPLE_RATE
    slope = np.r_[advance[0], np.zeros(advance.size - 1), advance[-1]]
    previous, following = advance[:-1], advance[1:]
    same_direction = previous * following > 0
    slope[1:-1][same_direction] = (
        2 * previous[same_direction] * following[same_direction]
        / (previous[same_direction] + following[same_direction]))
    samples = np.arange(f0.size * HOP)
    position = (samples + .5) / HOP - .5
    interval = np.floor(position).astype(int).clip(0, advance.size - 1)
    t = (position - interval).clip(0, 1)
    adjustment = t * (1 - t) * (
        (1 - t) * (slope[interval] - advance[interval])
        - t * (slope[interval + 1] - advance[interval]))

    # Confine the experiment to the final diphthong and adjacent quiet frames.
    seconds = (samples - comma_start) / SAMPLE_RATE
    strength = np.minimum((seconds + .50) / .025, (-seconds - .05) / .025).clip(0, 1)
    return {"phase_offset": (adjustment * strength)[None, :].astype(np.float32)}


def render_to_pause(model_dir, reduce_harmonics=False, smooth_phase=False):
    vocab = json.loads((model_dir / "config.json").read_text())["vocab"]
    paragraph = json.loads((HERE / "input.json").read_text())["phonemes"]
    assert paragraph.endswith("ɡˌʊdbˈI.”")
    prefix = paragraph.removesuffix(".”")
    # G2P of the original text with “, pause for a moment, and walk away.” inside the quote.
    phonemes = prefix + ", pˈɔz fɔɹ ɐ mˈOmᵊnt, ænd wˈɔk əwˈA.”"
    graph = prosody_graph(model_dir / "paradee_int8.onnx", vocab)
    feed = input_feed(phonemes, vocab, soften=True)
    ort.set_seed(42)
    audio, durations = session(graph).run(None, feed)
    wave = audio[0]
    # The leading pad token precedes the first phoneme. Search only within
    # the predicted comma, then validate a 40-ms quiet window against the audio.
    comma_token = 1 + len(prefix)
    bounds = np.r_[0, np.cumsum(durations.astype(int))] * 600
    left, right = bounds[comma_token:comma_token + 2]
    half_window = round(.020 * SAMPLE_RATE)
    centers = np.arange(left + half_window, right - half_window + 1, 24)
    levels = [np.mean(wave[c-half_window:c+half_window]**2) for c in centers]
    best = centers[np.argmin(levels)]
    assert min(levels) < 10**(-60/10)
    # End at the sample nearest zero within 2 ms of the chosen center.
    cut = best - 48 + np.argmin(np.abs(wave[best-48:best+49]))
    if reduce_harmonics or smooth_phase:
        # Pin the random excitation to the control so it cannot affect this comparison.
        rng, = [node for node in graph.graph.node if node.op_type == "RandomNormalLike"]
        noise_name = rng.output[0]
        noise_info = helper.make_tensor_value_info(noise_name, TensorProto.FLOAT, [1, "samples"])
        f0_info = next(v for v in graph.graph.value_info if v.name == ACOUSTICS[1])
        graph.graph.output.extend([noise_info, f0_info])
        ort.set_seed(42)
        noise, f0 = session(graph).run([noise_name, f0_info.name], feed)
        graph.graph.output.pop()
        graph.graph.output.pop()
        graph.graph.node.remove(rng)
        graph.graph.input.append(noise_info)
        if smooth_phase:
            modification = smooth_source_phase(graph, f0, left)
        else:
            modification = {"harmonic_mask": harmonic_band_filter(graph, wave, left)}
        audio, filtered_durations = session(graph).run(
            None, {**feed, **modification, noise_name: noise})
        assert np.array_equal(filtered_durations, durations)
        filtered = audio[0]
        before = left - round(.52 * SAMPLE_RATE)
        assert np.max(np.abs(filtered[:before] - wave[:before])) < 1 / 32768
        assert abs(filtered[cut-1] - wave[cut-1]) < 1 / 32768
        wave = filtered
    assert abs(wave[cut-1]) < .001 and np.abs(wave).max() < 1
    print(f"Cut at {cut/SAMPLE_RATE:.3f} s, pause RMS {10*np.log10(min(levels)):.1f} dBFS")
    return wave[:cut]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=TRAINING / "hf/paradee-1.3")
    parser.add_argument("--out", type=Path, required=True)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--reduce-harmonics", action="store_true")
    variants.add_argument("--smooth-phase", action="store_true")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    waveform = render_to_pause(args.model_dir, args.reduce_harmonics, args.smooth_phase)
    sf.write(args.out, waveform, SAMPLE_RATE, subtype="PCM_16")
