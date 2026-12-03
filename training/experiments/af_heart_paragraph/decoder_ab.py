"""Cross the released 1.1 and 1.3 INT8 text predictors and decoders on af_heart."""

import argparse
import json
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper, utils
import onnxruntime as ort
import soundfile as sf

from render import DURATION, HERE, HOP, SAMPLE_RATE, TRAINING, input_feed, prosody_graph, session


VERSIONS = ("1.1", "1.3")
FEATURES = ["/MatMul_1_output_0", "/Squeeze_output_0", "/Squeeze_1_output_0"]
OUT = TRAINING / "out/af_heart-compact/wavs"
CONTROL = OUT / "emma-lisa-full-paragraph-mid-clause.wav"


def split(model_dir, vocab):
    model = prosody_graph(model_dir / "paradee_int8.onnx", vocab)
    rng, = [node for node in model.graph.node if node.op_type == "RandomNormalLike"]
    noise = rng.output[0]
    model.graph.output.append(helper.make_tensor_value_info(noise, TensorProto.FLOAT, [1, "samples"]))
    text_inputs = [value.name for value in model.graph.input]
    voice = [name for name in text_inputs if name == "voice"]
    extractor = utils.Extractor(model)
    decoder = extractor.extract_model([*FEATURES, *voice, noise], ["waveform"])
    front = extractor.extract_model(text_inputs, [*FEATURES, DURATION])
    index, clip = next((i, node) for i, node in enumerate(front.graph.node) if DURATION in node.output)
    clip.output[0] = "predicted_durations"
    front.graph.node.insert(index + 1, helper.make_node(
        "ScatterElements", [clip.output[0], "indices", "frames"], [DURATION], axis=0))
    front.graph.input.extend([
        helper.make_tensor_value_info("indices", TensorProto.INT64, ["count"]),
        helper.make_tensor_value_info("frames", TensorProto.FLOAT, ["count"]),
    ])
    return model, session(front), session(decoder), noise


def run(model, outputs, feed):
    return model.run(outputs, {value.name: feed[value.name] for value in model.get_inputs()})


def predict(front, feed, force=None):
    indices = np.arange(force.size, dtype=np.int64) if force is not None else np.empty(0, np.int64)
    frames = force if force is not None else np.empty(0, np.float32)
    *tensors, durations = run(front, None, {**feed, "indices": indices, "frames": frames})
    frames = int(durations.sum())
    assert tensors[0].shape == (1, 512, frames)
    assert all(t.shape == (1, 2 * frames) for t in tensors[1:])
    assert all(np.isfinite(t).all() for t in tensors)
    return dict(zip(FEATURES, tensors, strict=True)), durations


def rms(wave):
    return np.sqrt(np.mean(wave.astype(np.float64) ** 2))


def decibels(ratio):
    return round(float(20 * np.log10(max(ratio, 1e-12))), 2)


def intervals(phonemes, durations):
    edges = np.r_[0, np.cumsum(durations.astype(int))] * 2 * HOP
    words = {"Emma": "ˈɛmə”,", "Lisa": "lˈisə”,", "boy": "bˈY”,", "now": "nˈW”,", "goodbye": "ɡˌʊdbˈI"}
    for word, pattern in words.items():
        start = phonemes.rindex(pattern) + 1  # Leading pad token.
        end = start + len(pattern.rstrip("”,"))
        yield word, int(edges[start]), int(edges[end])


def verify_control(wave, phonemes, durations, control):
    pcm, sr = sf.read(control, dtype="int16")
    length = pcm.size
    assert sr == SAMPLE_RATE
    assert np.array_equal(pcm, np.floor(wave[:length] * 32768).astype(np.int16))
    comma = phonemes.index(", pˈɔz") + 1
    left, right = np.cumsum(durations.astype(int))[comma - 1:comma + 1] * 2 * HOP
    assert left < length < right
    return length


def write_wave(path, wave):
    expected = np.floor(wave * 32768).astype(np.int16)
    sf.write(path, expected, SAMPLE_RATE, subtype="PCM_16")
    pcm, rate = sf.read(path, dtype="int16")
    assert rate == SAMPLE_RATE and np.array_equal(pcm, expected)


def goodbye_noise(audio, harmonics, pitch, start, end, out, control):
    # Use the first frame after the last voiced frame of the control word.
    # Both released heads use F0 > 10 to turn on harmonic excitation.
    frames = np.flatnonzero(pitch[0, start // HOP:end // HOP] > 10)
    start = start + (int(frames[-1]) + 1) * HOP
    stop = start + 9 * HOP
    assert stop <= end
    region = slice(start, stop)
    levels = {}
    for (text, decoder), wave in audio.items():
        harmonic = harmonics[text, decoder]
        levels[f"text-{text}-decoder-{decoder}"] = {
            "noise_dbfs": decibels(rms((wave - harmonic)[region])),
            "harmonics_dbfs": decibels(rms(harmonic[region])),
        }
    result = {"seconds": [start / SAMPLE_RATE, stop / SAMPLE_RATE], "levels": levels}
    if not control:
        wave = audio["1.3", "1.3"]
        noise = wave - harmonics["1.3", "1.3"]
        before = start - 96  # 4 ms to prevent a click when switching the noise branch.
        after = start + 13 * HOP
        assert after < end
        ramp = .5 - .5 * np.cos(np.linspace(0, np.pi, 96, dtype=np.float32))
        variant = wave.copy()
        variant[before:start] -= ramp * noise[before:start]
        variant[start:after] = harmonics["1.3", "1.3"][start:after]
        variant[after:after + ramp.size] -= ramp[::-1] * noise[after:after + ramp.size]
        assert np.array_equal(variant[:before], wave[:before])
        assert np.array_equal(variant[after + ramp.size:], wave[after + ramp.size:])
        path = out / "text-1.3-decoder-1.3-goodbye-noise-test.wav"
        write_wave(path, variant)
        result["diagnostic"] = {
            "file": path.name,
            "change_seconds": [before / SAMPLE_RATE, (after + ramp.size) / SAMPLE_RATE],
            "total_dbfs_before": decibels(rms(wave[region])),
            "total_dbfs_after": decibels(rms(variant[region])),
        }
    return result


def compare(split_models, phrase, vocab, out, control=None):
    feed = input_feed(phrase, vocab, soften=control is not None)
    model, front, _, noise = split_models["1.3"]
    initial, durations = predict(front, feed)
    ort.set_seed(42)
    reference, excitation = run(session(model), ["waveform", noise], feed)
    assert reference.shape == excitation.shape == (1, int(durations.sum()) * 2 * HOP)
    _, durations11 = predict(split_models["1.1"][1], feed)
    alternate, forced = predict(split_models["1.1"][1], feed, force=durations)
    assert np.array_equal(forced, durations)

    audio, harmonics = {}, {}
    for text, features in (("1.3", initial), ("1.1", alternate)):
        for version in VERSIONS:
            decoder, noise_name = split_models[version][2:]
            decoder_feed = {**features, "voice": feed["voice"]}
            wave, = run(decoder, ["waveform"], {**decoder_feed, noise_name: excitation})
            harmonic, = run(decoder, ["waveform"], {**decoder_feed, noise_name: np.zeros_like(excitation)})
            assert wave.shape == reference.shape
            assert np.isfinite(wave).all() and .001 < np.abs(wave).max() < 1
            audio[text, version] = wave[0]
            harmonics[text, version] = harmonic[0]
    assert np.array_equal(audio["1.3", "1.3"], reference[0])
    length = verify_control(reference[0], phrase, durations, control) if control else reference.size

    paths = {}
    for (text, decoder), wave in audio.items():
        label = f"text-{text}-decoder-{decoder}"
        if control:
            half_window = round(.020 * SAMPLE_RATE)
            quiet = wave[length - half_window:length + half_window]
            assert decibels(rms(quiet)) < -60
        path = out / f"{label}.wav"
        write_wave(path, wave[:length])
        paths[label] = path.name

    windows = {}
    for word, start, end in intervals(phrase, durations):
        assert end <= length
        region = slice(start, end)
        a = audio["1.3", "1.3"][region]
        b = audio["1.3", "1.1"][region]
        c = audio["1.1", "1.3"][region]
        d = audio["1.1", "1.1"][region]
        windows[word] = {
            "seconds": [start / SAMPLE_RATE, end / SAMPLE_RATE],
            "rms_difference_relative_to_13_13_db": {
                "swap_decoder_with_13_text": decibels(rms(b - a) / rms(a)),
                "swap_decoder_with_11_text": decibels(rms(d - c) / rms(a)),
                "swap_text_with_13_decoder": decibels(rms(c - a) / rms(a)),
                "swap_text_with_11_decoder": decibels(rms(d - b) / rms(a)),
            },
            "level_delta_with_13_text_db": decibels(rms(b) / rms(a)),
        }
        if word == "goodbye":
            release = goodbye_noise(audio, harmonics, initial[FEATURES[1]], start, end, out, control)
    return {
        "samples": length,
        "seconds": length / SAMPLE_RATE,
        "duration_tokens_changed_for_11": int(np.count_nonzero(durations11 != durations)),
        "duration_tokens_total": durations.size,
        "matches_published_control": bool(control),
        "files": paths,
        "goodbye_post_voicing": release,
        "words": windows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v11-dir", type=Path, default=TRAINING / "hf/paradee-1.1")
    parser.add_argument("--v13-dir", type=Path, default=TRAINING / "hf/paradee-1.3")
    parser.add_argument("--control", type=Path, default=CONTROL)
    parser.add_argument("--out", type=Path, default=OUT / "decoder-ab")
    args = parser.parse_args()
    directories = {"1.1": args.v11_dir, "1.3": args.v13_dir}
    configs = {version: json.loads((directory / "config.json").read_text())
               for version, directory in directories.items()}
    vocab = configs["1.3"]["vocab"]
    assert configs["1.1"]["vocab"] == vocab
    assert configs["1.1"]["teacher_voice"] == configs["1.3"]["voices"][0] == "af_heart"
    split_models = {version: split(directory, vocab) for version, directory in directories.items()}
    phrase = json.loads((HERE / "input.json").read_text())["phonemes"]
    assert phrase.endswith("ɡˌʊdbˈI.”")
    mid_clause = phrase.removesuffix(".”") + ", pˈɔz fɔɹ ɐ mˈOmᵊnt, ænd wˈɔk əwˈA.”"
    result = {}
    for name, text, control in (("internal-pause", mid_clause, args.control), ("period", phrase, None)):
        destination = args.out / name
        destination.mkdir(parents=True, exist_ok=True)
        result[name] = compare(split_models, text, vocab, destination, control)
    report = json.dumps(result, indent=2)
    (args.out / "report.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
