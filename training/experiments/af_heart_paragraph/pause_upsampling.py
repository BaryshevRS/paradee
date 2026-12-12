"""Measure the 1.3 decoder's alternating noise gain at two pauses in the job2 utterance."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from onnx import numpy_helper, utils
import onnxruntime as ort
import soundfile as sf

from paradee import Paradee
from pause_branches import BURST, MAIN_GAIN, MODEL_DIR, STYLE, db, rms
from render import ACOUSTICS, HOP, SAMPLE_RATE, TRAINING, input_feed, prosody_graph, session

TEXT = "So, what tech area are you most curious about right now — like apps, computers, or maybe AI?"
SOURCE_WAV = TRAINING.parent / "job2.wav"
SOURCE_SHA256 = "7f1d5d304483e14138e9a619592e29e3594fd89f0b3e324524515b13ff26803c"
CONTEXT_TEXT = "So, what AI tech area are you most curious about right now — like apps, computers, or maybe AI?"
CONTEXT_WAV = TRAINING.parent / "job3.wav"
CONTEXT_SHA256 = "6e4872753740d49c353438be1572957506cd062c6934119de66992954dfcad4a"
WEIGHT = "vd.decode.3.pool.weight"
ACTIVATION = "/decode.3/actv/LeakyRelu_output_0"
POOL = "/decode.3/pool/ConvTranspose_output_0"
SKIP = "/Concat_9_output_0"
WINDOWS = {
    "continuous_speech": (1.900, 2.000),
    "now_vowel": (2.850, 2.950),
    "AI_transition": (5.325, 5.425),
    "AI_peak": (5.4125, 5.425),
    "AI_tail": (5.425, 5.500),
}


def equalize_dc_response(weight):
    # For a constant input the stride-2, three-tap layer alternates between
    # w[1] and w[0] + w[2]. Preserve the mean and equalize the two responses.
    adjusted = weight.copy()
    delta = (weight[..., 1] - weight[..., 0] - weight[..., 2]) / 2
    adjusted[..., 1] -= delta
    adjusted[..., 0] += delta / 2
    adjusted[..., 2] += delta / 2
    np.testing.assert_allclose(adjusted[..., 1], adjusted[..., 0] + adjusted[..., 2], atol=1e-6)
    return adjusted


def read_ai_reference():
    if sha256(SOURCE_WAV.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"{SOURCE_WAV} differs from the original AI listening reference")
    return sf.read(SOURCE_WAV, dtype="int16")


def describe_ai_wav(samples, reference, rate):
    def window(start, end):
        return slice(round(start * rate), round(end * rate))

    tail = samples[window(5.400, 5.500)].astype(np.float64) / 32768
    levels = np.sqrt(np.mean(tail.reshape(-1, HOP) ** 2, axis=1))
    peak_frame = int(np.argmax(levels))
    voiced = window(5.175, 5.400)
    remainder = window(5.500, 5.600)
    now = window(2.750, 3.350)
    voiced_rms = rms(samples[voiced])
    voiced_difference = rms(samples[voiced].astype(np.float64) - reference[voiced])
    return {
        "tail_peak_time_s": round(5.400 + peak_frame * HOP / rate, 4),
        "tail_peak_rms_dbfs": db(levels[peak_frame]),
        "tail_rms_dbfs": db(rms(tail)),
        "voiced_rms_delta_db": db(voiced_rms / rms(reference[voiced])),
        "voiced_difference_db_relative_to_reference": (
            db(voiced_difference / rms(reference[voiced])) if voiced_difference else None),
        "late_decay_rms_dbfs": db(rms(samples[remainder]) / 32768),
        "now_pcm_changed": int(np.count_nonzero(samples[now] != reference[now])),
    }


def compare_ai_contexts():
    from contextual_endings import ContextualSpeech

    cases = (
        (TEXT, SOURCE_WAV, SOURCE_SHA256, {"terminal AI": (5.400, 5.500)}),
        (CONTEXT_TEXT, CONTEXT_WAV, CONTEXT_SHA256,
         {"AI before tech": (1.050, 1.100), "tech onset": (1.100, 1.150), "terminal AI": (5.875, 5.975)}),
    )
    report = {}
    for text, path, digest, windows in cases:
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path} differs from the original listening reference")
        saved, rate = sf.read(path, dtype="int16")
        # Replay the stock decoder and verify the sampled windows against the
        # recording. Other words can have the earlier contextual edits.
        speech = ContextualSpeech(MODEL_DIR, 42)
        phones = "".join(symbol for symbol in speech.speech.phonemize(text) if symbol in speech.vocab).strip()
        features, _ = speech.features(phones)
        wave, excitation = speech.original.run(
            ["waveform", speech.noise], input_feed(phones, speech.vocab, soften=False))
        feed = dict(zip(ACOUSTICS, features, strict=True))
        harmonic, = speech.decoder.run(None, {**feed, speech.noise: np.zeros_like(excitation)})
        noise = wave - harmonic
        assert rate == SAMPLE_RATE and wave[0].shape == saved.shape
        report[path.name] = {}
        for label, (start, end) in windows.items():
            first, last = round(start * rate / HOP), round(end * rate / HOP)
            samples = slice(first * HOP, last * HOP)
            stock_pcm = np.floor(wave[0, samples] * 32768).astype(np.int32)
            pcm_delta = int(np.max(np.abs(stock_pcm - saved[samples])))
            assert pcm_delta <= 1, (path, label, pcm_delta)
            noise_rms = [rms(frame) for frame in noise[0, samples].reshape(-1, HOP)]
            peak = int(np.argmax(noise_rms))
            peak_samples = slice((first + peak) * HOP, (first + peak + 1) * HOP)
            pitch = features[1][0, first:last]
            report[path.name][label] = {
                "window_s": [start, end],
                "replay_max_pcm_delta": pcm_delta,
                "pitch_range_hz": [round(float(pitch.min()), 1), round(float(pitch.max()), 1)],
                "noise_rms_dbfs": db(rms(noise[0, samples])),
                "peak_noise_time_s": round((first + peak) * HOP / rate, 4),
                "peak_noise_rms_dbfs": db(noise_rms[peak]),
                "harmonics_at_peak_dbfs": db(rms(harmonic[0, peak_samples])),
            }
    return report


def write_ai_example(path, replay, feed, ref, gain):
    # Interpolate just the main-noise filter in the STFT frames around AI.
    # The inverse STFT itself handles the transition at both boundaries.
    times = np.arange(gain.shape[-1]) * (HOP / 2) / SAMPLE_RATE
    mix = np.interp(times, [5.30, 5.325, 5.50, 5.525], [0., 1., 1., 0.]).astype(np.float32)
    local_gain = ref[MAIN_GAIN] + mix * (gain - ref[MAIN_GAIN])
    wave, _ = replay.run(None, {**feed, MAIN_GAIN: local_gain})
    delta = (wave - ref["waveform"])[0]
    changed = np.flatnonzero(delta)
    assert changed.size and changed[0] > 5.28 * SAMPLE_RATE and changed[-1] < 5.55 * SAMPLE_RATE
    # job2 includes the previously accepted processing of "now".
    assert path.resolve() != SOURCE_WAV.resolve()
    source, rate = read_ai_reference()
    assert rate == SAMPLE_RATE and source.shape == delta.shape
    stock = np.floor(ref["waveform"][0, changed] * 32768).astype(np.int32)
    assert np.max(np.abs(stock - source[changed].astype(np.int32))) <= 1
    result = source.copy()
    result[changed] = np.floor(wave[0, changed] * 32768).astype(np.int16)
    sf.write(path, result, rate, subtype="PCM_16")
    saved, rate = sf.read(path, dtype="int16")
    np.testing.assert_array_equal(saved, result)
    different = np.flatnonzero(saved != source)
    assert rate == SAMPLE_RATE and different.size
    peak = slice(round(5.4125 * rate), round(5.425 * rate))
    print("example", path, "PCM changes (s)", different[[0, -1]] / rate,
          "peak RMS change (dB)", db(rms(saved[peak]) / rms(source[peak])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", type=Path, help="write the full job2 recording with the AI noise-gain change")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-ai", type=Path, action="append",
                            help="compare a time-aligned WAV against the original job2 (repeatable)")
    comparison.add_argument("--compare-ai-contexts", action="store_true",
                            help="measure clean and terminal AI in job2.wav and job3.wav")
    args = parser.parse_args()
    if args.compare_ai_contexts:
        print(json.dumps(compare_ai_contexts(), indent=2))
        if not args.example:
            return
    if args.compare_ai:
        reference, rate = read_ai_reference()
        report = {"reference": describe_ai_wav(reference, reference, rate), "candidates": {}}
        for path in args.compare_ai:
            samples, candidate_rate = sf.read(path, dtype="int16")
            if candidate_rate != rate or samples.shape != reference.shape:
                parser.error(f"{path} must have the same sample rate, duration and channel layout as job2.wav")
            report["candidates"][str(path)] = describe_ai_wav(samples, reference, rate)
        print(json.dumps(report, indent=2))
        if not args.example:
            return
    config_path = MODEL_DIR / "config.json"
    config = json.loads(config_path.read_text())
    assert config["version"] == "1.3" and config["voices"][0] == "af_heart"
    path = MODEL_DIR / "paradee_int8.onnx"
    speech = Paradee(version="1.3", smooth_releases=False,
                     model_path=str(path), config_path=str(config_path))
    feed = input_feed(speech.phonemize(TEXT), config["vocab"], soften=False)
    model = prosody_graph(path, config["vocab"])
    noise, = [node.output[0] for node in model.graph.node if node.op_type == "RandomNormalLike"]
    taps = [*ACOUSTICS, noise, MAIN_GAIN, BURST, POOL, ACTIVATION, SKIP, STYLE]
    info = {value.name: value for value in model.graph.value_info}
    model.graph.output.extend(info[name] for name in taps)
    ort.set_seed(42)
    names = [*taps, "waveform"]
    ref = dict(zip(names, session(model).run(names, feed), strict=True))
    extractor = utils.Extractor(model)

    def cut(inputs, outputs):
        return session(extractor.extract_model(inputs, outputs))

    # Substitute only the main-noise gain in the output graph. Harmonics,
    # noise modulation, the short-noise gain and excitation stay paired.
    pool = cut([ACTIVATION, WEIGHT], [POOL])
    trunk = cut([POOL, SKIP, STYLE], [ACOUSTICS[0]])
    predict_gain = cut([ACOUSTICS[0]], [MAIN_GAIN])
    replay = cut([*ACOUSTICS, noise, MAIN_GAIN], ["waveform", BURST])
    head_feed = {name: ref[name] for name in ACOUSTICS}
    weight, = [numpy_helper.to_array(t).astype(np.float32) for t in model.graph.initializer
               if t.name == WEIGHT + "_16"]
    harmonic, zero_burst = replay.run(None, {**head_feed, noise: np.zeros_like(ref[noise]), MAIN_GAIN: ref[MAIN_GAIN]})
    assert not zero_burst.any()
    plain_and_modulated = ref["waveform"] - harmonic - ref[BURST]

    for label, (start, end) in WINDOWS.items():
        window = slice(round(start * SAMPLE_RATE), round(end * SAMPLE_RATE))
        print(label, "stock RMS dBFS", {name: db(rms(signal[0, window])) for name, signal in
              (("harmonics", harmonic), ("main noise", plain_and_modulated), ("short noise", ref[BURST]))})

    for mode, kernel in (("stock", weight), ("equal_dc", equalize_dc_response(weight))):
        up, = pool.run(None, {ACTIVATION: ref[ACTIVATION], WEIGHT: kernel})
        feature, = trunk.run(None, {POOL: up, SKIP: ref[SKIP], STYLE: ref[STYLE]})
        gain, = predict_gain.run(None, {ACOUSTICS[0]: feature})
        if mode == "equal_dc" and args.example:
            write_ai_example(args.example, replay, {**head_feed, noise: ref[noise]}, ref, gain)
        for seed in (42, 43, 44):
            excitation = ref[noise]
            if seed != 42:
                excitation = np.random.default_rng(seed).standard_normal(excitation.shape, dtype=np.float32)
            wave, burst = replay.run(None, {**head_feed, noise: excitation, MAIN_GAIN: gain})
            if mode == "stock" and seed == 42:
                np.testing.assert_array_equal(up, ref[POOL])
                np.testing.assert_array_equal(gain, ref[MAIN_GAIN])
                np.testing.assert_array_equal(wave, ref["waveform"])
                np.testing.assert_array_equal(burst, ref[BURST])
            for label, (start, end) in WINDOWS.items():
                a, b = round(start * SAMPLE_RATE / HOP), round(end * SAMPLE_RATE / HOP)
                frame_gain = gain[0, :, 2 * a:2 * b].reshape(gain.shape[1], b - a, 2)
                levels = 10 * np.log10(np.mean(frame_gain.astype(float) ** 2, axis=(0, 2)))
                result = {"output_dbfs": db(rms(wave[0, a * HOP:b * HOP]))}
                if seed == 42 and levels.size > 1:
                    result["odd_minus_even_gain_db"] = round(float(np.mean(levels[1::2] - levels[::2])), 2)
                print(mode, seed, label, result)


if __name__ == "__main__":
    main()
