"""Trace voiced releases in the uncut af_heart paragraph with Paradee 1.3."""

import argparse
import json

import numpy as np
from onnx import helper, numpy_helper, utils
import onnxruntime as ort
import soundfile as sf

from render import ACOUSTICS, DURATION, HERE, HOP, SAMPLE_RATE, TRAINING, input_feed, prosody_graph, session


MODEL_DIR = TRAINING / "hf/paradee-1.3"
WAVS = TRAINING / "out/af_heart-compact/wavs"
CONTROL = WAVS / "decoder-ab/period/text-1.3-decoder-1.3.wav"
OUTPUT = WAVS / "emma-lisa-full-paragraph-voiced-pause-noise-test.wav"
ASR, F0, N = "/MatMul_1_output_0", ACOUSTICS[1], "/Squeeze_1_output_0"
STYLE = "/Gather_3_output_0"
TRUNK = ["/encode/Mul_output_0", *[f"/decode.{i}/Mul_output_0" for i in range(4)]]
HARMONIC_GAIN, MAIN_GAIN, SHORT_GAIN, PULSE = (
    "/head/Exp_output_0", "/head/Exp_1_output_0", "/head/Exp_2_output_0", "/head/Tanh_output_0")
FILTERS = [HARMONIC_GAIN, MAIN_GAIN, SHORT_GAIN, PULSE]
BURST = "/head/Slice_33_output_0"

# Windows selected from the full reference waveform and F0 trace. They cover
# the audible late vowels, including anticipatory voicing before token onset.
WINDOWS = {
    "Emma (in speech)": (1.3, 1.375),
    "Emma (before comma)": (2.6, 2.7375),
    "Lisa": (5.45, 5.6),
    "boy": (8.6375, 8.7625),
    "now": (11.0, 11.125),
    "goodbye": (15.1875, 15.3375),
}


def at_time(start, end, rate):
    return slice(round(start * rate), round(end * rate))


def rms(values):
    return np.sqrt(np.mean(np.abs(values).astype(np.float64) ** 2))


def db(value):
    return round(float(20 * np.log10(max(value, 1e-12))), 2)


def range_of(values):
    return [round(float(values.min()), 3), round(float(values.max()), 3)]


def pcm(wave):
    assert np.isfinite(wave).all() and np.abs(wave).max() < 1
    return np.floor(wave * 32768).astype(np.int16)


def band_rms(wave):
    spectrum = np.fft.rfft(wave * np.hanning(wave.size))
    frequencies = np.fft.rfftfreq(wave.size, 1 / SAMPLE_RATE)
    return rms(spectrum[(frequencies >= 2000) & (frequencies < 6000)])


def trace_paragraph():
    config = json.loads((MODEL_DIR / "config.json").read_text())
    assert config["version"] == "1.3" and config["voices"][0] == "af_heart"
    phonemes = json.loads((HERE / "input.json").read_text())["phonemes"]
    assert phonemes.endswith("ɡˌʊdbˈI.”")
    model = prosody_graph(MODEL_DIR / "paradee_int8.onnx", config["vocab"])
    noise = next(node.output[0] for node in model.graph.node if node.op_type == "RandomNormalLike")
    taps = ["waveform", DURATION, ASR, F0, N, STYLE, *TRUNK, *FILTERS, BURST, noise]
    info = {value.name: value for value in model.graph.value_info}
    model.graph.output.extend(info[name] for name in taps[2:])
    ort.set_seed(42)
    feed = input_feed(phonemes, config["vocab"], soften=False)
    reference = dict(zip(taps, session(model).run(taps, feed), strict=True))
    previous, rate = sf.read(CONTROL, dtype="int16")
    assert rate == SAMPLE_RATE and np.array_equal(previous, pcm(reference["waveform"][0]))
    assert previous.size == int(reference[DURATION].sum()) * 2 * HOP
    return phonemes, model, reference, noise


def split_branches(model, reference, noise_name):
    head = utils.Extractor(model).extract_model([*ACOUSTICS, noise_name], ["waveform", BURST])
    run = session(head)
    feed = {name: reference[name] for name in ACOUSTICS}
    excitation = reference[noise_name]
    harmonic, zero_burst = run.run(None, {**feed, noise_name: np.zeros_like(excitation)})
    assert not zero_burst.any()
    assert np.array_equal(reference["waveform"], run.run(None, {**feed, noise_name: excitation})[0])
    noise_tracks = []
    for noise in (excitation, np.random.default_rng(2026).standard_normal(excitation.shape, dtype=np.float32)):
        full, burst = run.run(None, {**feed, noise_name: noise})
        opposite, _ = run.run(None, {**feed, noise_name: -noise})
        assert np.max(np.abs((full + opposite) * .5 - harmonic)) < 2e-6
        noise_tracks.append((full[0] - harmonic[0] - burst[0], burst[0]))
    return harmonic[0], noise_tracks


def window_report(phonemes, reference, harmonic, noise_tracks):
    bounds = np.r_[0, np.cumsum(reference[DURATION].astype(int))] * 2 * HOP / SAMPLE_RATE
    report = {}
    for label, (start, end) in WINDOWS.items():
        audio = at_time(start, end, SAMPLE_RATE)
        frames = at_time(start, end, SAMPLE_RATE / HOP)
        h = harmonic[audio]
        report[label] = {
            "window_seconds": [start, end],
            "F0_hz": range_of(reference[F0][0, frames]),
            "N": range_of(reference[N][0, frames]),
            "harmonic_dbfs": db(rms(h)),
            "noise_relative_to_harmonic_db": [
                {"main": db(rms(main[audio]) / rms(h)), "short": db(rms(short[audio]) / rms(h)),
                 "combined_2_to_6_khz": db(band_rms((main + short)[audio]) / band_rms(h))}
                for main, short in noise_tracks
            ],
        }
    for label, text in (("Emma (in speech)", "ˈɛmə ænd"), ("Emma (before comma)", "ˈɛmə”,")):
        token = phonemes.index(text) + text.index("ə") + 1
        start, end = bounds[token:token + 2]
        report[label]["schwa_token_ms"] = round((end - start) * 1000)
    return report


def write_branch_test(reference, harmonic):
    wave = reference["waveform"][0]
    diagnostic = wave.copy()
    mask = np.zeros(wave.size, dtype=bool)
    ramp = .5 - .5 * np.cos(np.linspace(0, np.pi, 150, dtype=np.float32))
    for label, (start, end) in WINDOWS.items():
        if label == "Emma (in speech)":
            continue
        interval = at_time(start, end, SAMPLE_RATE)
        low, high = interval.start, interval.stop
        for edge, gain in ((slice(low, low + ramp.size), ramp), (slice(high - ramp.size, high), ramp[::-1])):
            diagnostic[edge] += gain * (harmonic[edge] - wave[edge])
        diagnostic[low + ramp.size:high - ramp.size] = harmonic[low + ramp.size:high - ramp.size]
        mask[interval] = True
    expected = pcm(diagnostic)
    original = pcm(wave)
    assert np.array_equal(expected[~mask], original[~mask])
    for label, (start, end) in WINDOWS.items():
        if label != "Emma (in speech)":
            interval = at_time(start, end, SAMPLE_RATE)
            assert np.count_nonzero(expected[interval] != original[interval]) > 50
    sf.write(OUTPUT, expected, SAMPLE_RATE, subtype="PCM_16")
    saved, rate = sf.read(OUTPUT, dtype="int16")
    assert rate == SAMPLE_RATE and np.array_equal(saved, expected)


def hold_normalization(trunk, norms, reference_inputs, baseline):
    """Use each InstanceNormalization layer's reference mean and variance."""
    nodes = []
    norm_inputs = dict(zip(norms, reference_inputs, strict=True))
    for node in trunk.graph.node:
        if node.name not in norm_inputs:
            nodes.append(node)
            continue
        x, scale, bias = node.input
        output = node.output[0]
        data = norm_inputs[node.name].astype(np.float64)
        epsilon, = [helper.get_attribute_value(a) for a in node.attribute if a.name == "epsilon"]
        fixed = {"mean": data.mean(axis=-1, keepdims=True),
                 "inv_std": 1 / np.sqrt(data.var(axis=-1, keepdims=True) + epsilon)}
        for name, value in fixed.items():
            trunk.graph.initializer.append(numpy_helper.from_array(value.astype(np.float32), f"{output}_{name}"))
        trunk.graph.initializer.append(numpy_helper.from_array(np.array([0, 2], np.int64), f"{output}_axes"))
        nodes.extend([
            helper.make_node("Unsqueeze", [scale, f"{output}_axes"], [f"{output}_scale"]),
            helper.make_node("Unsqueeze", [bias, f"{output}_axes"], [f"{output}_bias"]),
            helper.make_node("Sub", [x, f"{output}_mean"], [f"{output}_centered"]),
            helper.make_node("Mul", [f"{output}_centered", f"{output}_inv_std"], [f"{output}_normalized"]),
            helper.make_node("Mul", [f"{output}_normalized", f"{output}_scale"], [f"{output}_weighted"]),
            helper.make_node("Add", [f"{output}_weighted", f"{output}_bias"], [output]),
        ])
    del trunk.graph.node[:]
    trunk.graph.node.extend(nodes)
    fixed = session(trunk)
    check, = fixed.run([TRUNK[-1]], baseline)
    return fixed, check


def context_probe(model, reference):
    """Change only distant conditioning and test if the effect passes via normalization."""
    inputs = [ASR, F0, N, STYLE]
    extractor = utils.Extractor(model)
    trunk = extractor.extract_model(inputs, TRUNK)
    norm_taps = {node.name: node.input[0] for node in trunk.graph.node if node.op_type == "InstanceNormalization"}
    assert len(norm_taps) == 10
    debug = extractor.extract_model(inputs, [*TRUNK, *norm_taps.values()])
    decoder = session(debug)
    baseline = {name: reference[name] for name in inputs}
    outputs = decoder.run(None, baseline)
    stages, norm_inputs = outputs[:len(TRUNK)], outputs[len(TRUNK):]
    for value, name in zip(stages, TRUNK, strict=True):
        assert np.array_equal(value, reference[name])
    fixed, fixed_baseline = hold_normalization(trunk, norm_taps, norm_inputs, baseline)
    base = stages[-1]
    reconstruction = rms(base - fixed_baseline) / rms(base)
    assert reconstruction < 1e-5

    changed = baseline.copy()
    for name in (ASR, F0, N):
        rate = 40 if name == ASR else 80
        changed[name] = baseline[name].copy()
        changed[name][..., at_time(6, 7.5, rate)] = baseline[name][..., at_time(0, 1.5, rate)]
    changed_stages = decoder.run(TRUNK, changed)
    fixed_changed, = fixed.run([TRUNK[-1]], changed)
    filt = session(extractor.extract_model(ACOUSTICS, FILTERS))
    filter_values = {
        "baseline": [reference[name] for name in FILTERS],
        "changed": filt.run(FILTERS, {ACOUSTICS[0]: changed_stages[-1], F0: reference[F0]}),
    }
    effects = {}
    for label, (start, end) in WINDOWS.items():
        stage_deltas = []
        for i, (a, b) in enumerate(zip(stages, changed_stages, strict=True)):
            window = at_time(start, end, 80 if i == len(TRUNK) - 1 else 40)
            stage_deltas.append(db(rms((a - b)[..., window]) / rms(a[..., window])))
        window = at_time(start, end, 80)
        assert np.array_equal(fixed_changed[..., window], fixed_baseline[..., window])
        deltas = {}
        for i, (name, rate, axis) in enumerate(zip(FILTERS, (160, 160, 320, 160), (-1, -1, 1, -1), strict=True)):
            a = np.moveaxis(filter_values["baseline"][i], axis, -1)[..., at_time(start, end, rate)]
            b = np.moveaxis(filter_values["changed"][i], axis, -1)[..., at_time(start, end, rate)]
            deltas[name] = db(rms(b - a) / rms(a))
        effects[label] = {"trunk_stages_relative_difference_db": stage_deltas,
                          "final_trunk_fixed_stats_relative_difference_db":
                              db(rms((fixed_changed - fixed_baseline)[..., window]) / rms(fixed_baseline[..., window])),
                          "head_parameters_relative_difference_db": deltas}
    return {"control_reconstruction_relative_error_db": db(reconstruction), "windows": effects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-probe", action="store_true", help="write one full-length noise ablation WAV")
    args = parser.parse_args()
    phonemes, model, reference, noise = trace_paragraph()
    harmonic, noise_tracks = split_branches(model, reference, noise)
    report = {"branch_levels": window_report(phonemes, reference, harmonic, noise_tracks),
              "context_probe": context_probe(model, reference)}
    if args.write_probe:
        write_branch_test(reference, harmonic)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
