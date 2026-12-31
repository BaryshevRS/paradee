"""Probe the main noise branch and test smoothing its gain in Paradee 1.3 D+."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
from onnx import helper

from paradee import Paradee
from paradee._smoothing import D_PLUS_SEED, _Stage, build_d_plus
from paradee.tts import INT8_13_SHA256

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parents[1] / "hf/paradee-1.3"
OUT = HERE.parents[1] / "out/there-prosody"
SAMPLE_RATE = 24000
HOP = 150
BURST_WINDOW = (3.8875, 4.025)
RANDOM = "/head/RandomNormalLike_output_0"
SHORT_NOISE = "/head/Slice_33_output_0"
TARGET = "So what's your favorite place or thing to do when you're just wandering around there?"
CHECKS = (
    "Say it back to me, then say goodbye.",
    "And where do you live now?",
    "That's Grand Theft Auto, right?",
    "I thought you left it here.",
    "Could you tell me a bit more?",
    "Please close the door.",
    "That's more than enough.",
    "She says she will be back in an hour.",
    "Wait, stop.",
    "Close your eyes and listen to the water.",
    "Can you leave it there, and bring me the blue one?",
    "You can look for another chair.",
    "The air is cold, but we'll be fine.",
    "I need the car first.",
    "The tour starts at four.",
)


def add_noise_release(model):
    """Smooth log gain in the main noise filter after falling voicing."""
    stage = _Stage(model.graph, "noise_release/")
    op, const, pool = stage.op, stage.const, stage.pool
    zero, one = "release/zero", "release/one"
    pitch = "release/pitch"

    # At 80 Hz, keep up to 175 ms of context from recently voiced speech.
    # Require falling N and quiet ahead, reusing D+'s pause prediction.
    past = pool("past_pitch", pitch, 14, 0)
    above = op("above", "Sub", past, const("voiced", 90.0))
    recent = op("recent", "Clip", op("past", "Div", above, const("range", 40.0)), zero, one)
    below = op("below", "Sub", const("edge", 90.0), pitch)
    unvoiced = op("unvoiced", "Clip", op("low", "Div", below, const("width", 70.0)), zero, one)
    slope = pool("max_slope", "release/slope", 2, 1)
    falling = op("falling", "Clip", op("down", "Neg", slope), zero, one)
    weight = op("strength", "Min", recent, unvoiced, falling, "release/near")
    tiled = op("tiled", "ConvTranspose", weight, "transition/repeat", strides=[2], output_padding=[1])
    weight = pool("weight", tiled, 2, 2, "AveragePool")

    # The 160 Hz gain envelope can alternate at 80 Hz or pulse every fourth
    # frame at 40 Hz. Two offset four-frame averages remove both components
    # at full strength while leaving a linear decay in log gain unchanged.
    main = next(node for node in model.graph.node if node.name == "/head/Mul_36")
    gain = main.input[1]
    log = op("log_gain", "Log", op("positive", "Max", gain, const("epsilon", 1e-20)))
    left = pool("left", log, 3, 0, "AveragePool")
    smooth = op("smooth", "Exp", pool("center", left, 0, 3, "AveragePool"))
    delta = op("delta", "Sub", smooth, gain)
    out = op("gain", "Add", gain, op("weighted", "Mul", delta, weight))
    stage.insert_before(main.name, {gain: out})
    return gain, out


def make_session(model, taps=()):
    model.graph.output.extend(helper.make_empty_tensor_value_info(name) for name in taps)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def mute_noise(model):
    stage = _Stage(model.graph, "probe/")
    silent = stage.op("silent", "Mul", RANDOM, stage.const("zero", 0.0))
    consumer = next(node for node in model.graph.node if RANDOM in node.input)
    stage.insert_before(consumer.name, {RANDOM: silent})
    return model


def model_inputs(phones, vocab):
    return {
        "input_ids": np.array([[0, *(vocab[c] for c in phones if c in vocab), 0]], dtype=np.int64),
        "speed": np.array([1.0], dtype=np.float32),
        "voice": np.array([0], dtype=np.int64),
    }


def level(values):
    return float(10 * np.log10(max(1e-20, np.mean(values.astype(np.float64) ** 2))))


def band_level(wave, start, end):
    section = wave[round(SAMPLE_RATE * start):round(SAMPLE_RATE * end)]
    power = np.abs(np.fft.rfft(section * np.hanning(section.size))) ** 2
    freq = np.fft.rfftfreq(section.size, 1 / SAMPLE_RATE)
    return float(10 * np.log10(max(1e-20, power[(freq >= 2000) & (freq < 6000)].sum())))


def gain_ripple(gain):
    # Compare octave-band gain curves in dB after removing a linear trend.
    first, last = round(3.8875 * SAMPLE_RATE / HOP), round(4.0125 * SAMPLE_RATE / HOP)
    f = np.fft.rfftfreq(600, 1 / SAMPLE_RATE)
    band = gain[0, (f >= 1000) & (f < 4000), first:last]
    curve = 10 * np.log10(np.mean(band.astype(np.float64) ** 2, axis=0))
    frames = np.arange(curve.size)
    delta = curve - np.polyval(np.polyfit(frames, curve, 1), frames)
    return float(np.std(delta))


def write_wave(name, wave):
    sf.write(OUT / f"{name}.wav", wave, SAMPLE_RATE, subtype="PCM_16")


def main():
    source = MODEL_DIR / "paradee_int8.onnx"
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != INT8_13_SHA256:
        raise ValueError("Expected the published Paradee 1.3 INT8 graph")
    config = json.loads((MODEL_DIR / "config.json").read_text())
    tts = Paradee(model_path=source, config_path=MODEL_DIR / "config.json", smooth_releases=False)
    feed = model_inputs(tts.phonemize(TARGET), config["vocab"])
    OUT.mkdir(parents=True, exist_ok=True)

    d_plus = build_d_plus(raw)
    candidate = onnx.load_model_from_string(d_plus)
    before, after = add_noise_release(candidate)
    onnx.checker.check_model(candidate, full_check=True)
    (OUT / "noise-release.onnx").write_bytes(candidate.SerializeToString())

    dry = make_session(onnx.load_model_from_string(d_plus), (SHORT_NOISE, RANDOM, before))
    wet = make_session(candidate, (SHORT_NOISE, RANDOM, after))
    harmonic, = make_session(mute_noise(onnx.load_model_from_string(d_plus))).run(None, feed)
    same_harmonic, = make_session(mute_noise(onnx.load(OUT / "noise-release.onnx"))).run(None, feed)
    assert np.array_equal(harmonic, same_harmonic)
    sample = slice(*(round(time * SAMPLE_RATE) for time in BURST_WINDOW))
    wave_reports = []
    for index in range(8):
        ort.set_seed(D_PLUS_SEED + index)
        dry_sample = dry.run(None, feed)
        ort.set_seed(D_PLUS_SEED + index)
        wet_sample = wet.run(None, feed)
        for unchanged in (1, 2):
            assert np.array_equal(dry_sample[unchanged], wet_sample[unchanged])

        reference, proposed = dry_sample[0][0], wet_sample[0][0]
        if index == 0:
            write_wave("there-d-plus", reference)
            write_wave("there-noise-release", proposed)
            long_noise = reference - harmonic[0] - dry_sample[1][0]
            write_wave("there-long-noise-only", long_noise)
            write_wave("there-harmonic-only", harmonic[0])
            branches = {
                "harmonic_dbfs": level(harmonic[0][sample]),
                "main_noise_dbfs": level(long_noise[sample]),
                "short_noise_dbfs": level(dry_sample[1][0][sample]),
            }
        wave_reports.append({
            "seed": D_PLUS_SEED + index,
            "delta_2_to_6_khz_db": band_level(proposed, *BURST_WINDOW) - band_level(reference, *BURST_WINDOW),
            "delta_rms_db": level(proposed[sample]) - level(reference[sample]),
            "gain_ripple_db": [gain_ripple(dry_sample[3]), gain_ripple(wet_sample[3])],
        })

    controls = []
    texts = [(str(i + 1), text, tts.phonemize(text)) for i, text in enumerate(CHECKS)]
    paragraph = json.loads((HERE / "input.json").read_text())
    texts.append(("paragraph", paragraph["text"], paragraph["phonemes"]))
    for label, text, phones in texts:
        inputs = model_inputs(phones, config["vocab"])
        reference = dry.run(["waveform"], inputs)[0][0]
        proposed = wet.run(["waveform"], inputs)[0][0]
        assert proposed.shape == reference.shape and np.isfinite(proposed).all()
        assert np.max(np.abs(proposed)) < 1
        updated = np.flatnonzero(reference != proposed)
        controls.append({
            "text": text,
            "samples": proposed.size,
            "changed_samples": int(updated.size),
            "difference_relative_db": level(proposed - reference) - level(reference),
        })
        if label in ("1", "2", "3", "5", "10", "11", "paragraph"):
            write_wave(f"control-{label}-d-plus", reference)
            write_wave(f"control-{label}-noise-release", proposed)

    report = {"branches": branches, "there": wave_reports, "controls": controls}
    (OUT / "noise-release.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
