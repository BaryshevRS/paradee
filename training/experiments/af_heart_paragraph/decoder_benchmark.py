"""Descriptive engineering benchmark for Paradee 1.3 INT8, af_heart, speed 1.

Development: 90 rated sentences and the earlier listening paragraph. Freeze
one decoder before applying it to the independent 200 heldout_200 rows.
Hypothesis: removing period-two responses at both upsamplers reduces 40 and
80 Hz power pulsation throughout speech vs stock and vs C, without wiping
consonants or changing timing. Unit: one full utterance. Fixed 75 ms Hann
windows, 12.5 ms hop, all six frames voiced (stock F0 >= 90 Hz) and RMS
above -48 dBFS. Compare per-utterance medians, p90s and win counts. Require
lower median at both frequencies on >= 75% of items for each vs C, identical
lengths, durations, F0 and excitation, finite output, no clipping. Flag
utterance RMS changes over 1 dB and high-band unvoiced RMS changes over 3 dB.
Also examine level/shape changes, annotated releases and unstable pitch drops.
No formal tests (m=0), no statistical or perceptual claims. An improvement
on the development material alone does not count as generalization.
"""
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnx
import soundfile as sf

from ending_atlas import HERE, OUT, TRAINING
from paradee import Paradee, SAMPLE_RATE
from paradee._pauses import pcm16
from paradee._smoothing import FEATURES, PITCH, REFERENCE_SEED, smooth_releases
from paradee.tts import DURATIONS, INT8_13_SHA256, _with_output
from says_release import feed, session
from remaining_releases import analyze, WORD
from uniform_decoder import build, SEED, DEST
from decoder_listen import export


DIR = TRAINING / "hf/paradee-1.3"
STOCK = (DIR / "paradee_int8.onnx").read_bytes()
assert hashlib.sha256(STOCK).hexdigest() == INT8_13_SHA256
CONFIG = json.loads((DIR / "config.json").read_text())
assert CONFIG["version"] == "1.3" and CONFIG["voices"][0] == "af_heart"
NOISE = "/head/RandomNormalLike_output_0"
ATLAS_SHA = "62b865a7d745153de4f0f1cdc6b552e1318b2bffcd7b7bf3941ba41bcb52ad77"
HOP = 300
WINDOW = HOP * 6
FREQS = np.array([40, 80])
KERNEL = np.hanning(WINDOW)[:, None] * np.exp(
    -2j * np.pi * np.arange(WINDOW)[:, None] * np.r_[0, FREQS] / SAMPLE_RATE)


def atlas():
    tts = Paradee(model_path=DIR / "paradee_int8.onnx", config_path=DIR / "config.json",
                  smooth_releases=False)
    with (HERE / "ending_ratings.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 90
    return [dict(id="atlas_%03d" % int(r["number"]), phonemes=tts.phonemize(r["sentence"]), **r)
            for r in rows]


def reserved():
    rows = [json.loads(line) for line in (TRAINING / "data/heldout_200.jsonl").read_text().splitlines()]
    assert len(rows) == len({r["text"] for r in rows}) == len({r["id"] for r in rows}) == 200
    with (HERE / "ending_ratings.csv").open() as f:
        assert not {r["sentence"].casefold() for r in csv.DictReader(f)} & {r["text"].casefold() for r in rows}
    return rows


def engine(graph, seed, features=False):
    for key in (PITCH, DURATIONS, NOISE):
        graph = _with_output(graph, key)
    if features:
        graph = _with_output(graph, FEATURES)
    return session(graph, seed)


def pulsation(windows):
    coefficients = np.einsum("...i,ij->...j", windows**2, KERNEL)
    return 2 * abs(coefficients[..., 1:]) / coefficients[..., 0:1].real.clip(min=1e-20)


def levels(x):
    return 10 * np.log10(1e-15 + x)


def measure(waves, pitch, end=None, coda=None):
    assert np.isfinite(waves).all()
    frames = waves.reshape(3, -1, HOP)
    audible = levels((frames[0]**2).mean(axis=-1)) > -48.
    voiced = (pitch >= 90) & audible
    selected = np.lib.stride_tricks.sliding_window_view(voiced, 6).all(axis=1)
    whole = np.lib.stride_tricks.sliding_window_view(waves, WINDOW, axis=1)[:, ::HOP]
    assert selected.any()
    mod = pulsation(whole[:, selected])
    utterance = levels((waves**2).mean(axis=1))
    spectra = abs(np.fft.rfft(frames * np.hanning(HOP), axis=-1))**2
    # High-band unvoiced energy. If the stock model has no audible unvoiced
    # frame, leave the comparison missing instead of treating it as 0 dB.
    uv = (pitch <= 10) & audible
    result = dict(m40=np.median(mod[:, :, 0], axis=1), m80=np.median(mod[:, :, 1], axis=1),
                p90_40=np.percentile(mod[:, :, 0], 90, axis=1), p90_80=np.percentile(mod[:, :, 1], 90, axis=1),
                rms=utterance, peak=np.max(abs(waves), axis=1))
    if uv.any():
        result['unvoiced'] = levels(spectra[:, uv, 50:125].sum(axis=(1, 2)))
        result['burst'] = levels((frames[:, uv].reshape(3, -1, 75)**2).mean(axis=-1).max(axis=-1))
    # Framewise spectral-envelope distance in 11 bands, with level removed.
    bands = np.add.reduceat(spectra[:, voiced], [2, 5, 8, 12, 17, 24, 32, 44, 55, 80, 110, 140], axis=2)
    profile = levels(bands[:, :, :-1])
    shift = profile - profile[:1]
    result['shape'] = np.median(np.std(shift, axis=-1), axis=1)
    if end is not None:
        release = waves[:, end-WINDOW:end]
        result['end40'], result['end80'] = pulsation(release).T
        result['end_rms'] = levels(np.mean(release**2, axis=1))
    if coda is not None:
        part = waves[:, coda:coda+2*HOP].reshape(3, 8, 75)
        result["coda_peak"] = levels((part**2).mean(axis=-1).max(axis=-1))
    return result


def summarize(rows):
    results = {}
    for key in sorted({k for _, row in rows for k in row}):
        valid = [(identifier, row[key]) for identifier, row in rows if key in row]
        x = np.stack([value for _, value in valid])
        metrics = dict(n=len(x), median=np.median(x, axis=0).round(5).tolist())
        if key in ("m40", "m80", "p90_40", "p90_80", "end40", "end80"):
            metrics["lower_than_stock_and_C_respectively"] = (x[:, 2:] < x[:, :2]).sum(axis=0).tolist()
        elif key == "peak":
            metrics["max"] = x.max(axis=0).round(5).tolist()
        elif key != "shape":
            diff = x[:, 2:] - x[:, :2]
            metrics = {"n": len(x), "median_delta_db": np.median(diff, axis=0).round(4).tolist(),
                       "p95_abs_delta_db": np.percentile(abs(diff), 95, axis=0).round(4).tolist(),
                       "flags": {identifier: d.round(4).tolist() for (identifier, _), d in zip(valid, diff)
                                 if max(abs(d)) > (1 if key == "rms" else 3)}}
        results[key] = metrics
    return results


def release(phones, original, harmonic):
    signal, pitch, durations, noise, features = original
    ref = {"waveform": signal, PITCH: pitch, DURATIONS: durations}
    h, = harmonic.run(None, {NOISE: np.zeros_like(noise), FEATURES: features, PITCH: pitch})
    result = analyze(phones, signal[0], ref, h[0], list(WORD.finditer(phones))[-1])
    end = round(result["voiced_end_s"] * SAMPLE_RATE)
    coda = round(result["coda_probe_s"] * SAMPLE_RATE) if "coda_probe_s" in result else None
    return end, coda


def evaluate(items, trial, rated):
    # Initialize sequentially. The ORT seed is global during construction.
    engines = [engine(STOCK, 42, features=rated),
               engine(smooth_releases(STOCK), REFERENCE_SEED), engine(trial, SEED)]
    album = None
    if rated:
        model = onnx.shape_inference.infer_shapes(onnx.load_model_from_string(STOCK))
        head = onnx.utils.Extractor(model).extract_model([FEATURES, PITCH, NOISE], ["waveform"])
        harmonic = session(head.SerializeToString(), 42)
        digest = hashlib.sha256()
        if OUT.is_file():
            album, rate = sf.read(OUT, dtype="int16")
            assert rate == SAMPLE_RATE
    results = []
    examples = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, row in enumerate(items, 1):
            phones = row["phonemes"]
            assert set(phones) <= CONFIG["vocab"].keys()
            inputs = feed(phones, CONFIG["vocab"])
            calls = [pool.submit(sess.run, None, inputs) for sess in engines]
            outputs = [c.result() for c in calls]
            for control in (1, 2, 3):  # F0, durations and random excitation
                for other in outputs[1:]:
                    np.testing.assert_array_equal(outputs[0][control], other[control])
            waves = np.stack([take[0][0] for take in outputs]).astype(float)
            f = outputs[0][1][0]
            assert waves.shape[1] == len(f) * HOP == int(outputs[0][2].sum()) * 2 * HOP
            assert np.max(abs(waves)) < 1
            end = coda = None
            if rated:
                pcm = pcm16(waves[0])
                digest.update(pcm.tobytes())
                if album is not None:
                    np.testing.assert_array_equal(pcm, album[int(row["start_sample"]):int(row["end_sample"])])
                end, coda = release(phones, outputs[0], harmonic)
            metrics = measure(waves, f, end, coda)
            results.append((row["id"], metrics))
            if rated and row["rating"] == "чисто":
                if abs(metrics["end_rms"][2] - metrics["end_rms"][0]) > 3:
                    for wave in waves:
                        examples.extend([pcm16(wave), np.zeros(SAMPLE_RATE // 2, np.int16)])
            if i % 50 == 0:
                print(row["id"], flush=True)
    if rated:
        assert digest.hexdigest() == ATLAS_SHA
        if examples:
            export("uniform-level-check", np.concatenate(examples[:-1]))
    return results


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    t = np.arange(WINDOW) / SAMPLE_RATE
    pulse = np.sqrt(1 + .5 * np.cos(2 * np.pi * 40 * t))
    np.testing.assert_allclose(pulsation(pulse), [.5, 0], atol=.001)
    np.testing.assert_allclose(pulsation(np.sqrt(1 + .5 * np.cos(2 * np.pi * 80 * t))), [0, .5], atol=.001)
    np.testing.assert_allclose(pulsation(np.ones(WINDOW)), [0, 0], atol=.001)
    trial = build(STOCK)
    items = atlas()
    rows = evaluate(items, trial, True)
    result = {"descriptive_only": True, "models": ["stock", "C", "uniform"],
              "deltas": ["uniform minus stock", "uniform minus C"],
              "sha256": hashlib.sha256(trial).hexdigest(), "atlas": summarize(rows)}
    groups = {"clean": [], "reported": [], "unclear": []}
    for item, row in zip(items, rows, strict=True):
        group = {"чисто": "clean", "неясно": "unclear"}.get(item["rating"], "reported")
        groups[group].append(row)
    assert [len(r) for r in groups.values()] == [51, 26, 13]
    result.update({k: summarize(group) for k, group in groups.items()})
    result["heldout"] = summarize(evaluate(reserved(), trial, False))
    result["passes_modulation_check"] = all(
        result["heldout"][k]["lower_than_stock_and_C_respectively"][1] >= 150
        for k in ("m40", "m80"))
    (DEST / "uniform-metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(DEST / "uniform-metrics.json")


if __name__ == "__main__":
    main()
