"""Probe a phase-continuity correction in Paradee 1.3's harmonic branch."""

import argparse
import json

import numpy as np
from onnx import utils
import soundfile as sf

from harmonic_sidebands import FILTER_IM, FILTER_RE, PHASE, WINDOWS, measure, speech_band
from pause_branches import WAVS, at_time, db, pcm, rms, trace_paragraph
from render import ACOUSTICS, SAMPLE_RATE, session


OUTPUT = WAVS / "emma-lisa-full-paragraph-decoder-continuity.wav"
BAND_EDGES = (400, 900, 1700, 3500, 6500)
ENVELOPE_FLOOR = 0.00005


def smooth_coefficients(values):
    padded = np.pad(values, ((0, 0), (0, 0), (1, 1)), mode="edge")
    return .25 * padded[..., :-2] + .5 * padded[..., 1:-1] + .25 * padded[..., 2:]


def scale_band_envelopes(original, stable, seconds):
    """Match the reference's energy envelopes across the frequency bands."""
    freq = np.fft.rfftfreq(original.size, 1 / SAMPLE_RATE)
    window = np.hanning(round(seconds * SAMPLE_RATE) + 1)
    window /= window.sum()
    dry, wet = np.fft.rfft(original), np.fft.rfft(stable)
    previous = np.zeros_like(freq)
    final = np.zeros(original.size)
    for edge in (*BAND_EDGES, 2 * SAMPLE_RATE):
        transition = np.clip((freq - .8 * edge) / (.4 * edge), 0, 1)
        lowpass = .5 + .5 * np.cos(np.pi * transition)
        mask = lowpass - previous
        previous = lowpass
        dry_band = np.fft.irfft(mask * dry, n=original.size)
        wet_band = np.fft.irfft(mask * wet, n=original.size)
        target = np.sqrt(np.convolve(dry_band ** 2, window, mode="same"))
        actual = np.sqrt(np.convolve(wet_band ** 2, window, mode="same"))
        correction = (target + ENVELOPE_FLOOR) / (actual + ENVELOPE_FLOOR)
        final += wet_band * correction.clip(.25, 4.)
    return final


def match_band_envelopes(original, stable):
    """Restore slow spectral envelopes after filtering the complex coefficients."""
    size = original.size
    padding = round(.050 * SAMPLE_RATE)
    final = scale_band_envelopes(np.pad(original, padding), np.pad(stable, padding), .050)
    voiced = original
    edge = round(.0125 * SAMPLE_RATE)
    power = np.r_[0., np.cumsum(voiced ** 2, dtype=np.float64)]
    index = np.arange(size)
    before = power[index + 1] - power[np.maximum(0, index + 1 - edge)]
    after = power[np.minimum(size, index + edge)] - power[index]
    level = np.sqrt(np.minimum(before, after) / edge)
    # Keep the original harmonic output in silence. This blends the correction
    # against the original branch, including its residual release.
    quiet, voiced_level = 10 ** (np.array([-54., -44.]) / 20)
    presence = np.clip((level - quiet) / (voiced_level - quiet), 0, 1)
    mix = .5 - .5 * np.cos(np.pi * presence)
    return voiced + mix * (final[padding:padding + size] - voiced)


def restore(model, reference, noise):
    """Use the stock STFT and noise generators with a stable harmonic filter."""
    extractor = utils.Extractor(model)
    taps = extractor.extract_model(ACOUSTICS, [PHASE, FILTER_RE, FILTER_IM])
    inputs = {name: reference[name] for name in ACOUSTICS}
    phase, real, imaginary = session(taps).run(None, inputs)
    decoder = session(extractor.extract_model([*ACOUSTICS, noise, FILTER_RE, FILTER_IM], ["waveform"]))
    base = {**inputs, FILTER_RE: real, FILTER_IM: imaginary}
    excitation = reference[noise]
    stock, = decoder.run(None, {**base, noise: excitation})
    assert np.array_equal(stock, reference["waveform"])
    harmonic, = decoder.run(None, {**base, noise: np.zeros_like(excitation)})
    stable, = decoder.run(None, {**inputs, noise: np.zeros_like(excitation),
                                 FILTER_RE: smooth_coefficients(real),
                                 FILTER_IM: smooth_coefficients(imaginary)})
    adjusted = match_band_envelopes(harmonic[0], stable[0])
    full = stock[0].astype(np.float64) + (adjusted - harmonic[0])
    assert full.shape == stock[0].shape and np.isfinite(full).all() and np.abs(full).max() < 1
    return phase[0], harmonic[0], adjusted, full


def report_windows(phase, original, adjusted):
    filtered = speech_band(np.column_stack([original, adjusted]))
    report = {}
    for label, (start, end) in WINDOWS.items():
        region = at_time(start, end, SAMPLE_RATE)
        t = np.arange(region.start, region.stop, 2)
        sidebands, _ = measure(phase[t], t / SAMPLE_RATE, filtered[t])
        spectrum = np.fft.rfft(np.column_stack([original[region], adjusted[region]])
                               * np.hanning(region.stop - region.start)[:, None], axis=0)
        frequency = np.fft.rfftfreq(spectrum.shape[0] * 2 - 2, 1 / SAMPLE_RATE)
        levels = []
        for low, high in zip((80, *BAND_EDGES[:-1]), BAND_EDGES, strict=True):
            bins = (frequency >= low) & (frequency < high)
            levels.append(db(rms(spectrum[bins, 1]) / rms(spectrum[bins, 0])))
        report[label] = {"seconds": [start, end], "sideband_80_dbc": sidebands[80][:2],
                         "bands_delta_db": levels,
                         "total_delta_db": db(rms(adjusted[region]) / rms(original[region]))}
    return report


def quiet_gaps(original, adjusted):
    size = round(.0125 * SAMPLE_RATE)
    original_levels = np.mean(original.reshape(-1, size) ** 2, axis=1)
    quiet = original_levels < 10 ** (-52 / 10)
    boundaries = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    gaps = []
    for start, end in zip(boundaries[::2], boundaries[1::2], strict=True):
        if end - start >= 4:
            gap = slice(start * size, end * size)
            gaps.append({"seconds": [gap.start / SAMPLE_RATE, gap.stop / SAMPLE_RATE],
                         "original_dbfs": db(rms(original[gap])), "candidate_dbfs": db(rms(adjusted[gap]))})
    return gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-probe", action="store_true", help="write one full-length candidate WAV")
    args = parser.parse_args()
    _, model, reference, noise = trace_paragraph()
    phase, harmonic, adjusted, full = restore(model, reference, noise)
    windows = report_windows(phase, harmonic, adjusted)
    gaps = quiet_gaps(reference["waveform"][0], full)
    if args.write_probe:
        expected = pcm(full)
        sf.write(OUTPUT, expected, SAMPLE_RATE, subtype="PCM_16")
        actual, rate = sf.read(OUTPUT, dtype="int16")
        assert rate == SAMPLE_RATE and np.array_equal(actual, expected)
    print(json.dumps({"seconds": full.size / SAMPLE_RATE, "windows": windows, "gaps": gaps}, indent=2))


if __name__ == "__main__":
    main()
