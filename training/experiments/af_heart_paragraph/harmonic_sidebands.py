"""Measure modulation around pitch-tracked harmonics in the Paradee 1.3 control."""

import json

import numpy as np
from onnx import numpy_helper, utils

from pause_branches import F0, at_time, db, rms, split_branches, trace_paragraph
from render import ACOUSTICS, HOP, SAMPLE_RATE, session


PHASE = "/head/Add_3_output_0"
SOURCE = "/head/Mul_9_output_0"
FILTER_RE = "/head/Mul_30_output_0"
FILTER_IM = "/head/Mul_33_output_0"
STFT_HOP = 150
OSCILLATOR_RATES = "onnx::Mul_4196"
WINDOWS = {
    "Emma (in speech)": (1.3000, 1.3750),
    "Emma (before comma)": (2.6375, 2.7125),
    "Lisa": (5.5125, 5.5875),
    "boy": (8.6750, 8.7500),
    "now": (11.0375, 11.1125),
    "goodbye": (15.2125, 15.2875),
}
OFFSETS = (45, 80, 115)
UPPER_BAND = 3600


def speech_band(waves):
    """Use a common smooth band limit before taking windows or decimating."""
    freq = np.fft.rfftfreq(waves.shape[0], 1 / SAMPLE_RATE)
    mask = np.sin(np.pi / 2 * np.clip((freq - 160) / 140, 0, 1)) ** 2
    mask *= np.sin(np.pi / 2 * np.clip((UPPER_BAND + 400 - freq) / 800, 0, 1)) ** 2
    return np.fft.irfft(np.fft.rfft(waves, axis=0) * mask[:, None], n=waves.shape[0], axis=0)


def orthogonal_basis(matrix):
    u, values, _ = np.linalg.svd(matrix, full_matrices=False)
    return u[:, values > values[0] * 1e-3]


def real_columns(matrix):
    return np.concatenate([matrix.real, matrix.imag], axis=1)


def measure(phase, t, signals):
    """Report levels relative to tracked carriers after projecting the carriers out."""
    phase = np.unwrap(phase.astype(np.float64) * (2 * np.pi))
    pitch = np.diff(phase) / (2 * np.pi * np.diff(t))
    assert pitch.min() > 90
    # Include every carrier that could reach the tapered band during this window.
    harmonics = np.arange(1, int((UPPER_BAND + 520) / pitch.min()) + 1)
    carriers = np.exp(1j * phase[:, None] * harmonics[None, :])
    envelope = np.linspace(-1, 1, t.size)[:, None]
    weights = np.sqrt(np.hanning(t.size))[:, None]
    slow = np.concatenate([carriers, envelope * carriers, envelope**2 * carriers], axis=1)
    base = orthogonal_basis(real_columns(slow) * weights)
    synthetic = (carriers[:, :4] @ np.array([1., .6j, -.3j, .2])).real
    modulated = synthetic * (1 + .2 * np.cos(2 * np.pi * 80 * t))
    targets = np.column_stack([signals, synthetic, modulated]) * weights
    carrier_energy = np.sum((base.T @ targets) ** 2, axis=0)
    remaining = targets - base @ (base.T @ targets)

    ratios = {}
    for offset in OFFSETS:
        delta = np.exp(2j * np.pi * offset * t[:, None])
        sidebands = real_columns(np.concatenate([carriers * delta, carriers * delta.conj()], axis=1)) * weights
        basis = orthogonal_basis(sidebands - base @ (base.T @ sidebands))
        ratio = np.sum((basis.T @ remaining) ** 2, axis=0) / carrier_energy
        ratios[offset] = [db(np.sqrt(value)) for value in ratio]
    dry, wet = ratios[80][-2:]
    assert dry < -90 and -22 < wet < -14, (dry, wet)
    return ratios, [float(pitch.min()), float(pitch.max())]


def direct_harmonics(phase, pitch, response, angular_rates):
    """Apply the same predicted filter at each harmonic, without windowed synthesis."""
    sample_index = np.arange(phase.size)
    sample_pitch = pitch[sample_index // HOP]
    frame_index = np.arange(response.shape[-1]) * STFT_HOP
    frame_pitch = np.r_[pitch.repeat(2), pitch[-1]]
    bins = np.linspace(0, SAMPLE_RATE / 2, response.shape[0])
    frames = np.arange(frame_index.size)
    result = np.zeros(phase.size)
    for k in range(1, 65):
        frequency = np.clip(k * frame_pitch, 0, bins[-1])
        below = np.searchsorted(bins, frequency, side="right").clip(1, bins.size - 1) - 1
        fraction = (frequency - bins[below]) / (bins[below + 1] - bins[below])
        coefficient = (1 - fraction) * response[below, frames] + fraction * response[below + 1, frames]
        gain = np.interp(sample_index, frame_index, coefficient)
        active = (sample_pitch > 10) & (k * sample_pitch < 11000)
        result += .1 * (gain * np.exp(1j * angular_rates[k - 1] * phase)).imag * active
    return result


def compare_synthesis(model, reference, noise, oscillator, phase, stock, real, imaginary):
    extractor = utils.Extractor(model)
    windows = session(extractor.extract_model([*ACOUSTICS, noise, FILTER_RE, FILTER_IM], ["waveform"]))
    inputs = {**{name: reference[name] for name in ACOUSTICS}, noise: np.zeros_like(reference[noise])}
    same, = windows.run(None, {**inputs, FILTER_RE: real, FILTER_IM: imaginary})
    assert np.array_equal(same[0], stock)
    unity, = windows.run(None, {**inputs, FILTER_RE: np.ones_like(real), FILTER_IM: np.zeros_like(imaginary)})
    assert rms(unity[0] - oscillator) / rms(oscillator) < 1e-3
    gain_only, = windows.run(None, {**inputs, FILTER_RE: np.hypot(real, imaginary),
                                    FILTER_IM: np.zeros_like(imaginary)})
    stored_rates, = [numpy_helper.to_array(x).astype(np.float32) for x in model.graph.initializer
                     if x.name == OSCILLATOR_RATES + "_16"]
    pitch = reference[F0][0]
    direct_unity = direct_harmonics(phase, pitch, np.ones_like(real[0]), stored_rates.ravel())
    assert rms(direct_unity - oscillator) / rms(oscillator) < 1e-3
    direct = direct_harmonics(phase, pitch, real[0] + 1j * imaginary[0], stored_rates.ravel())
    assert direct.shape == stock.shape and np.isfinite(direct).all()

    precision = session(extractor.extract_model([*ACOUSTICS, noise, OSCILLATOR_RATES], ["waveform", SOURCE]))
    same, same_source = precision.run(None, {**inputs, OSCILLATOR_RATES: stored_rates})
    assert np.array_equal(same[0], stock) and np.array_equal(same_source[0], oscillator)
    full_rates = (np.arange(1, 65, dtype=np.float32) * np.float32(2 * np.pi)).reshape(stored_rates.shape)
    exact_rate_wave, exact_rate_source = precision.run(None, {**inputs, OSCILLATOR_RATES: full_rates})
    angle_error = float(np.max(np.abs(full_rates - stored_rates)))
    return unity[0], gain_only[0], direct, exact_rate_wave[0], exact_rate_source[0], angle_error


def main():
    _, model, reference, noise = trace_paragraph()
    harmonic, _ = split_branches(model, reference, noise)
    head = utils.Extractor(model).extract_model(ACOUSTICS, [PHASE, SOURCE, FILTER_RE, FILTER_IM])
    phase, source, real, imaginary = session(head).run(None, {name: reference[name] for name in ACOUSTICS})
    full = reference["waveform"][0]
    unity, gain_only, direct, exact_wave, exact_source, angle_error = compare_synthesis(
        model, reference, noise, source[0], phase[0], harmonic, real, imaginary)
    tracks = ("oscillator", "unity_filter_istft", "gain_only_istft", "harmonic_wave", "direct_harmonics", "full_wave",
              "float32_rate_harmonic", "float32_rate_source")
    signals = speech_band(np.column_stack([source[0], unity, gain_only, harmonic, direct, full, exact_wave, exact_source]))
    report = {}
    for label, (start, end) in WINDOWS.items():
        window = at_time(start, end, SAMPLE_RATE)
        samples = np.arange(window.start, window.stop, 2)
        ratios, pitch = measure(phase[0, samples], samples / SAMPLE_RATE, signals[samples])
        report[label] = {"seconds": [start, end], "pitch_range_hz": pitch,
                         "sideband_dbc": {offset: dict(zip((*tracks, "control_unmodulated", "control_20_percent"),
                                                           levels, strict=True))
                                          for offset, levels in ratios.items()},
                         "direct_rms_relative_to_stock_db": db(rms(direct[window]) / rms(harmonic[window])),
                         "float32_rate_relative_wave_difference_db":
                             db(rms((harmonic - exact_wave)[window]) / rms(harmonic[window]))}
    print(json.dumps({"max_fp16_angular_rate_error_rad": angle_error, "windows": report}, indent=2))


if __name__ == "__main__":
    main()
