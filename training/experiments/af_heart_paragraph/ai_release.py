"""Revoice a falling terminal AI from stable cycles of that word in Paradee 1.3."""

import numpy as np

from render import HOP, SAMPLE_RATE


# Resolve the vowel formants below 3 kHz while retaining at least one harmonic
# per band at the local pitch of these af_heart releases.
BAND_EDGES = (*range(370, 3000, 245), 3600, 4500, 6000, 8000, 11000)
CYCLE_SIZE = 128


def falling_ai(word, durations, pitch, protected_end):
    if word is None or word.group() != "ˈAˌI":
        return None
    bounds = 2 * np.r_[0, np.cumsum(durations.astype(int))]
    start, stop = bounds[[word.start() + 1, word.end() + 1]]
    contour = pitch[0, start:stop]
    voiced = np.flatnonzero(contour >= 90)
    if not voiced.size:
        return None
    # Use the last voiced run. A separate preceding syllable can have a higher peak.
    last = voiced[-1]
    before = np.flatnonzero(contour[:last] <= 10)
    run = int(before[-1] + 1) if before.size else 0
    after = np.flatnonzero(contour[last:] <= 10)
    if not after.size:
        return None
    end = int(start + last + after[0])
    peak = int(start + run + np.argmax(contour[run:last + 1]))
    anchor = max(int(start + run) * HOP, peak * HOP - round(.065 * SAMPLE_RATE))
    if anchor < protected_end or peak * HOP - anchor < .035 * SAMPLE_RATE or end - peak < 8:
        return None
    return anchor, peak, end


def energy_envelope(wave, seconds):
    kernel = np.hanning(round(seconds * SAMPLE_RATE) + 1)
    kernel /= kernel.sum()
    return np.sqrt(np.convolve(wave * wave, kernel, mode="same"))


def pulse_shape(harmonic, phase):
    cycles = np.unwrap(phase.astype(np.float64) * (2 * np.pi)) / (2 * np.pi)
    if np.any(np.diff(cycles) <= 0):
        return None
    grid = np.arange(np.ceil(cycles[0]) * CYCLE_SIZE, np.floor(cycles[-1]) * CYCLE_SIZE) / CYCLE_SIZE
    if grid.size < 4 * CYCLE_SIZE:
        return None
    pulses = np.interp(grid, cycles, harmonic).reshape(-1, CYCLE_SIZE)
    centered = pulses - pulses.mean(axis=1, keepdims=True)
    normalized = centered / np.linalg.norm(centered, axis=1, keepdims=True).clip(min=1e-8)
    if np.median((normalized[:-1] * normalized[1:]).sum(axis=1)) < .90:
        return None
    return pulses.mean(axis=0)


def shape_vowel(pulses, original):
    """Apply the original vowel's changing energy in each frequency band."""
    dry, voiced = np.fft.rfft(original), np.fft.rfft(pulses)
    freq = np.fft.rfftfreq(original.size, 1 / SAMPLE_RATE)
    previous = np.zeros_like(freq)
    output = np.zeros_like(original)
    for edge in (*BAND_EDGES, SAMPLE_RATE):
        width = min(150, edge * .15)
        position = np.clip((freq - edge) / (2 * width) + .5, 0, 1)
        lowpass = .5 + .5 * np.cos(np.pi * position)
        band = lowpass - previous
        previous = lowpass
        reference = np.fft.irfft(dry * band, n=original.size)
        carrier = np.fft.irfft(voiced * band, n=original.size)
        gain = energy_envelope(reference, .040) / energy_envelope(carrier, .040).clip(min=1e-6)
        output += carrier * gain.clip(0, 20)
    return output


def revoice_ai(output, harmonic, pitch, phase_for_pitch, fall):
    anchor, peak, end = fall
    start_sample, end_sample = peak * HOP, end * HOP
    prefix = slice(anchor, start_sample)
    template = pulse_shape(harmonic[prefix], phase_for_pitch(pitch)[prefix])
    if template is None:
        return None

    # The source follows a two-semitone fall. Keep it running through the native
    # release so its envelope can follow even the final, quiet voiced samples.
    contour = pitch.copy()
    progress = .5 - .5 * np.cos(np.linspace(0, np.pi, end - peak))
    contour[0, peak:end] = pitch[0, peak] * np.exp2(-2 * progress / 12)
    contour[0, end:end + 10] = contour[0, end - 1]
    work = slice(max(0, start_sample - round(.12 * SAMPLE_RATE)),
                 min(output.size, end_sample + round(.12 * SAMPLE_RATE)))
    phase = phase_for_pitch(contour)[work]
    pulses = np.interp(np.mod(phase, 1) * CYCLE_SIZE, np.arange(CYCLE_SIZE + 1), np.r_[template, template[0]])
    old = harmonic[work].astype(np.float64)
    reference = output[work].astype(np.float64)
    voiced = shape_vowel(pulses, old)

    time = np.arange(work.start, work.stop) / SAMPLE_RATE
    start, stop = start_sample / SAMPLE_RATE, end_sample / SAMPLE_RATE
    weight = .5 - .5 * np.cos(np.pi * np.interp(time, [start, start + .025, stop + .0125, stop + .05],
                                               [0., 1., 1., 0.]))
    # Recover the noise/voice balance of the same word just before its pitch falls.
    residual = reference - old
    prefix_voice = harmonic[prefix].astype(np.float64)
    ratio = np.linalg.norm(output[prefix] - prefix_voice) / max(np.linalg.norm(prefix_voice), 1e-8)
    level = energy_envelope(old, .030)
    presence = np.clip((20 * np.log10(level.clip(min=1e-10)) + 53) / 12, 0, 1)
    gain = np.minimum(1, ratio * level / energy_envelope(residual, .030).clip(min=1e-8))
    noise = residual * (1 + weight * presence * (gain - 1))

    # Match the full recording's local energy while leaving the residual breath
    # alone once the original harmonic branch has decayed.
    power = energy_envelope(reference, .040) ** 2 - energy_envelope(noise, .040) ** 2
    correction = (np.sqrt(power.clip(min=0)) + 1e-5) / (energy_envelope(voiced, .040) + 1e-5)
    result = reference + weight * (voiced * correction.clip(.67, 1.8) - old) + (noise - residual)
    if not np.isfinite(result).all() or np.abs(result).max() >= 1:
        return None
    output[work] = result
    return [start, stop]
