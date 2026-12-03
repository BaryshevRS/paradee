"""Correct the saved Paradee 1.3 paragraph's goodbye after the accepted now."""

import json

import numpy as np
from onnx import utils
import soundfile as sf

from decoder_continuity import restore, scale_band_envelopes
from harmonic_sidebands import FILTER_IM, FILTER_RE, PHASE
from now_release import OUTPUT as ACCEPTED, minimum_phase
from pause_branches import F0, WAVS, at_time, db, pcm, rms, trace_paragraph
from render import ACOUSTICS, HOP, SAMPLE_RATE, session


OUTPUT = WAVS / "emma-lisa-full-paragraph-goodbye-release.wav"
VOICE_TURN = (15.2875, 15.3375)
TAIL = (15.3375, 15.45)
WORK = (15.15, 15.48)
RAMP_END_HZ = 96.


def smooth_weight(time, start, rise_end, fall_start, end):
    position = np.minimum((time - start) / (rise_end - start), (end - time) / (end - fall_start))
    return .5 - .5 * np.cos(np.pi * position.clip(0, 1))


def render_harmonics(model, reference, noise, phase, stock_harmonics, previous_harmonics):
    inputs = {name: reference[name] for name in ACOUSTICS}
    extractor = utils.Extractor(model)
    taps = extractor.extract_model(ACOUSTICS, [FILTER_RE, FILTER_IM])
    real, imaginary = session(taps).run(None, inputs)
    graph = extractor.extract_model([*ACOUSTICS, noise, FILTER_RE, FILTER_IM, PHASE], ["waveform"])
    decoder = session(graph)
    inputs[noise] = np.zeros_like(reference[noise])
    check, = decoder.run(None, {**inputs, FILTER_RE: real, FILTER_IM: imaginary, PHASE: phase[None]})
    assert np.array_equal(check[0], stock_harmonics)

    # Keep the voiced gate and the frame grid. Recompute only the oscillator's
    # phase on the last four voiced frames instead of following the F0 collapse.
    turn = at_time(*VOICE_TURN, SAMPLE_RATE)
    start_hz = float(reference[F0][0, turn.start // HOP])
    pitch = np.linspace(start_hz, RAMP_END_HZ, turn.stop - turn.start)
    stable_phase = phase.copy()
    stable_phase[turn] = phase[turn.start] + np.r_[0., np.cumsum(pitch[:-1] / SAMPLE_RATE)]

    def decode(response):
        value, = decoder.run(None, {**inputs, PHASE: stable_phase[None],
                                    FILTER_RE: response.real.astype(np.float32),
                                    FILTER_IM: response.imag.astype(np.float32)})
        return value[0]

    response = minimum_phase(np.hypot(real, imaginary).astype(np.float64))
    stable = decode(response)
    align = at_time(15.20625, 15.28125, SAMPLE_RATE)
    carrier = np.exp(-2j * np.pi * phase[align].astype(np.float64))
    weights = np.hanning(carrier.size) * carrier
    delta = np.angle(np.dot(previous_harmonics[align], weights) / np.dot(stable[align], weights))
    unwrapped = np.unwrap(2 * np.pi * phase[align].astype(np.float64))
    delay = delta / (SAMPLE_RATE * np.mean(np.diff(unwrapped)))
    frequencies = np.linspace(0, SAMPLE_RATE / 2, response.shape[1])
    response *= np.exp(2j * np.pi * frequencies[None, :, None] * delay)
    return decode(response), pitch


def correct_release(model, reference, noise, phase, stock_harmonics, previous_harmonics, previous):
    synthesized, pitch = render_harmonics(model, reference, noise, phase, stock_harmonics, previous_harmonics)
    work = at_time(*WORK, SAMPLE_RATE)
    time = np.arange(work.start, work.stop) / SAMPLE_RATE
    harmonic = previous_harmonics[work]
    adjusted = scale_band_envelopes(harmonic, synthesized[work].astype(np.float64), .025)
    rebound = smooth_weight(time, 15.308, 15.314, 15.322, 15.334)
    adjusted *= 10 ** (-4.5 * rebound / 20)
    blend = smooth_weight(time, 15.190, 15.215, VOICE_TURN[1], 15.353125)
    harmonic_change = blend * (adjusted - harmonic)

    noise_branch = previous[work] - harmonic
    window = np.hanning(HOP + 1)
    window /= window.sum()
    level = 20 * np.log10(np.sqrt(np.convolve(noise_branch ** 2, window, mode="same")).clip(min=1e-8))
    attenuation = np.maximum(level + 46., 0) * (2 / 3)
    noise_mix = smooth_weight(time, 15.330, 15.3425, 15.440, 15.463)
    noise_change = noise_branch * (10 ** (-noise_mix * attenuation / 20) - 1)
    return work, harmonic_change + noise_change, pitch


def main():
    _, model, reference, noise = trace_paragraph()
    phase, stock_harmonics, previous_harmonics, previous = restore(model, reference, noise)
    accepted, rate = sf.read(ACCEPTED, dtype="int16")
    assert rate == SAMPLE_RATE and accepted.shape == previous.shape
    work, delta, pitch = correct_release(model, reference, noise, phase, stock_harmonics, previous_harmonics, previous)
    assert np.array_equal(accepted[work], pcm(previous[work]))
    result = accepted.copy()
    result[work] = pcm(previous[work] + delta)
    changed = np.flatnonzero(result != accepted)
    assert changed.size and work.start <= changed[0] <= changed[-1] < work.stop
    raw = accepted.astype(np.float64) / 32768
    wet = result.astype(np.float64) / 32768
    tail = at_time(*TAIL, rate)
    main_vowel = at_time(15.1875, VOICE_TURN[0], rate)
    assert abs(db(rms(wet[main_vowel]) / rms(raw[main_vowel]))) < .5
    assert db(rms(wet[tail]) / rms(raw[tail])) < -3
    assert np.array_equal(result[tail.stop:], accepted[tail.stop:])
    spike = at_time(15.3125, 15.325, rate)
    report = {"seconds": result.size / rate,
              "pcm_change_seconds": (changed[[0, -1]] / rate).tolist(),
              "new_pitch_range_hz": [float(pitch.min()), float(pitch.max())],
              "vowel_level_dbfs": [db(rms(x[main_vowel])) for x in (raw, wet)],
              "voiced_spike_level_dbfs": [db(rms(x[spike])) for x in (raw, wet)],
              "noise_tail_level_dbfs": [db(rms(x[tail])) for x in (raw, wet)]}
    sf.write(OUTPUT, result, rate, subtype="PCM_16")
    saved, saved_rate = sf.read(OUTPUT, dtype="int16")
    assert saved_rate == rate and np.array_equal(saved, result)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
