"""Resynthesize only the audible release of now in the last af_heart paragraph."""

import json

import numpy as np
from onnx import utils
import soundfile as sf

from decoder_continuity import OUTPUT as PREVIOUS, restore, scale_band_envelopes
from harmonic_sidebands import FILTER_IM, FILTER_RE
from pause_branches import WAVS, at_time, db, pcm, rms, trace_paragraph
from render import ACOUSTICS, SAMPLE_RATE, session


OUTPUT = WAVS / "emma-lisa-full-paragraph-now-release.wav"
EDIT = (11.0375, 11.1125)
AUDIBLE_RELEASE = (11.075, 11.1125)


def minimum_phase(magnitude):
    size = 2 * (magnitude.shape[1] - 1)
    cepstrum = np.fft.irfft(np.log(magnitude), n=size, axis=1)
    cepstrum[:, 1:size // 2] *= 2
    cepstrum[:, size // 2 + 1:] = 0
    response = np.exp(np.fft.rfft(cepstrum, n=size, axis=1))
    assert np.allclose(np.abs(response), magnitude, rtol=1e-10, atol=0)
    return response


def render_stable_phase(model, reference, noise, phase, stock_harmonics, previous_harmonics):
    inputs = {name: reference[name] for name in ACOUSTICS}
    extractor = utils.Extractor(model)
    taps = extractor.extract_model(ACOUSTICS, [FILTER_RE, FILTER_IM])
    real, imaginary = session(taps).run(None, inputs)
    decoder = session(extractor.extract_model([*ACOUSTICS, noise, FILTER_RE, FILTER_IM], ["waveform"]))
    inputs[noise] = np.zeros_like(reference[noise])
    check, = decoder.run(None, {**inputs, FILTER_RE: real, FILTER_IM: imaginary})
    assert np.array_equal(check[0], stock_harmonics)

    def decode(response):
        wave, = decoder.run(None, {**inputs, FILTER_RE: response.real.astype(np.float32),
                                  FILTER_IM: response.imag.astype(np.float32)})
        return wave[0]

    response = minimum_phase(np.hypot(real, imaginary).astype(np.float64))
    stable = decode(response)
    align = at_time(11.05, 11.10625, SAMPLE_RATE)
    carrier = np.exp(-2j * np.pi * phase[align].astype(np.float64))
    weights = np.hanning(carrier.size) * carrier
    delta = np.angle(np.dot(previous_harmonics[align], weights) / np.dot(stable[align], weights))
    bins = np.linspace(0, SAMPLE_RATE / 2, response.shape[1])
    # A fixed delay aligns the fundamental over the voiced release.
    unwrapped = np.unwrap(2 * np.pi * phase[align].astype(np.float64))
    mean_radians_per_second = SAMPLE_RATE * np.mean(np.diff(unwrapped))
    delay = delta / mean_radians_per_second
    response *= np.exp(2j * np.pi * bins[None, :, None] * delay)
    return decode(response)


def main():
    _, model, reference, noise = trace_paragraph()
    phase, stock_harmonics, previous_harmonics, previous = restore(model, reference, noise)
    control, rate = sf.read(PREVIOUS, dtype="int16")
    assert rate == SAMPLE_RATE and np.array_equal(pcm(previous), control)
    stable = render_stable_phase(model, reference, noise, phase, stock_harmonics, previous_harmonics)
    work = at_time(11.025, 11.175, SAMPLE_RATE)
    corrected = scale_band_envelopes(previous_harmonics[work], stable[work], .020)
    times = np.arange(work.start, work.stop) / SAMPLE_RATE
    blend = np.minimum((times - EDIT[0]) / .0275, (EDIT[1] - times) / .00625).clip(0, 1)
    blend = .5 - .5 * np.cos(np.pi * blend)
    result = previous.copy()
    result[work] += blend * (corrected - previous_harmonics[work])

    release = at_time(*AUDIBLE_RELEASE, SAMPLE_RATE)
    changed = pcm(result)
    indices = np.flatnonzero(changed != control)
    edit = at_time(*EDIT, SAMPLE_RATE)
    assert changed.shape == control.shape and indices.size > 0
    assert edit.start <= indices[0] <= indices[-1] < edit.stop
    report = {"seconds": result.size / SAMPLE_RATE,
              "pcm_change_seconds": (indices[[0, -1]] / SAMPLE_RATE).tolist(), "release_frames": []}
    frame = round(.0125 * SAMPLE_RATE)
    for start in range(release.start, release.stop, frame):
        window = slice(start, start + frame)
        original, candidate = previous[window], result[window]
        level = db(rms(candidate) / rms(original))
        difference = db(rms(candidate - original) / rms(original))
        assert abs(level) < 1 and difference > -13
        report["release_frames"].append({"seconds": start / SAMPLE_RATE,
                                         "level_delta_db": level, "relative_difference_db": difference})

    sf.write(OUTPUT, changed, SAMPLE_RATE, subtype="PCM_16")
    saved, rate = sf.read(OUTPUT, dtype="int16")
    assert rate == SAMPLE_RATE and np.array_equal(saved, changed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
