"""Keep the accepted now and reuse the exact falling goodbye in the same paragraph."""

import hashlib
import json

import numpy as np
import soundfile as sf

from now_release import OUTPUT as ACCEPTED_NOW
from pause_branches import WAVS, at_time, db, rms
from render import SAMPLE_RATE


FALLING = WAVS / "emma-lisa-full-paragraph-goodbye-falling.wav"
OUTPUT = WAVS / "emma-lisa-full-paragraph-now-and-goodbye.wav"
BASE_CLOSURE = (14.9875, 15.0000)
FALLING_CLOSURE = (14.9125, 14.9250)
ACCEPTED_NOW_HASH = "a3310761b17fd09605705cccbeb2235491094627d9d80f8210eecabc10ae2237"
FALLING_HASH = "9f86e33613292a9763276fbc0a5d6259d49e7116f458a4d644e20862ff49cf99"


def read_reference(path, expected_hash):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash, path
    waveform, rate = sf.read(path, dtype="int16")
    assert rate == SAMPLE_RATE and waveform.ndim == 1, path
    return waveform


def main():
    accepted = read_reference(ACCEPTED_NOW, ACCEPTED_NOW_HASH)
    falling = read_reference(FALLING, FALLING_HASH)
    base = at_time(*BASE_CLOSURE, SAMPLE_RATE)
    donor = at_time(*FALLING_CLOSURE, SAMPLE_RATE)
    frame_count = base.stop - base.start
    assert frame_count == donor.stop - donor.start
    overlap = np.column_stack([accepted[base], falling[donor]]).astype(np.float64)
    overlap_level = [db(rms(overlap[:, column]) / 32768) for column in range(2)]
    assert max(overlap_level) < -48
    weight = .5 - .5 * np.cos(np.linspace(0, np.pi, frame_count))

    result = np.zeros_like(accepted)
    result[:base.start] = accepted[:base.start]
    result[base] = np.rint(overlap[:, 0] + weight * (overlap[:, 1] - overlap[:, 0])).astype(np.int16)
    end = base.stop + falling.size - donor.stop
    assert end <= result.size
    result[base.stop:end] = falling[donor.stop:]
    assert np.array_equal(result[:base.start], accepted[:base.start])
    assert np.array_equal(result[base.stop:end], falling[donor.stop:])
    assert not result[end:].any()

    sf.write(OUTPUT, result, SAMPLE_RATE, subtype="PCM_16")
    saved, rate = sf.read(OUTPUT, dtype="int16")
    assert rate == SAMPLE_RATE and np.array_equal(saved, result)
    print(json.dumps({"seconds": result.size / rate, "closure_dbfs": overlap_level,
                      "shift_seconds": (base.start - donor.start) / rate,
                      "sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
