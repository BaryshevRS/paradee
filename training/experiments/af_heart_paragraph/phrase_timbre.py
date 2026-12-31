"""Isolate extended harmonic smoothing from pitch and noise in the 1.3 pause trial."""
import hashlib
import json

import numpy as np
import onnx
import soundfile as sf

from paradee import Paradee
from paradee._pauses import pcm16
from paradee._smoothing import FEATURES, LEVEL, PITCH, _Stage, build_d_plus
from paradee.tts import DURATIONS, INT8_13_SHA256, SAMPLE_RATE
from pause_fall import HERE, MODEL, NOISE, OUT, PHASE, TEXT, extend_fall, session
from phrase_norm import phrase_norm


def original_harmonic_mask(model):
    """Use D+'s original mask for harmonics, keeping the expanded mask for noise."""
    stage = _Stage(model.graph, "timbre/")
    recent = stage.pool("recent", "fall/trigger", 0, 9)
    vowel = stage.op("vowel", "Min", recent, "transition/mix")
    tiled = stage.op("tiled", "ConvTranspose", vowel, "transition/repeat", strides=[2], output_padding=[1])
    weight = stage.pool("weight", tiled, 3, 3, "AveragePool")
    both = stage.op("both", "Max", "transition/weight", weight)
    stage.insert_before("transition/real_change", {"fall/both": both})
    onnx.checker.check_model(model, full_check=True)


def main():
    source = MODEL / "paradee_int8.onnx"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == INT8_13_SHA256
    speech = Paradee(model_path=source, config_path=MODEL / "config.json", smooth_releases=False)
    model = onnx.load_model_from_string(build_d_plus(source.read_bytes()))
    seed = extend_fall(model)
    seed -= phrase_norm(model, 0., full_block=True)
    reference = model.SerializeToString()
    original_harmonic_mask(model)
    taps = (DURATIONS, PITCH, LEVEL, FEATURES, NOISE, PHASE, "fall/noise/gain",
            "/head/Mul_36_output_0", "/head/Mul_39_output_0", "/head/Slice_33_output_0")
    previous = session(reference, seed, taps)
    trial = session(model.SerializeToString(), seed, taps)

    def compare(phones):
        args = {
            "input_ids": np.array([[0, *[speech.vocab[c] for c in phones if c in speech.vocab], 0]], np.int64),
            "speed": np.ones(1, np.float32),
            "voice": np.zeros(1, np.int64),
        }
        a, *original = previous.run(None, args)
        b, *updated = trial.run(None, args)
        for key, x, y in zip(taps, original, updated, strict=True):
            np.testing.assert_array_equal(x, y, err_msg=key)
        assert a.shape == b.shape and np.isfinite(b).all() and np.abs(b).max() < 1
        return a[0], b[0]

    pairs = [compare(speech.phonemize(text)) for text in TEXT]
    a, b = [pcm16(np.concatenate(parts)) for parts in zip(*pairs, strict=True)]
    OUT.mkdir(exist_ok=True, parents=True)
    prior = OUT / "phrase-block.wav"
    if prior.exists():
        np.testing.assert_array_equal(a, sf.read(prior, dtype="int16")[0])
    paragraph = json.loads((HERE / "input.json").read_text())["phonemes"]
    compare(paragraph)
    gap = np.zeros(round(.75 * SAMPLE_RATE), np.int16)
    sf.write(OUT / "timbre-ab.wav", np.concatenate([a, gap, b]), SAMPLE_RATE)
    sf.write(OUT / "timbre.wav", b, SAMPLE_RATE)


if __name__ == "__main__":
    main()
