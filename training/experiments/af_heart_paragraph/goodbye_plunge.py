"""Audition the end of the full 1.3 paragraph against the approved says take."""
import csv
import hashlib
import json

import numpy as np
import onnx
import soundfile as sf

from frame_modulation import DEST, modulation
from paradee import Paradee, SAMPLE_RATE
from paradee._pauses import pcm16
from paradee._smoothing import PITCH, REFERENCE_SEED, D_PLUS_SEED, _steady_fall, smooth_releases
from paradee.tts import DURATIONS, _with_output
from pause_branches import HERE, MODEL_DIR, db, rms
from says_release import feed, sample, session


NOISE = "/head/RandomNormalLike_output_0"
GATE = "/head/Cast_9_output_0"
REFERENCE = "3c325863b8a546c8014eeb1dadc8bd7d29d41276e4dc0f0ccc5bb26d2ec52ef6"


def candidate(source):
    """Steady the final periods only when pitch collapses on an audible decay."""
    model = onnx.load_model_from_string(source)
    _steady_fall(model.graph)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString(), D_PLUS_SEED


def render(graph, seed, inputs):
    raw, = session(graph, seed).run(None, inputs)
    for name in (DURATIONS, PITCH, NOISE, GATE):
        graph = _with_output(graph, name)
    check, *controls = session(graph, seed).run(None, inputs)
    np.testing.assert_array_equal(raw, check)
    assert np.isfinite(raw).all() and np.abs(raw).max() < 1
    return raw[0], controls


def measures(y):
    # The old fixed 15.325–15.400 s window missed the last loud pulse.
    def level(a, b):
        return db(rms(y[sample(a):sample(b)]))

    def peak(hz):
        ends = range(sample(15.3325), sample(15.395) + 1, sample(.001))
        return round(float(max(modulation(y, end, hz) for end in ends)), 3)

    return dict(vowel_db=level(15.205, 15.3), spike_db=level(15.3125, 15.325),
                decay_db=level(15.3375, 15.4375), peak_40=peak(40), peak_80=peak(80),
                old_window_40=round(float(modulation(y, sample(15.4))), 3))


def save(name, pcm):
    path = DEST / (name + ".wav")
    sf.write(path, pcm, SAMPLE_RATE, subtype="PCM_16")
    saved, rate = sf.read(path, dtype="int16")
    assert rate == SAMPLE_RATE
    np.testing.assert_array_equal(saved, pcm)
    print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())


def compare(name, c, d, start=0):
    # Keep both natural decays and all silence through the last sample.
    gap = np.zeros(sample(.35), np.int16)
    save(name, np.concatenate([pcm16(c[start:]), gap, pcm16(d[start:])]))


def check_repeats(graphs, inputs):
    """Keep the same noise within each pair, varying it between runs."""
    engines = [session(*g) for g in graphs]
    for _ in range(8):
        c, d = [engine.run(None, inputs)[0][0] for engine in engines]
        np.testing.assert_array_equal(c[:sample(15.18)], d[:sample(15.18)])
        np.testing.assert_array_equal(c[sample(15.363):], d[sample(15.363):])
        before, after = measures(c), measures(d)
        for key in ("peak_40", "peak_80"):
            assert after[key] < before[key], (key, before, after)
        for key in ("vowel_db", "decay_db"):
            assert abs(after[key] - before[key]) < 1., (key, before, after)


def check_atlas(graphs, tts):
    engines = [session(*g) for g in graphs]
    changed = []
    with (HERE / "ending_ratings.csv").open() as sentences:
        for index, row in enumerate(csv.DictReader(sentences), start=1):
            inputs = feed(tts.phonemize(row["sentence"]), tts.vocab)
            c, d = [engine.run(None, inputs)[0] for engine in engines]
            assert c.shape == d.shape and np.isfinite(d).all() and np.max(np.abs(d)) < 1
            if not np.array_equal(c, d):
                changed.append((index, row["word"]))
                if row["word"] == "AI":
                    compare("ai-c-d", c[0], d[0])
    print("Atlas sentences changed", changed, "of", index)
    assert index == 90 and changed == [(1, "AI")]


def main():
    source = MODEL_DIR / "paradee_int8.onnx"
    config = MODEL_DIR / "config.json"
    assert json.loads(config.read_text())["version"] == "1.3"
    paragraph = json.loads((HERE / "input.json").read_text())
    tts = Paradee(model_path=source, config_path=config, smooth_releases=False)
    phones = tts.phonemize(paragraph["text"])
    assert phones == paragraph["phonemes"]
    inputs = feed(phones, tts.vocab)
    baseline = smooth_releases(source.read_bytes())
    graphs = [(baseline, REFERENCE_SEED), candidate(baseline)]
    c, original = render(*graphs[0], inputs)
    d, modified = render(*graphs[1], inputs)
    path = DEST / "says-c.wav"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == REFERENCE
    np.testing.assert_array_equal(pcm16(c), sf.read(path, dtype="int16")[0])
    for x, y in zip(original, modified, strict=True):
        np.testing.assert_array_equal(x, y)
    assert c.shape == d.shape == (383400,)
    np.testing.assert_array_equal(c[:sample(15.18)], d[:sample(15.18)])
    np.testing.assert_array_equal(c[sample(15.363):], d[sample(15.363):])
    before, after = measures(c), measures(d)
    print("C", before)
    print("D", after)
    assert after["peak_40"] < .5 and after["peak_80"] < .65
    assert after["old_window_40"] < .3
    for level in ("vowel_db", "decay_db"):
        assert abs(after[level] - before[level]) < 1.
    save("goodbye-d", pcm16(d))
    compare("goodbye-c-d", c, d, start=sample(13.2))
    check_repeats(graphs, inputs)
    check_atlas(graphs, tts)


if __name__ == "__main__":
    main()
