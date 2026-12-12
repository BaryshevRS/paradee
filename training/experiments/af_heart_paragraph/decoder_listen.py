"""Generate complete 1.3 test passages using the public Python entry point."""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

from paradee import Paradee, SAMPLE_RATE
from paradee._pauses import pcm16
from paradee._smoothing import REFERENCE_SEED
from uniform_decoder import build, MODEL, OUTPUT, SEED, DEST


PASSAGES = (
    "Have you ever missed the last train? I did, on a freezing Friday night. "
    "I called my sister, bought a cup of tea, and waited by the clock.",
    "The first thing I noticed was the silence. Then a window opened upstairs. "
    "Someone laughed, a dog barked twice, and the lights came on.",
    "Take the blue cup, put it on the kitchen table, and tell me which one you would choose. "
    "The tall one on the left? That's my favorite too.",
)
PARAGRAPH = json.loads(Path(__file__).with_name("input.json").read_text())


def export(name, pcm):
    path = DEST / (name + ".wav")
    sf.write(path, pcm, SAMPLE_RATE, subtype="PCM_16")
    saved, rate = sf.read(path, dtype="int16")
    assert rate == SAMPLE_RATE
    np.testing.assert_array_equal(saved, pcm)
    print(path.name, round(len(pcm)/SAMPLE_RATE, 3), hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    OUTPUT.write_bytes(build(MODEL.read_bytes()))
    takes = []
    for model, seed in [(MODEL, REFERENCE_SEED), (OUTPUT, SEED)]:
        ort.set_seed(seed)
        tts = Paradee(model_path=model, config_path=MODEL.with_name("config.json"))
        waves = [tts(s) for s in (PARAGRAPH["text"], *PASSAGES)]
        assert all(np.isfinite(y).all() and np.abs(y).max() < 1 for y in waves)
        takes.append([pcm16(y) for y in waves])
    c, trial = takes
    np.testing.assert_array_equal(c[0], sf.read(DEST / "says-c.wav", dtype="int16")[0])
    assert [len(y) for y in c] == [len(y) for y in trial]
    gap = np.zeros(round(.5 * SAMPLE_RATE), np.int16)
    export("uniform-paragraph", trial[0])
    export("uniform-new", np.concatenate(trial[1:]))
    pairs = []
    start = 0
    for before, after in zip(c[1:], trial[1:], strict=True):
        print("C then uniform", start / SAMPLE_RATE, (start + len(before) + len(gap)) / SAMPLE_RATE)
        start += len(before) + len(after) + 2 * len(gap)
        pairs.extend([before, gap, after, gap])
    export("uniform-new-ab", np.concatenate(pairs[:-1]))


if __name__ == "__main__":
    main()
