"""Combine D's phase and gain changes with the C+ source bound in Paradee 1.3."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import numpy as np
import soundfile as sf

from clean_listen import coloration, evaluate, render_passages
from clean_source import build, DEST
from decoder_benchmark import atlas, reserved, CONFIG, STOCK
from decoder_listen import export, PARAGRAPH
from goodbye_plunge import candidate, measures, sample
from paradee._pauses import pcm16
from paradee._smoothing import REFERENCE_SEED, smooth_releases
from says_release import feed, session


def main():
    assert CONFIG["version"] == "1.3"
    DEST.mkdir(parents=True, exist_ok=True)
    c = smooth_releases(STOCK), REFERENCE_SEED
    plus = build(STOCK), REFERENCE_SEED
    d = candidate(c[0])
    combined = candidate(plus[0])
    assert combined[1] == d[1]
    (DEST / "paradee_int8_d_plus.onnx").write_bytes(combined[0])
    graphs = [c, plus, d, combined]
    names = ["C", "C+", "D", "D+"]
    takes = render_passages(graphs)
    report = dict(seed=combined[1], sha256=hashlib.sha256(combined[0]).hexdigest(),
                  listening=coloration(takes, names))
    for take, filename in zip(takes[:3], ["says-c", "c-plus-paragraph", "goodbye-d"], strict=True):
        np.testing.assert_array_equal(pcm16(take[0][0]), sf.read(DEST / (filename + ".wav"), dtype="int16")[0])
    for take in takes[1:]:
        for (ref, pitch, _), (wave, f, _) in zip(takes[0], take, strict=True):
            np.testing.assert_array_equal(pitch, f)
            assert ref.shape == wave.shape
    export("d-plus-paragraph", pcm16(takes[-1][0][0]))
    export("d-plus-passages", pcm16(np.concatenate([v[0] for v in takes[-1][1:]])))
    clips = [pcm16(t[0][0][sample(13.2):]) for t in takes[1:]]
    gap = np.zeros(sample(.5), np.int16)
    export("cplus-d-dplus", np.concatenate([clips[0], gap, clips[1], gap, clips[2]]))
    print(report, flush=True)
    engines = [session(*g) for g in graphs[1:]]
    inputs = feed(PARAGRAPH["phonemes"], CONFIG["vocab"])
    repeats = []
    for _ in range(8):
        waves = [e.run(None, inputs)[0][0] for e in engines]
        np.testing.assert_array_equal(waves[0][:sample(15.18)], waves[2][:sample(15.18)])
        np.testing.assert_array_equal(waves[0][sample(15.363):], waves[2][sample(15.363):])
        repeats.append(dict(zip(names[1:], map(measures, waves), strict=True)))
    report["repeats"] = repeats
    with ThreadPoolExecutor(2) as pool:
        for label, rows in (("atlas", atlas()), ("heldout", reserved())):
            report[label] = evaluate(rows, [c, combined], pool)
            print(label, report[label], flush=True)
    (DEST / "d-plus-check.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
