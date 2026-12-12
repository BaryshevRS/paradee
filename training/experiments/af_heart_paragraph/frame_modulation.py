"""Measure frame-locked energy modulation and audition a 1.3 decoder intervention."""
import csv
import hashlib
import json

import numpy as np
from onnx import numpy_helper
import soundfile as sf

from ending_atlas import HERE, OUT
from labeled_releases import db, rise
from paradee._pauses import _pauses, _power_db, _windows
from pause_upsampling import ACTIVATION, POOL, SKIP, STYLE, WEIGHT, equalize_dc_response
from remaining_releases import Trace, WORD, analyze, pcm
from render import ACOUSTICS, DURATION, HOP, SAMPLE_RATE as SR, TRAINING, session

DEST = TRAINING / "out/pause-check"
X, F0 = ACOUSTICS


def modulation(audio, end, hz=40):
    """Amplitude of the energy oscillation relative to mean power over the last 75 ms."""
    start = end - 6 * HOP
    assert 0 <= start < end <= len(audio)
    power = np.square(audio[start:end], dtype=float) * np.hanning(end - start)
    carrier = np.exp(-2j * np.pi * hz * np.arange(start, end) / SR)
    return 2 * abs(power @ carrier) / max(power.sum(), 1e-16)


def remove_alternation(x):
    # At 80 fps the alternating component is at Nyquist. Subtract the fourth
    # difference / 16: unit response for constant, linear and quadratic trends.
    p = np.pad(x, ((0, 0), (0, 0), (2, 2)), mode="edge")
    return x - (p[..., :-4] - 4*p[..., 1:-3] + 6*x - 4*p[..., 3:-1] + p[..., 4:]) / 16


def local_mix(stock, trial, windows):
    result = stock.astype(float)
    allowed = np.zeros(stock.size, bool)
    for lo, hi in windows:
        span = slice(round(lo*SR), round(hi*SR))
        assert not allowed[span].any()
        allowed[span] = True
        t = np.arange(span.start, span.stop) / SR
        mix = rise((t-lo)/.025) * rise((hi-t)/.025)
        # Match the slower envelope, leaving the 25 ms oscillation free to change.
        kernel = np.hanning(4*HOP + 1)
        kernel /= kernel.sum()
        def power(y):
            return np.convolve(y[span].astype(float)**2, kernel, "full")[2*HOP:-2*HOP]
        gain = np.sqrt((power(stock)+1e-12)/(power(trial)+1e-12)).clip(.5, 2)
        result[span] += mix * (gain * trial[span] - stock[span])
    assert np.max(abs(result)) < 1 and np.array_equal(stock[~allowed], result[~allowed])
    return result


class Probe:
    def __init__(self):
        tr = self.trace = Trace()
        self.layers = session(tr.cut(["input_ids", "speed", "voice"], [ACTIVATION, SKIP]))
        self.pool = session(tr.cut([ACTIVATION, WEIGHT], [POOL]))
        self.trunk = session(tr.cut([POOL, SKIP, STYLE], [X]))
        self.weight, = [numpy_helper.to_array(t).astype(np.float32)
                        for t in tr.model.graph.initializer if t.name == WEIGHT + "_16"]

    def compare(self, text):
        tr = self.trace
        phones, stock, ref, harmonic = tr.utterance(text)
        excitation = ref[tr.noise]
        x, f0 = ref[X], ref[F0]
        def decode(features, pitch=f0):
            return tr.head.run(None, {X: features, F0: pitch, tr.noise: excitation})[0][0]

        a, skip = self.layers.run(None, {
            "input_ids": np.array([[0, *[tr.speech.vocab[c] for c in phones], 0]], np.int64),
            "speed": np.ones(1, np.float32), "voice": np.zeros(1, np.int64)})
        def features(kernel):
            up, = self.pool.run(None, {ACTIVATION: a, WEIGHT: kernel})
            return self.trunk.run(None, {POOL: up, SKIP: skip, STYLE: ref[STYLE]})[0]

        assert np.array_equal(features(self.weight), x)
        assert np.array_equal(decode(x), ref["waveform"][0])
        ph = _power_db(harmonic)
        voiced = (f0[0] > 60) & (ph > -52) & (ph > _power_db(ref["waveform"][0]-harmonic)+3)
        windows = [window for _, _, window in _windows(
            phones, ref[DURATION].astype(int), _pauses(stock), voiced) if window]
        # All three probes go back through the same unmodified vocoder. Only
        # the last one is mixed into the listening sample.
        equal_dc = decode(features(equalize_dc_response(self.weight)))
        pitch_only = decode(x, remove_alternation(f0[:, None, :])[:, 0])
        filtered = decode(remove_alternation(x))
        result = local_mix(stock, filtered, windows)
        word = list(WORD.finditer(phones))[-1]
        m = analyze(phones, stock, ref, harmonic, word)
        end = round(m["voiced_end_s"] * SR)
        region = slice(end-6*HOP, end)
        stats = {k: modulation(y, end) for k, y in dict(
            stock=stock, harmonic=harmonic, pool=equal_dc, pitch=pitch_only, raw=filtered, mixed=result).items()}
        stats.update(end=end, delta_db=db(result[region])-db(stock[region]), windows=windows)
        return pcm(stock), pcm(result), stats


def save(name, parts):
    path = DEST / f"frames-{name}.wav"
    audio = np.concatenate(parts)
    sf.write(path, audio, SR, subtype="PCM_16")
    saved, rate = sf.read(path, dtype="int16")
    assert rate == SR and np.array_equal(saved, audio)


def compare_ratings(rows):
    """Compare like words, weighting each word equally regardless of its number of pairs."""
    album = OUT.with_name("marked-endings-ten.wav")
    if not album.exists() or not album.with_suffix(".json").exists():
        return
    with (HERE/"marked_endings_ratings.csv").open() as f:
        ratings = {r["sha256"]: r["rating"] for r in csv.DictReader(f)}
    ends = {r["word"]: r["end"] for r in rows}
    pairs = {}
    for r in json.loads(album.with_suffix(".json").read_text()):
        recipe = r["recipe"]
        if recipe["method"] != "context":
            continue
        rating = ratings[r["sha256"]]
        if rating not in ("помогло", "хуже"):
            continue
        y, rate = sf.read(album, start=r["start"], stop=r["end"], dtype="int16")
        assert rate == SR and hashlib.sha256(y.tobytes()).hexdigest() == r["sha256"]
        end = ends[r["word"]]
        values = [modulation(y, end), modulation(y, end, 80), modulation(y, end-2*HOP)]
        for group in ("all", "both"):
            if group == "both" and recipe["mode"] != "both":
                continue
            samples = pairs.setdefault(group, {}).setdefault(r["word"], ([], []))
            samples[int(rating == "хуже")].append(values)
    for name, words in pairs.items():
        scores = []
        for better, worse in words.values():
            if better and worse:
                delta = np.asarray(worse)[None, :, :] - np.asarray(better)[:, None, :]
                scores.append(np.mean((1 + np.sign(delta))/2, axis=(0, 1)))
        print(name, len(scores), "words, lower in helped vs worse (40, 80, 40 earlier):",
              np.mean(scores, axis=0).round(3))


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    gap = np.zeros(round(.6*SR), np.int16)
    text = json.loads((HERE/"input.json").read_text())["text"]
    before, after, stats = Probe().compare(text)
    assert len(stats["windows"]) == 11
    save("paragraph-ab", [before, gap, after])
    save("paragraph", [after])
    rows = []
    samples = []
    atlas, rate = sf.read(OUT, dtype="int16")
    assert rate == SR
    probe = Probe()
    with (HERE/"ending_ratings.csv").open() as f:
        for row in csv.DictReader(f):
            original, trial, stats = probe.compare(row["sentence"])
            assert np.array_equal(original, atlas[int(row["start_sample"]):int(row["end_sample"])])
            word = row["word"]
            if word in ("go", "Emma", "Lisa", "chat", "wet"):
                print(word, sum(map(len, samples))/SR, (sum(map(len, samples))+len(original)+len(gap))/SR)
                samples.extend([original, gap, trial, gap])
            rows.append(dict(word=word, rating=row["rating"], **stats))
    save("five-ab", samples[:-1])
    (DEST/"frame-measures.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    compare_ratings(rows)
    for label, group in [("rough", [r for r in rows if r["rating"] not in ("чисто", "неясно")]),
                         ("clean", [r for r in rows if r["rating"] == "чисто"])]:
        print(label, len(group), {k: round(float(np.median([r[k] for r in group])), 3)
                                  for k in ("stock", "harmonic", "pool", "pitch", "raw", "mixed", "delta_db")})


if __name__ == "__main__":
    main()
