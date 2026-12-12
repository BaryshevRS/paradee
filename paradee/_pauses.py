"""Local vowel resynthesis for Paradee 1.3 INT8 af_heart, at normal speed."""
from concurrent.futures import ThreadPoolExecutor
import re

import numpy as np
import onnx
from onnx import TensorProto, helper, shape_inference, utils
import onnxruntime as ort

from .tts import DURATIONS, MAX_PHONEMES, SAMPLE_RATE

HOP = 300  # Two acoustic frames per 25 ms duration frame.
FRAME = HOP / SAMPLE_RATE
FEATURES = "/decode.3/Mul_output_0"
PITCH = "/Squeeze_output_0"
WORD = re.compile(r'[^\s,.!?;:…—“”"()]+')
VOWELS = "AIOWYiuæɑəɛɪʊʌɔɜᵻɐᵊɚ"
SUFFIX = " tədˈA."  # af_heart phonemes for " today."


def pcm16(audio):
    return np.floor(audio.astype(float) * 32768).clip(-32768, 32767).astype("<i2")


def _power_db(signal):
    return 10 * np.log10(1e-16 + np.mean(signal.reshape(-1, HOP).astype(float)**2, axis=1))


def _pauses(stock):
    quiet = _power_db(stock) < -52
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2) if b - a >= 6]


def _voicing(phones, word, edges, voiced):
    """Last contiguous run of at least three harmonic-dominant frames near the vowel."""
    vowels = [i + 1 for i in range(word.start(), word.end()) if phones[i] in VOWELS]
    if not vowels:
        return None, None, ""
    vowel = vowels[-1]
    coda = phones[vowel:word.end()]
    following = WORD.search(phones, word.end())
    limit = edges[following.start() + 1] if following else len(voiced)
    lo = max(0, edges[word.start() + 1] - 6, edges[vowel] - 14)
    hi = min(limit, edges[vowel + 1] + 1)
    active = np.flatnonzero(voiced[lo:hi]) + lo
    runs = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
    for run in reversed(runs):
        if len(run) >= 3:
            return run[-6:][0] / 80, (run[-1] + 1) / 80, coda
    return None, None, coda


def _windows(phones, durations, pauses, voiced):
    edges = 2 * np.r_[0, np.cumsum(durations)]
    words = [w for w in WORD.finditer(phones) if any(c.isalpha() for c in w.group())]
    # A final stop may have both a quiet closure and a trailing pause with
    # only one 12.5 ms burst between them. Align the pair as one boundary
    # at the closure, so the first gap cannot exclude the preceding vowel.
    if len(pauses) >= 2 and words and words[-1].group().endswith(("p", "t", "k")):
        closure, burst = pauses[-2]
        tail, end = pauses[-1]
        last = words[-1]
        if (end == len(voiced) and tail == burst + 1 and
                edges[last.start() + 1] < closure < tail < edges[last.end() + 1]):
            pauses = [*pauses[:-2], (closure, end)]
    last_gap = 0
    for start, end in pauses:
        if start == 0:
            last_gap = end
            continue
        candidates = [w for w in words if edges[w.start() + 1] < start
                      and start - 6 <= edges[w.end() + 1] <= end + 4 and edges[w.end() + 1] > last_gap]
        pause = start * FRAME
        word = min(candidates, key=lambda w: abs(edges[w.end() + 1] - start), default=None)
        if word is None:
            yield pause, None, None
            last_gap = end
            continue
        # A reduced word ("it" in "say it back") can fit entirely in a quiet
        # gap. Leave the connected phrase intact in that case.
        if any(start <= edges[w.start() + 1] < edges[w.end() + 1] <= end for w in words):
            yield pause, word, None
            continue
        begin, stop, coda = _voicing(phones, word, edges, voiced)
        if begin is None:
            begin = pause - .075
        lo = max(last_gap * FRAME, (edges[word.start() + 1] - 6) * FRAME, begin - .07, 0.)
        hi = min(edges[word.end() + 1] * FRAME, pause)
        # Keep the release of an obstruent. Sonorants can carry the glide.
        if stop is not None and any(c not in "lmnrɹŋjw" for c in coda):
            hi = min(hi, stop + FRAME)
        last_gap = end
        yield pause, word, (lo, hi) if hi - lo > .025 else None


def _rise(t):
    return .5 - .5 * np.cos(np.pi * np.clip(t, 0, 1))


def _session(graph):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(graph.SerializeToString(), options, providers=["CPUExecutionProvider"])


class PauseRepair:
    def __init__(self, path, vocab):
        self.vocab = vocab
        model = shape_inference.infer_shapes(onnx.load(path))
        noise, = [n.output[0] for n in model.graph.node if n.op_type == "RandomNormalLike"]
        self.noise = noise
        extract = utils.Extractor(model).extract_model
        self.head = _session(extract([FEATURES, PITCH, noise], ["waveform"]))
        front = extract(["input_ids", "speed", "voice"], [FEATURES, PITCH, DURATIONS])
        # Override only the prefix durations. The continuation predicts its own
        # timing and never reaches the output waveform.
        index, node = next((i, n) for i, n in enumerate(front.graph.node) if DURATIONS in n.output)
        node.output[0] = "predicted_duration"
        front.graph.node.insert(index + 1, helper.make_node(
            "ScatterElements", ["predicted_duration", "indices", "frames"], [DURATIONS], axis=0))
        for name, dtype in [("indices", TensorProto.INT64), ("frames", TensorProto.FLOAT)]:
            front.graph.input.append(helper.make_tensor_value_info(name, dtype, ["count"]))
        self.front = _session(front)

    def _feed(self, phones):
        return {"input_ids": np.array([[0, *[self.vocab[c] for c in phones], 0]], np.int64),
                "speed": np.ones(1, np.float32), "voice": np.zeros(1, np.int64)}

    def _predict(self, feed, timing):
        indices = np.arange(len(timing), dtype=np.int64)
        x, f0, actual = self.front.run(None, {**feed, "indices": indices, "frames": timing.astype(np.float32)})
        if not np.array_equal(actual[indices], timing):
            raise ValueError("Pause repair changed the phoneme timing")
        return x, f0

    def _donor(self, prefix, durations):
        trim = max(0, len(prefix) + len(SUFFIX) - MAX_PHONEMES)
        if trim:
            space = prefix.find(" ", trim)
            if space >= 0:
                trim = space + 1
        timing = np.r_[durations[0], durations[1 + trim:len(prefix) + 1]]
        x, f0 = self._predict(self._feed(prefix[trim:] + SUFFIX), timing)
        return x, f0, 2 * int(durations[1:trim + 1].sum())

    def _decode(self, x, f0, noise):
        return self.head.run(None, {FEATURES: x, PITCH: f0, self.noise: noise})[0][0]

    def _repair(self, prefix, durations, stock, x, f0, noise, lo, hi):
        donor, pitch, offset = self._donor(prefix, durations)
        t = np.arange(f0.size) * HOP / SAMPLE_RATE
        idx = (np.arange(f0.size) - offset).clip(0, pitch.size - 1)

        def weight(time):
            return _rise((time - lo) / .025) * _rise((hi - time) / .025)

        # Glide down by three semitones, using the same excitation as the stock take.
        mask = weight(t)
        target = pitch[..., idx] * np.exp2(-3 * _rise((t - lo) / (hi - lo)) / 12)
        raw = self._decode((x + mask * (donor[..., idx] - x)).astype(np.float32),
                           (f0 + mask * (target - f0)).astype(np.float32), noise)
        span = slice(round(lo * SAMPLE_RATE), round(hi * SAMPLE_RATE))
        times = np.arange(span.start, span.stop) / SAMPLE_RATE
        core = (times > lo + .01) & (times < hi - .01)

        def level(y):
            return 10 * np.log10(max(1e-16, np.mean(np.square(y[span][core], dtype=np.float64))))

        gain = float(np.clip(10**((level(stock) - level(raw)) / 20), .35, 3))
        samples = stock[span] + weight(times) * (gain * raw[span] - stock[span])
        if not np.isfinite(samples).all() or np.max(np.abs(samples)) >= 1:
            raise ValueError("Invalid pause repair output")
        # Round toward -infinity when narrowing the mix to float32 so that
        # converting it to PCM16 still gives floor(32768 * samples).
        out = samples.astype(np.float32)
        np.nextafter(out, np.float32(-np.inf), out=out, where=out > samples)
        return span, out

    def run(self, session, phonemes, workers=3):
        phones = "".join(c for c in phonemes if c in self.vocab)[:MAX_PHONEMES]
        feed = self._feed(phones)
        waveform, timing, noise = session.run(None, feed)
        stock = waveform[0]
        durations = np.rint(timing.reshape(-1)).astype(np.int64)
        pauses = _pauses(stock)
        if not any(start for start, _ in pauses):
            return stock, durations, stock, []

        x, f0 = self._predict(feed, durations)
        harmonic = self._decode(x, f0, np.zeros_like(noise))
        residual = self._decode(x, f0, noise) - harmonic
        power = _power_db(harmonic)
        voiced = (f0[0] > 60) & (power > -52) & (power > _power_db(residual) + 3)
        log, jobs = [], []
        for pause, word, window in _windows(phones, durations, pauses, voiced):
            log.append((pause, word.group() if word else "(unaligned)", window))
            if window:
                jobs.append((phones[:word.end()], *window))

        def repair(job):
            prefix, lo, hi = job
            return self._repair(prefix, durations, stock, x, f0, noise, lo, hi)

        result = stock.copy()
        if len(jobs) <= 1 or workers == 1:
            for span, samples in map(repair, jobs):
                result[span] = samples
        else:
            with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
                for span, samples in pool.map(repair, jobs):
                    result[span] = samples
        return result, durations, stock, log
