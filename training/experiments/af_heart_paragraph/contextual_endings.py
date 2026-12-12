"""Experimental text-to-WAV generation with contextual vowel releases in Paradee 1.3."""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper, utils
import onnxruntime as ort
import soundfile as sf

from paradee import Paradee
from paradee.tts import MAX_PHONEMES
from ai_reference import render_reference_ai
from ai_release import falling_ai, revoice_ai
from harmonic_sidebands import PHASE
from pause_branches import MODEL_DIR, rms
from pause_upsampling import CONTEXT_TEXT
from render import ACOUSTICS, HOP, SAMPLE_RATE, input_feed, predictor, prosody_graph, session


FRAME_SECONDS = HOP / SAMPLE_RATE
QUIET_LEVEL = 10 ** (-52 / 20)
MIN_PAUSE_FRAMES = 4
VOWELS = frozenset("AEIOQWYaeiouɑɐəɚɛɪɔʊʌæɜ").union("ᵊ")
WORD = re.compile(r"[^\s,.!?;:…—“”\"()]+")
RIGHT_CONTEXT = " tədˈA"


@dataclass(frozen=True)
class Release:
    word: str
    word_end: int
    vowel_token: int
    coda: bool
    start: int
    end: int
    pause: int
    pause_end: int
    terminal: bool


def cosine_weight(position):
    return .5 - .5 * np.cos(np.pi * position.clip(0, 1))


def edit_weight(times, start, end):
    distance = np.minimum(times - start, end - times)
    return cosine_weight(distance / .0375).astype(np.float32)


def pause_ranges(reference):
    levels = np.sqrt(np.mean(reference.reshape(-1, HOP).astype(np.float64) ** 2, axis=1))
    boundaries = np.flatnonzero(np.diff(np.r_[False, levels < QUIET_LEVEL, False]))
    return levels, [(int(a), int(b)) for a, b in zip(boundaries[::2], boundaries[1::2], strict=True)
                    if b - a >= MIN_PAUSE_FRAMES]


def find_releases(phonemes, durations, pitch, reference):
    levels, pauses = pause_ranges(reference)
    voiced = (levels >= QUIET_LEVEL) & (pitch[0] >= 90)
    edges = np.r_[0, np.cumsum(durations.astype(int))] * 2
    words = list(WORD.finditer(phonemes))
    seen = set()
    for pause, pause_end in pauses:
        left = max(0, pause - 14)
        active = np.flatnonzero(voiced[left:pause])
        if not active.size:
            continue
        end = left + int(active[-1])
        word = next((w for w in reversed(words) if edges[w.start() + 1] <= end < edges[w.end() + 1]), None)
        if word is None or word.end() in seen or pause_end < edges[word.end() + 1] - 4:
            continue
        vowels = [word.start() + i for i, phone in enumerate(word.group()) if phone in VOWELS]
        if not vowels:
            continue
        vowel = vowels[-1]
        start = max(int(edges[word.start() + 1]), int(edges[vowel + 1]) - 14, end - 19)
        if end - start < 9 or end < edges[vowel + 1] - 8:
            continue
        seen.add(word.end())
        yield Release(word.group(), word.end(), vowel + 1, vowel + 1 < word.end(),
                      start, end, pause, pause_end, word is words[-1] and pause_end == levels.size)


class ContextualSpeech:
    """Use the local 1.3 INT8 checkpoint with af_heart at its normal speed."""

    def __init__(self, model_dir, seed, periodic_ai=False, reference_ai=False):
        if periodic_ai and reference_ai:
            raise ValueError("choose one terminal AI method")
        config_path = model_dir / "config.json"
        model_path = model_dir / "paradee_int8.onnx"
        config = json.loads(config_path.read_text())
        if config.get("version") != "1.3" or config.get("voices", [])[:1] != ["af_heart"]:
            raise ValueError("contextual endings require Paradee 1.3 INT8 with af_heart as voice 0")
        self.vocab = config["vocab"]
        self.use_reference_ai = reference_ai
        self.ai_control = None
        self.speech = Paradee(version="1.3", smooth_releases=False,
                              model_path=str(model_path), config_path=str(config_path))
        model = prosody_graph(model_path, self.vocab)
        self.predict = predictor(model)
        extractor = utils.Extractor(model)
        self.oscillator = session(extractor.extract_model(ACOUSTICS, [PHASE])) if periodic_ai else None
        head = extractor.extract_model(ACOUSTICS, ["waveform"])
        rng, = [node for node in head.graph.node if node.op_type == "RandomNormalLike"]
        self.noise = rng.output[0]
        noise_info = helper.make_tensor_value_info(self.noise, TensorProto.FLOAT, [1, "samples"])
        model.graph.output.append(noise_info)
        ort.set_seed(seed)
        self.original = session(model)
        head.graph.node.remove(rng)
        head.graph.input.append(noise_info)
        self.decoder = session(head)

    def features(self, phonemes, indices=(), frames=()):
        *features, durations = self.predict.run(None, {
            **input_feed(phonemes, self.vocab, soften=False),
            "indices": np.asarray(indices, dtype=np.int64), "frames": np.asarray(frames, dtype=np.float32),
        })
        return features, durations

    def donor(self, phonemes, durations, release):
        continuation = phonemes[:release.word_end] + RIGHT_CONTEXT
        if len(continuation) > MAX_PHONEMES:
            return None
        continuation += phonemes[release.word_end:MAX_PHONEMES - len(RIGHT_CONTEXT)]
        # Pin the donor's alignment before the stress mark preceding the vowel.
        prefix = release.vowel_token - 1
        indices = [*range(prefix), release.vowel_token]
        frames = [*durations[:prefix], 6 if release.coda else 8]
        features, timing = self.features(continuation, indices, frames)
        context_t = 2 * timing[:release.word_end + 2].sum()
        if release.end + 4 > context_t or release.end > features[1].size:
            return None
        return features

    def render_release(self, original, donor, reference, excitation, release):
        times = np.arange(original[1].size) * FRAME_SECONDS
        start, end = release.start * FRAME_SECONDS, release.end * FRAME_SECONDS
        weight = edit_weight(times, start, end)
        region = slice(release.start, release.end)
        adjusted = [values.copy() for values in original]
        for target, context in zip(adjusted, donor, strict=True):
            target[..., region] += weight[region] * (context[..., region] - target[..., region])
        lower = -3 * cosine_weight((times - (start + .070)) / .150) * weight
        adjusted[1] *= np.exp2(lower / 12).astype(np.float32)
        wave, = self.decoder.run(None, {**dict(zip(ACOUSTICS, adjusted, strict=True)), self.noise: excitation})
        wave = wave[0]
        center = slice(round((start + .050) * SAMPLE_RATE), round((end - .0375) * SAMPLE_RATE))
        gain = rms(reference[center]) / max(rms(wave[center]), 1e-8)
        if not .40 <= gain <= 2.5:
            return None
        wave *= np.exp(np.log(gain) * edit_weight(np.arange(wave.size) / SAMPLE_RATE, start, end)).astype(np.float32)

        # Verify the original coda release and pause before applying the candidate.
        release_start = min(release.end + 2, release.pause)
        protected = slice(release_start * HOP, min(release.pause_end, release.pause + 4) * HOP)
        if rms(wave[protected]) > 1.25 * max(rms(reference[protected]), 1e-5):
            return None
        if release.coda and rms(wave[protected]) < .79 * rms(reference[protected]):
            return None
        if not np.isfinite(wave).all() or np.abs(wave).max() >= 1:
            return None
        return wave

    def harmonics(self, original, excitation):
        inputs = dict(zip(ACOUSTICS, original, strict=True))
        wave, = self.decoder.run(None, {**inputs, self.noise: np.zeros_like(excitation)})
        return wave[0]

    def reference_ai(self, word, durations, original, reference, excitation, output, after):
        fall = falling_ai(word, durations, original[1], after)
        levels, pauses = pause_ranges(reference)
        if fall is None or not pauses or pauses[-1][1] != levels.size:
            return None
        if self.ai_control is None:
            phones = self.speech.phonemize(CONTEXT_TEXT, voice="af_heart")
            self.ai_control, _ = self.features(phones)
        pause = pauses[-1][0]
        times = render_reference_ai(original, self.ai_control, self.decoder, self.noise,
                                    excitation, reference, output, fall, pause)
        if times is not None:
            return {"phonemes": word.group(), "method": "reference_ai", "vowel_seconds": times,
                    "pause_seconds": pause * FRAME_SECONDS}
        return None

    def repair_terminal_noise(self, word, durations, original, reference, excitation, output, after, harmonic=None):
        if word is None or not word.group().endswith("I"):
            return None

        levels, pauses = pause_ranges(reference)
        if not pauses or pauses[-1][1] != levels.size:
            return None
        end = pauses[-1][0]
        pitch = original[1][0]
        lookback = max(0, end - 14)
        voiced = np.flatnonzero((pitch[lookback:end] >= 90) & (levels[lookback:end] >= QUIET_LEVEL))
        if not voiced.size:
            return None
        start = lookback + int(voiced[-1]) + 1
        if start < 4 or end - start < 4 or start * HOP < after or pitch[end] > 10:
            return None

        word_start = 2 * int(durations[:word.start() + 1].sum())
        if word_start >= start:
            return None
        # Include the onset of the quiet interval so the gain returns to unity
        # after the noise has decayed. Start the ramp one frame before the drop.
        stop = min(pauses[-1][1], end + 4)
        if (start - 1) * HOP < after:
            return None
        if harmonic is None:
            harmonic = self.harmonics(original, excitation)
        window = slice((start - 1) * HOP, stop * HOP)
        harmonic = harmonic[window].astype(np.float64)
        noise = reference[window] - harmonic
        noise_levels = np.sqrt(np.mean(noise.reshape(-1, HOP) ** 2, axis=1))
        harmonic_levels = np.sqrt(np.mean(harmonic.reshape(-1, HOP) ** 2, axis=1))
        # Calibrate the onset to the clean in-phrase /aɪ/, then lower the
        # ceiling towards the quiet interval. Keep the decay below the ceiling.
        ceiling = min(10 ** (-50 / 20), rms(levels[start - 4:start]) * 10 ** (-17 / 20))
        elapsed = np.arange(stop - start) * FRAME_SECONDS
        ceilings = ceiling * 10 ** (-6 * np.minimum(elapsed / .1, 1) / 20)
        rebound = (noise_levels[1:] > 2 * ceilings) & (noise_levels[1:] > harmonic_levels[1:])
        if np.count_nonzero(rebound) < 2:
            return None
        target_gain = np.minimum(1, ceilings / noise_levels[1:].clip(min=1e-8))
        if target_gain[-1] < 1:
            return None
        # Use the stricter gain at a shared boundary so a strong adjacent
        # frame cannot raise the peak again during interpolation.
        boundaries = np.r_[1, target_gain[0], np.minimum(target_gain[:-1], target_gain[1:]), 1]
        phase = (np.arange(HOP) + .5) / HOP
        envelope = boundaries[:-1, None] + cosine_weight(phase) * np.diff(boundaries)[:, None]
        output[window] += noise * (envelope.ravel() - 1)
        return {"phonemes": word.group(), "noise_seconds": [(start - 1) * FRAME_SECONDS, stop * FRAME_SECONDS],
                "pause_seconds": end * FRAME_SECONDS}

    def render(self, phonemes):
        original, durations = self.features(phonemes)
        reference, excitation = self.original.run(["waveform", self.noise], input_feed(phonemes, self.vocab, False))
        reference = reference[0]
        output = reference.copy()
        applied = []
        last_end = 0
        terminal_applied = False
        for release in find_releases(phonemes, durations, original[1], reference):
            if release.terminal and release.word == "ˈAˌI" and self.oscillator is None:
                continue
            left = max(0, release.start - 2) * HOP
            right = min(reference.size, (release.pause + 2) * HOP)
            if left < last_end:
                continue
            donor = self.donor(phonemes, durations, release)
            if donor is None:
                continue
            wave = self.render_release(original, donor, reference, excitation, release)
            if wave is None:
                continue
            if release.terminal and not applied:
                # The exact validated final-word rendering can run through the
                # tail. There is no following word whose phase could drift.
                output[:] = wave
            else:
                # The integrated oscillator phase may drift after an internal
                # edit. Localize the difference and return during the quiet gap.
                if release.terminal:
                    right = output.size
                distance = np.arange(right - left)
                if not release.terminal:
                    distance = np.minimum(distance, distance[::-1])
                blend = cosine_weight(distance / (2 * HOP)).astype(np.float32)
                output[left:right] += blend * (wave[left:right] - reference[left:right])
            last_end = right
            terminal_applied = release.terminal
            applied.append({"phonemes": release.word, "vowel_seconds":
                            [release.start * FRAME_SECONDS, release.end * FRAME_SECONDS],
                            "pause_seconds": release.pause * FRAME_SECONDS})
        if not terminal_applied:
            words = list(WORD.finditer(phonemes))
            last_word = words[-1] if words else None
            if last_word is not None and last_word.group() == "ˈAˌI" and self.oscillator is None:
                # The final glide carries speech below the old noise gate.
                if self.use_reference_ai:
                    edit = self.reference_ai(last_word, durations, original, reference, excitation, output, last_end)
                    if edit is not None:
                        applied.append(edit)
                return output, applied
            fall = None
            if self.oscillator is not None:
                fall = falling_ai(last_word, durations, original[1], last_end)
            harmonic = self.harmonics(original, excitation) if fall is not None else None
            noise_edit = self.repair_terminal_noise(
                last_word, durations, original, reference, excitation, output, last_end, harmonic)
            if noise_edit is not None:
                applied.append(noise_edit)
            if fall is not None:
                def phase(pitch):
                    values, = self.oscillator.run(None, {ACOUSTICS[0]: original[0], ACOUSTICS[1]: pitch})
                    return values[0]

                times = revoice_ai(output, harmonic, original[1], phase, fall)
                if times is not None:
                    applied.append({"phonemes": last_word.group(), "method": "periodic_ai",
                                    "vowel_seconds": times})
        return output, applied

    def generate(self, text):
        parts, report = [], []
        offset = 0
        # Keep a paragraph in one model pass wherever the token limit permits.
        phonemes = self.speech.phonemize(text, voice="af_heart") or ""
        phonemes = "".join(c for c in phonemes if c in self.vocab).strip()
        while phonemes:
            stop = len(phonemes)
            if stop > MAX_PHONEMES:
                stop = phonemes.rfind(" ", 0, MAX_PHONEMES)
                if stop <= 0:
                    stop = MAX_PHONEMES
            chunk, phonemes = phonemes[:stop], phonemes[stop:].lstrip()
            part, edits = self.render(chunk)
            for item in edits:
                times_key = "vowel_seconds" if "vowel_seconds" in item else "noise_seconds"
                item[times_key] = [t + offset for t in item[times_key]]
                if "pause_seconds" in item:
                    item["pause_seconds"] += offset
            report.extend(edits)
            parts.append(part)
            offset += part.size / SAMPLE_RATE
        return (np.concatenate(parts) if parts else np.empty(0, np.float32)), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", help="English text, or read stdin when omitted")
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--seed", type=int, default=42)
    ai_mode = parser.add_mutually_exclusive_group()
    ai_mode.add_argument("--periodic-ai", action="store_true", help="reproduce the rejected periodic AI experiment")
    ai_mode.add_argument("--reference-ai", action="store_true",
                         help="use the clean af_heart AI articulation (requires praat-parselmouth)")
    args = parser.parse_args()
    text = args.text if args.text is not None else sys.stdin.read()
    if not text.strip():
        parser.error("provide text to synthesize")
    speech = ContextualSpeech(args.model_dir, args.seed, periodic_ai=args.periodic_ai, reference_ai=args.reference_ai)
    wave, edits = speech.generate(text)
    if not wave.size:
        parser.error("the text did not produce phonemes")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, wave, SAMPLE_RATE, subtype="PCM_16")
    print(json.dumps({"file": str(args.out), "seconds": wave.size / SAMPLE_RATE,
                      "contextual_releases": edits}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
