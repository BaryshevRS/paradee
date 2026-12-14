"""Regression checks for the local Paradee 1.3 INT8 af_heart recordings."""
import hashlib
import io
import json
from pathlib import Path
import unittest
import wave

import numpy as np
import onnxruntime as ort

from paradee import Paradee, SAMPLE_RATE


TRAINING = Path(__file__).resolve().parents[1] / "training"
MODEL = TRAINING / "hf/paradee-1.3/paradee_int8.onnx"
CONFIG = MODEL.with_name("config.json")
PARAGRAPH = TRAINING / "experiments/af_heart_paragraph/input.json"
SENTENCE = "I looked at your boot, then at the muddy print, then back at you."


def engine(**options):
    ort.set_seed(42)
    return Paradee(version="1.3", model_path=str(MODEL), config_path=str(CONFIG), **options)


def pcm16(audio):
    return np.floor(audio.astype(float) * 32768).clip(-32768, 32767).astype("<i2")


def wav_sha256(audio):
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm16(audio).tobytes())
    return hashlib.sha256(output.getvalue()).hexdigest()


class WindowTest(unittest.TestCase):
    def test_minimum_pause_length(self):
        from paradee._pauses import HOP, _pauses
        # Five quiet frames are too short, six are enough for a pause.
        levels = np.r_[.1, np.zeros(5), .1, np.zeros(6), .1]
        self.assertEqual(_pauses(np.repeat(levels, HOP)), [(7, 13)])

    def test_gap_containing_reduced_word_is_skipped(self):
        from paradee._pauses import _windows
        phones = "sˈA ɪt bˈæk"
        durations = np.ones(len(phones) + 2, dtype=int)
        voiced = np.ones(2 * durations.sum(), dtype=bool)
        # The space and both phones of "it" fit in this gap.
        [(pause, word, window)] = _windows(phones, durations, [(8, 14)], voiced)
        self.assertEqual(pause, .1)
        self.assertEqual(word.group(), "sˈA")
        self.assertIsNone(window)


@unittest.skipUnless(MODEL.is_file() and CONFIG.is_file(), "Local Paradee 1.3 INT8 weights required")
class PauseRepairTest(unittest.TestCase):
    def test_default_matches_accepted_variant_a(self):
        from paradee._phrase import A_SEED

        text = ("So you enjoy games like that. What do you like most about it — the story, "
                "the driving, or just messing around in the city?")
        ort.set_seed(A_SEED)
        tts = Paradee(model_path=MODEL, config_path=CONFIG)
        audio = tts(text)
        self.assertEqual(len(audio), 180000)
        self.assertEqual(wav_sha256(audio),
                         "2422c04369f0f3852de2121d664f7b91b4972698bfb538f68b9df8ba2282970e")

    def test_default_paragraph_in_one_pass(self):
        from unittest.mock import patch
        from paradee._phrase import A_SEED

        phones = json.loads(PARAGRAPH.read_text(encoding="utf-8"))["phonemes"]
        original, timing = engine(smooth_releases=False)._run(phones, 1., "af_heart")
        ort.set_seed(A_SEED)
        tts = Paradee(model_path=MODEL, config_path=CONFIG)
        infer = tts.session.run
        outputs = []

        def capture(*args):
            outputs.append(infer(*args))
            return outputs[-1]

        with patch.object(tts.session, "run", side_effect=capture) as run:
            audio, frames = tts._run(phones, 1., "af_heart")
            run.assert_called_once()
            np.testing.assert_array_equal(audio, outputs[0][0][0])
        np.testing.assert_array_equal(timing, frames)
        self.assertEqual(wav_sha256(audio),
                         "ed56bf74f7b3e8b0b2a69346b1873070160acfa1adce6a6806899136d650d570")
        self.assertEqual(audio.shape, original.shape)
        self.assertTrue(np.all(np.isfinite(audio)))
        word = slice(round(5.45*SAMPLE_RATE), round(5.59*SAMPLE_RATE))
        self.assertGreater(np.max(np.abs(audio[word] - original[word])), .001)

        # In "goodbye" F0 falls below 25 Hz before the sound dies away.
        # The pitch-only gate let 40 Hz pulsing return in these 75 ms.
        tail = slice(round(15.325 * SAMPLE_RATE), round(15.400 * SAMPLE_RATE))

        def pulsation(signal):
            power = np.square(signal[tail], dtype=float) * np.hanning(1800)
            # Three cycles in 75 ms correspond to 40 Hz.
            return 2 * abs(np.fft.rfft(power)[3]) / power.sum()

        self.assertGreater(pulsation(original), 1.0)
        self.assertLess(pulsation(audio), 0.3)
        # Keep the audible decay within 3 dB of the original power.
        ratio = np.mean(audio[tail] ** 2) / np.mean(original[tail] ** 2)
        self.assertLess(abs(10 * np.log10(ratio)), 3.0)

    def test_variant_a_controls_the_last_pulse_without_cutting_the_decay(self):
        from paradee._phrase import A_SEED

        ort.set_seed(A_SEED)
        tts = Paradee(model_path=MODEL, config_path=CONFIG)
        text = json.loads(PARAGRAPH.read_text(encoding="utf-8"))["text"]
        audio = tts(text)
        self.assertEqual(len(audio), 383400)

        def level(start, end):
            segment = audio[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)]
            return 10 * np.log10(np.mean(segment ** 2))

        self.assertLess(level(15.3125, 15.325), -34.)
        self.assertAlmostEqual(level(15.3375, 15.4375), -42.27, delta=.2)

    def test_default_selects_the_graph_per_request(self):
        phones = "sˈA ɪt bˈæk tə mˌi, ðˈɛn sˈA ɡˌʊdbˈI."
        auto = engine()
        smooth = engine(smooth_releases=True)
        stock = engine(smooth_releases=False)
        for voice, speed, expected in [("af_heart", 1., smooth), ("af_heart", 1.2, stock),
                                       ("am_puck", 1., stock), ("af_heart", 1., smooth)]:
            with self.subTest(voice=voice, speed=speed):
                np.testing.assert_array_equal(
                    auto.generate_from_phonemes(phones, speed=speed, voice=voice),
                    expected.generate_from_phonemes(phones, speed=speed, voice=voice))

    def test_smoothing_settings(self):
        with self.assertRaises(ValueError):
            engine(smooth_releases=True, repair_pauses=True)
        with self.assertRaises(ValueError):
            engine(smooth_releases=True, quantized=False)
        model = engine(smooth_releases=True)
        with self.assertRaises(ValueError):
            model(SENTENCE, voice="am_puck")
        with self.assertRaises(ValueError):
            model(SENTENCE, speed=1.1)

    def test_explicit_repair_preserves_previous_paragraph(self):
        text = json.loads(PARAGRAPH.read_text(encoding="utf-8"))["text"]
        audio = engine(repair_pauses=True)(text)
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(audio.shape, (383400,))  # 15.975 s, including the final pause
        self.assertLess(np.max(np.abs(audio)), 1.0)
        # all-pauses-paragraph-v2.wav in PROBLEM.md, including "Say it back to me".
        self.assertEqual(wav_sha256(audio),
                         "53673211a930acf0613261554447b6559557a6d6e03e96f165a61ad3f459fae4")

    def test_repairs_only_three_releases_and_preserves_timestamps(self):
        stock, words = engine(smooth_releases=False).with_timestamps(SENTENCE)
        audio, repaired_words = engine(repair_pauses=True).with_timestamps(SENTENCE)
        self.assertEqual(stock.shape, (88200,))
        self.assertEqual(audio.shape, stock.shape)
        self.assertEqual(repaired_words, words)
        self.assertEqual([word for word, _, _ in words], SENTENCE.replace(",", "").rstrip(".").split())
        changed = pcm16(stock) != pcm16(audio)
        allowed = np.zeros_like(changed)
        # The three windows of the clean-boot-print-you comparison at 24 kHz.
        for word, start, stop in [("boot", 22320, 26100), ("print", 48420, 52200), ("you", 73020, 76800)]:
            with self.subTest(word=word):
                self.assertTrue(changed[start:stop].any())
            allowed[start:stop] = True
        self.assertFalse(changed[~allowed].any())

    def test_quiet_closure_before_final_p(self):
        # Replay the first two atlas sentences in order to reproduce the
        # excitation on the rated "app" take (marked_endings_ratings.csv, #10).
        lead = "So, what AI tech area are you most curious about right now — like apps, computers, or maybe AI?"
        text = "What's the headline you'd put on the landing page for your chat app?"
        def replay(repair):
            tts = engine(repair_pauses=repair, smooth_releases=False)
            tts(lead)
            return pcm16(tts(text))

        before, after = replay(False), replay(True)
        self.assertEqual(hashlib.sha256(after.tobytes()).hexdigest(),
                         "d326a7baf55c3bc73508c2c76ba52c19b474abb04fb07677f31b9edd87dbec08")
        # Preserve the /p/ closure, release burst and silence to the last sample.
        start = round(3.025 * SAMPLE_RATE)
        np.testing.assert_array_equal(before[start:], after[start:])

    def test_unsupported_settings(self):
        with self.assertRaises(ValueError):
            engine(repair_pauses=True, quantized=False)
        model = engine(repair_pauses=True)
        with self.assertRaises(ValueError):
            model(SENTENCE, voice="am_puck")
        with self.assertRaises(ValueError):
            model(SENTENCE, speed=1.1)
