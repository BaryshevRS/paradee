"""Structural controls for the experimental, single-pass Paradee 1.3 decoder."""
import json
import unittest

import numpy as np
import onnx
import onnxruntime as ort

from paradee import SAMPLE_RATE
from paradee._smoothing import FEATURES, PITCH, REFERENCE_SEED, smooth_releases
from paradee.tts import DURATIONS, _with_output
from training.experiments.af_heart_paragraph.clean_source import build as clean_source
from training.experiments.af_heart_paragraph.uniform_decoder import MODEL, SEED, build


NOISE = "/head/RandomNormalLike_output_0"
SOURCE = "/head/Mul_9_output_0"


def session(blob, seed):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    ort.set_seed(seed)
    return ort.InferenceSession(blob, opts, providers=["CPUExecutionProvider"])


def extract(blob, inputs, outputs):
    model = onnx.shape_inference.infer_shapes(onnx.load_model_from_string(blob))
    graph = onnx.utils.Extractor(model).extract_model(inputs, outputs)
    return session(graph.SerializeToString(), SEED)


@unittest.skipUnless(MODEL.is_file(), "Local Paradee 1.3 INT8 weights required")
class UniformDecoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = MODEL.read_bytes()
        cls.uniform = build(cls.raw)
        config = json.loads(MODEL.with_name("config.json").read_text())
        phones = json.loads((MODEL.parents[2] / "experiments/af_heart_paragraph/input.json").read_text())["phonemes"]
        cls.inputs = {"input_ids": np.array([[0, *[config["vocab"][p] for p in phones], 0]], np.int64),
                      "voice": np.zeros(1, np.int64), "speed": np.ones(1, np.float32)}

    def test_constant_activations_remove_40_hz_at_vocoder_input(self):
        # ConvTranspose with stride two can alternate even for a constant.
        pool = "/decode.3/pool/ConvTranspose_output_0"
        activation = "/decode.3/actv/LeakyRelu_output_0"
        pool_layer = extract(self.raw, [activation], [pool])
        x, = pool_layer.run(None, {activation: np.ones((1, 322, 20), np.float32)})
        self.assertGreater(np.max(abs(x[..., 8] - x[..., 9])), .01)
        fir = extract(self.uniform, [FEATURES], ["uniform/features"])
        y, = fir.run(None, {FEATURES: x[:, :128]})
        expected = (x[:, :128, 8] + x[:, :128, 9]) / 2
        np.testing.assert_allclose(y[..., 3:-3], np.repeat(expected[..., None], y.shape[-1] - 6, axis=-1), atol=1e-6)

    def test_periodic_source_and_constant_features_cannot_add_80_hz(self):
        # A 160 Hz note has exactly 150 samples per period at 24 kHz. Force
        # exact periodicity to rule out pitch drift and oscillator rounding.
        tone = .1 * np.sin(np.arange(1, 65)[:, None] * 2 * np.pi * np.arange(150) / 150).sum(axis=0)
        source = np.tile(tone.astype(np.float32), (1, 320))
        args = {PITCH: np.full((1, 160), 160., np.float32),
                NOISE: np.zeros_like(source), SOURCE: source}
        features = session(_with_output(self.raw, FEATURES), 42).run([FEATURES], self.inputs)[0]
        heads = [extract(m, [FEATURES, *args], ["waveform"]) for m in (self.raw, self.uniform)]
        for t in (1.3, 2.6375, 4.025, 5.5125, 7.4625, 8.675, 11.0375, 15.2125, 15.25, 15.3):
            i = round(t * 80)
            x = np.repeat(features[..., i:i+1], 160, axis=-1)
            ratios = []
            for head in heads:
                y, = head.run(None, {**args, FEATURES: x})
                fft = np.fft.rfft(y[0, SAMPLE_RATE//2:3*SAMPLE_RATE//2].astype(float))
                carrier = np.linalg.norm(fft[160:8000:160])
                self.assertGreater(carrier, 0)
                ratios.append(np.linalg.norm(fft[80:8000:160]) / carrier)
            self.assertGreater(ratios[0], .1)
            self.assertLess(ratios[1], 1e-6)

    def test_full_waveform_and_excitation(self):
        def render(blob, seed):
            for key in (PITCH, DURATIONS, NOISE, "/head/Cast_9_output_0"):
                blob = _with_output(blob, key)
            return session(blob, seed).run(None, self.inputs)

        stock, *reference = render(self.raw, 42)
        trial, *actual = render(self.uniform, SEED)
        for before, after in zip(reference, actual, strict=True):
            np.testing.assert_array_equal(before, after)
        self.assertEqual(trial.shape, stock.shape)
        self.assertTrue(np.isfinite(trial).all())
        self.assertLess(np.max(abs(trial)), 1)
        plain, = session(self.uniform, SEED).run(None, self.inputs)
        np.testing.assert_array_equal(plain, trial)
        self.assertFalse(np.array_equal(stock, trial))

    def test_source_norm_leaves_ordinary_frames_alone(self):
        trial = clean_source(self.raw)
        name = "/head/Pad_output_0"
        stage = extract(trial, [name], ["source/norm"])
        for amplitude in (0., .1, .5, 1., 2.):
            gain, = stage.run(None, {name: np.full((1, 1, 1200), amplitude, np.float32)})
            expected = np.sqrt(.32 / max(.32, amplitude**2))
            np.testing.assert_allclose(gain, expected, rtol=2e-6)

    def test_clean_source_preserves_C_and_limits_the_stretched_pulse(self):
        def capture(graph):
            for name in (PITCH, DURATIONS, NOISE, "/head/Cast_9_output_0",
                         "transition/real_out", "transition/imag_out", "/head/Exp_1_output_0"):
                graph = _with_output(graph, name)
            return session(graph, REFERENCE_SEED).run(None, self.inputs)

        before, *baseline = capture(smooth_releases(self.raw))
        graph = clean_source(self.raw)
        after, *controls = capture(graph)
        for x, y in zip(baseline, controls, strict=True):
            np.testing.assert_array_equal(x, y)
        plain, = session(graph, REFERENCE_SEED).run(None, self.inputs)
        np.testing.assert_array_equal(plain, after)
        self.assertEqual(before.shape, after.shape)

        def change(start, stop):
            span = slice(round(start * SAMPLE_RATE), round(stop * SAMPLE_RATE))
            return 10 * np.log10(np.mean(after[0, span]**2) / np.mean(before[0, span]**2))

        self.assertLess(change(15.3125, 15.325), -4)
        self.assertLess(abs(change(15.205, 15.3)), .1)
        self.assertLess(abs(change(15.3375, 15.4375)), .1)
