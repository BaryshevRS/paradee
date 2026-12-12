"""One stationary synthesis path for the original Paradee 1.3 INT8 decoder.

No text, pause detector or time mask. The same operators run at every frame.
The noise gain, burst branch and model predictions are left in the graph.
"""
import hashlib
from pathlib import Path

import numpy as np
import onnx
from paradee._smoothing import source_norm

from paradee._smoothing import FEATURES, FILTER_RE, FILTER_IM, _Stage
from paradee.tts import INT8_13_SHA256


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "hf/paradee-1.3/paradee_int8.onnx"
DEST = ROOT / "out/pause-check"
OUTPUT = DEST / "paradee_int8_uniform.onnx"
SEED = 42 - 2  # ORT 1.32 adds the node index to the seed of RandomNormalLike.


def _features(graph):
    # The 40 -> 80 fps upsampler can emit a two-frame pattern for a constant
    # input. Reject Nyquist while passing constant, linear and quadratic trends.
    a = _Stage(graph, "uniform/")
    kernel = np.array([-1, 4, 10, 4, -1], np.float32) / 16
    pads = a.const("pads", [0, 0, 2, 0, 0, 2], np.int64)
    padded = a.op("padded", "Pad", FEATURES, pads, mode="edge")
    filtered = a.op("features", "Conv", padded, a.const("fir", np.tile(kernel, (128, 1, 1))),
                    group=128)
    a.insert_before("/head/inp/Conv", {FEATURES: filtered})


def _harmonics(graph):
    a = _Stage(graph, "uniform/")
    op = a.op

    # SourceFilterHead2 predicts two separate STFT frames per hidden state.
    # Average the *complex response* after phase normalization and pulse shift.
    # Three taps [1,2,1]/4 have zero response at 80 Hz at this rate (160 fps).
    pads = a.const("edges", [0, 0, 1, 0, 0, 1], np.int64)
    taps = a.const("triangle", np.tile([.25, .5, .25], (301, 1, 1)))
    def smooth(name, value):
        x = op(name + "_pad", "Pad", value, pads, mode="edge")
        return op(name, "Conv", x, taps, group=301)

    def power(name, x, y):
        return op(name, "Add", op(name + "_re", "Mul", x, x), op(name + "_im", "Mul", y, y))

    real, imag = smooth("real", FILTER_RE), smooth("imag", FILTER_IM)
    residual = power("residual", op("dr", "Sub", FILTER_RE, real),
                     op("di", "Sub", FILTER_IM, imag))
    # Carry over C's empirical 20% residual-power compensation. Normalizing
    # the raw projection before the phase shift instead inflates quiet vowels.
    denominator = op("den", "Add", power("mean", real, imag), a.const("eps", 1e-10))
    ratio = op("ratio", "Div", residual, denominator)
    restore = op("restore", "Mul", ratio, a.const("fraction", .2))
    gain = op("gain", "Sqrt", op("sum", "Add", a.const("one", 1.), restore))

    norm = source_norm(a)
    factor = op("factor", "Mul", norm, gain)
    a.insert_before("/head/Mul_34", {FILTER_RE: op("hr", "Mul", real, factor),
                                     FILTER_IM: op("hi", "Mul", imag, factor)})


def build(raw):
    if hashlib.sha256(raw).hexdigest() != INT8_13_SHA256:
        raise ValueError("Expected the original Paradee 1.3 INT8 model")
    model = onnx.load_model_from_string(raw)
    _features(model.graph)
    _harmonics(model.graph)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes(build(MODEL.read_bytes()))
    print(OUTPUT, hashlib.sha256(OUTPUT.read_bytes()).hexdigest())
