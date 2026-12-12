"""Insert a release filter in the decoder of Paradee 1.3 INT8."""
import numpy as np
from onnx import helper, load_model_from_string, numpy_helper

FEATURES = "/decode.3/Mul_output_0"
PITCH = "/Squeeze_output_0"
LEVEL = "/Squeeze_1_output_0"

FILTER_RE = "/head/Mul_30_output_0"
FILTER_IM = "/head/Mul_33_output_0"

# ORT 1.32 seeds RandomNormalLike with global seed + node index. Offset
# the 24 release and 8 transition nodes inserted before the noise source.
REFERENCE_SEED = 42 - 24 - 8


class _Stage:
    """Collect ONNX nodes before redirecting the original consumers."""

    def __init__(self, graph, prefix):
        self.graph = graph
        self.prefix = prefix
        self.nodes = []

    def const(self, name, data, dtype=np.float32):
        key = self.prefix + name
        self.graph.initializer.append(numpy_helper.from_array(np.asarray(data, dtype=dtype), key))
        return key

    def op(self, name, kind, *args, **attrs):
        key = self.prefix + name
        self.nodes.append(helper.make_node(kind, list(args), [key], name=key, **attrs))
        return key

    def pool(self, name, x, left, right, kind="MaxPool"):
        return self.op(name, kind, x, kernel_shape=[left + right + 1], pads=[left, right])

    def insert_before(self, name, replacements):
        nodes = self.graph.node
        index = next((i for i, node in enumerate(nodes) if node.name == name), None)
        if index is None or replacements.keys().isdisjoint(nodes[index].input):
            raise ValueError(f"Expected the original Paradee 1.3 INT8 input at {name}")
        for node in nodes[index:]:
            for i, key in enumerate(node.input):
                if key in replacements:
                    node.input[i] = replacements[key]
        for offset, node in enumerate(self.nodes):
            nodes.insert(index + offset, node)


def _smooth_fades(graph):
    """Predict pauses from N since audio does not exist here yet."""
    stage = _Stage(graph, "release/")
    const, op = stage.const, stage.op
    axis = const("channel", [1], np.int64)
    zero, one = const("zero", 0.), const("one", 1.)
    # N is the model's loudness prediction, not a dB scale. Min over upcoming
    # 7-frame maxima finds sustained quiet despite short inter-word dips.
    level = op("level", "Unsqueeze", LEVEL, axis)
    peak = op("peak", "MaxPool", level, kernel_shape=[7], pads=[0, 6])
    quiet = op("quiet", "MaxPool", op("neg", "Neg", peak), kernel_shape=[28], pads=[0, 27])
    near = op("near", "Clip", op("threshold", "Add", quiet, const("limit", 2.)), zero, one)
    pitch = op("pitch", "Unsqueeze", PITCH, axis)
    above = op("above", "Sub", pitch, const("floor", 25.))
    voiced = op("voiced", "Clip", op("ramp", "Div", above, const("width", 65.)), zero, one)

    # F0 can disappear while a vowel is still fading. Carry voicing for up
    # to 125 ms only on a continuous fall in N, so a consonant burst or a
    # pause breaks the hold. Check five preceding and six upcoming steps.
    # A drop of 0.1 per frame gives full weight, a flat step gives zero.
    slope = op("slope", "Conv", level, const("diff", [[[-10., 10.]]]), pads=[1, 0])
    max_slope = op("max_slope", "MaxPool", slope, kernel_shape=[11], pads=[4, 6])
    falling = op("falling", "Neg", max_slope)
    audible = op("audible", "Sub", level, one)
    start = op("start", "Min", voiced, falling, audible)
    recent = op("recent", "MaxPool", start, kernel_shape=[11], pads=[10, 0])
    tail = op("tail", "Min", recent, falling, audible)
    # Max with voiced also clamps negative hold scores to zero.
    mix = op("mix", "Mul", near, op("release", "Max", voiced, tail))

    # At 80 frames/s this symmetric FIR cancels alternating frames (40 Hz).
    # Depthwise convolution keeps the 128 latent channels independent.
    weights = np.tile(np.array([-1, 4, 10, 4, -1], np.float32) / 16, (128, 1, 1))
    pads = const("pads", [0, 0, 2, 0, 0, 2], np.int64)
    padded = op("padded", "Pad", FEATURES, pads, mode="edge")
    smooth = op("smooth", "Conv", padded, const("kernel", weights), group=128)
    delta = op("delta", "Sub", smooth, FEATURES)
    result = op("features", "Add", FEATURES, op("change", "Mul", mix, delta))
    stage.insert_before("/head/inp/Conv", {FEATURES: result})


def _extend_transitions(graph):
    """Keep the filter active between a pitch drop and a consonant onset."""
    stage = _Stage(graph, "transition/")
    const, op, pool = stage.const, stage.op, stage.pool
    # The 80 fps graph already supplies 10 * diff(N) and the original mask.
    # Bridge up to 75 ms of level or falling N only if another onset follows.
    mix, slope = "release/mix", "release/slope"
    last = pool("last", mix, 6, 0)
    still = op("still", "Sub", const("margin", 1.25), pool("slope", slope, 6, 1))
    rise = op("rise", "Sub", pool("next", slope, 0, 7), const("onset", 2.))
    audible = op("audible", "Sub", "release/level", const("floor", 2.5))
    extension = op("extension", "Min", last, still, rise, audible, "release/near")
    extended = op("mix", "Max", mix, extension)
    stage.insert_before("release/change", {mix: extended})


def _smooth_harmonics(graph):
    stage = _Stage(graph, "transition/")
    const, op, pool = stage.const, stage.op, stage.pool
    mix, extended = "release/mix", "transition/mix"
    # Only change the preceding vowel where the first correction engaged.
    # Each acoustic frame maps to two STFT frames plus one final boundary.
    extra = op("extra", "Sub", extended, mix)
    upcoming = pool("upcoming", op("twice", "Add", extra, extra), 0, 10)
    active = op("active", "Min", mix, upcoming)
    tiled = op("tiled", "ConvTranspose", active, const("repeat", [[[1., 1.]]]),
               strides=[2], output_padding=[1])
    weight = pool("weight", tiled, 3, 3, "AveragePool")

    # Cancel 80 Hz alternation at 160 fps using [1, 2, 1] / 4.
    # Treat both components of the complex harmonic response together.
    components = {"real": FILTER_RE, "imag": FILTER_IM}
    smooth, residual = {}, {}
    for part, src in components.items():
        previous = pool(part + "_previous", src, 1, 0, "AveragePool")
        mid = pool(part + "_mid", previous, 0, 1, "AveragePool")
        smooth[part] = mid
        residual[part] = op(part + "_diff", "Sub", src, mid)

    def power(name, pair):
        squares = [op(name + "_" + k, "Mul", x, x) for k, x in pair.items()]
        return op(name, "Add", *squares)

    # Simple complex averaging loses about 3 dB on these vowels.
    # Restore part of the removed energy before inverse STFT, capped at 3x.
    top = op("top", "Mul", power("residual", residual), const("amount", .2))
    bottom = op("bottom", "Add", power("mid", smooth), const("eps", 1e-10))
    ratio = op("ratio", "Div", top, bottom)
    total = op("total", "Add", "release/one", ratio)
    gain = op("gain", "Sqrt", op("bound", "Min", const("cap", 9.), total))
    replacements = {}
    for part, src in components.items():
        candidate = op(part + "_new", "Mul", smooth[part], gain)
        delta = op(part + "_delta", "Sub", candidate, src)
        change = op(part + "_change", "Mul", delta, weight)
        replacements[src] = op(part + "_out", "Add", src, change)
    stage.insert_before("/head/Mul_34", replacements)


def smooth_releases(model_bytes):
    """Build the single-pass filter for the original Paradee 1.3 INT8 graph."""
    model = load_model_from_string(model_bytes)
    _smooth_fades(model.graph)
    _extend_transitions(model.graph)
    _smooth_harmonics(model.graph)
    return model.SerializeToString()
