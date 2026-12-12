"""Insert a release filter before the vocoder in Paradee 1.3 INT8."""
import numpy as np
from onnx import helper, load_model_from_string, numpy_helper

FEATURES = "/decode.3/Mul_output_0"
PITCH = "/Squeeze_output_0"
LEVEL = "/Squeeze_1_output_0"

# ORT 1.32 seeds RandomNormalLike with global seed + node index. In the
# listening reference this node is 24 places earlier in the graph.
REFERENCE_SEED = 42 - 24


def smooth_releases(model_bytes):
    """Build one graph. Predict pauses from N since audio does not exist here yet."""
    model = load_model_from_string(model_bytes)
    graph = model.graph
    index = next((i for i, n in enumerate(graph.node) if n.name == "/head/inp/Conv"), None)
    if index is None or graph.node[index].input[0] != FEATURES:
        raise ValueError("Expected the original Paradee 1.3 INT8 vocoder input")

    nodes = []

    def const(name, data, dtype=np.float32):
        key = "release/" + name
        graph.initializer.append(numpy_helper.from_array(np.asarray(data, dtype=dtype), key))
        return key

    def op(name, kind, *args, **attrs):
        key = "release/" + name
        nodes.append(helper.make_node(kind, list(args), [key], name=key, **attrs))
        return key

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
    graph.node[index].input[0] = result
    for offset, node in enumerate(nodes):
        graph.node.insert(index + offset, node)
    return model.SerializeToString()
