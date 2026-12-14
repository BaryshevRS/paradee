"""Variant A for the original Paradee 1.3 INT8 graph."""
import numpy as np
from onnx import TensorProto, load_model_from_string

from ._smoothing import D_PLUS_SEED, _Stage, build_d_plus

# ORT 1.32 offsets the noise seed by the position of RandomNormalLike.
# 30 additional nodes handle internal releases and 58 normalize pitch.
A_SEED = D_PLUS_SEED - 30 - 58


def _extend_fall(graph):
    stage = _Stage(graph, "pause/")
    op, pool, const = stage.op, stage.pool, stage.const
    zero, one = "release/zero", "release/one"
    shift = const("shift", [[[0., 1.]]])

    def next_max(name, x, frames):
        peaks = pool(name + "_peaks", x, 0, frames - 1)
        return op(name, "Conv", peaks, shift, pads=[0, 1])

    # Locate the last audible voiced frame before sustained quiet. Ignore
    # low F0 estimates in silence and allow an unvoiced consonant in the gap.
    loud = op("loud", "Greater", "release/level", "fall/threshold")
    active = op("active", "And", loud, "fall/voiced")
    voiced = op("voiced", "Cast", active, to=TensorProto.FLOAT)
    last = op("last", "Sub", voiced, next_max("upcoming", voiced, 7))
    near = op("near", "Greater", "release/near", zero)
    anchor = op("anchor", "Where", near, op("end", "Max", last, zero), zero)

    # Pitch can cross the gate during a stop closure, after N has fallen.
    # Require two unvoiced frames so phase can reset before the next onset.
    off = op("off", "Sub", one, next_max("next_gate", "fall/count", 2))
    edge = op("edge", "Min", off, "fall/count", pool("recent", anchor, 4, 0))
    phase_trigger = op("phase", "Max", "fall/trigger", edge)
    # Smooth the vowel even if pitch continues through a quiet pause.
    smoothing = op("smooth", "Max", "fall/trigger", anchor)
    stage.insert_before("fall/ramp", {"fall/trigger": phase_trigger})
    recent = next(node for node in graph.node if node.name == "fall/recent")
    recent.input[0] = smoothing

    # Keep D+'s original final correction in the running phase. At the
    # other pauses only the last four increments can contribute before
    # the gate switches off. Discard these local cycles during the gap.
    phase = _Stage(graph, "local_phase/")
    op, const = phase.op, phase.const
    ramp = phase.pool("original_ramp", "fall/trigger", 1, 2)
    original = op("original", "Mul", ramp, "fall/lift")
    stable = op("stable", "Add", "release/pitch", original)
    flat = op("f0", "Squeeze", stable, "release/channel")
    raw = op("raw", "Cast", flat, to=TensorProto.DOUBLE)
    cycles = op("cycles", "Div", raw, const("rate", 80., np.float64))
    change = op("change", "Sub", "fall/amount", original)
    summed = op("sum", "Conv", change, const("kernel", [[[1., 1., 1., 1.]]]), pads=[3, 0])
    active = op("active", "Greater", "fall/ramp", zero)
    delta = op("delta", "Where", active, summed, zero)
    # Only the cumulative phase takes the base increments. The oscillator
    # still interpolates with the corrected increments inside each frame.
    index = next(i for i, node in enumerate(graph.node) if node.name == "/head/CumSum")
    graph.node[index].input[0] = cycles
    for offset, node in enumerate(phase.nodes):
        graph.node.insert(index + offset, node)

    local = _Stage(graph, "local_phase/")
    op = local.op
    flat = op("flat", "Squeeze", delta, "release/channel")
    extra = op("extra", "Div", op("double", "Cast", flat, to=TensorProto.DOUBLE), "local_phase/rate")
    total = "/head/CumSum_output_0"
    corrected = op("corrected", "Add", total, extra)
    local.insert_before("/head/Floor", {total: corrected})
    return len(stage.nodes) + len(phase.nodes) + len(local.nodes)


def _phrase_norm(graph):
    """Normalize both layers of the first pitch block within each phrase."""
    nodes = list(graph.node)
    index = {n.name: i for i, n in enumerate(nodes)}
    # N and F0 are parallel branches of the same LSTM. Compute N first.
    start = index["/F0.0/norm1/fc/Gemm"]
    mid = index["/N.0/norm1/fc/Gemm"]
    end = index["/N_proj/Conv"] + 1
    nodes[start:end] = nodes[mid:end] + nodes[start:mid]
    del graph.node[:]
    graph.node.extend(nodes)

    stage = _Stage(graph, "phrase/")
    op, c = stage.op, stage.const
    zero = c("zero", 0.)
    axis = c("axis", 2, np.int64)
    # Map 80 Hz loudness to the 40 Hz input of the pitch predictor.
    # Split once per sustained gap, excluding leading and trailing silence.
    peak = op("peak", "MaxPool", "/N_proj/Conv_output_0", kernel_shape=[7], strides=[2], pads=[3, 2])
    speech = op("speech", "Greater", peak, c("threshold", 2.))
    active = op("active", "Cast", speech, to=TensorProto.FLOAT)
    previous = op("previous", "Conv", active, c("lag", [[[1., 0.]]]), pads=[1, 0])
    left = op("left", "CumSum", active, axis, reverse=1)
    gap = op("gap", "Greater", op("drop", "Sub", previous, active), zero)
    internal = op("internal", "And", gap, op("later", "Greater", left, zero))
    breaks = op("breaks", "Cast", internal, to=TensorProto.INT64)
    ids = op("ids", "CumSum", breaks, axis)
    last = op("last", "ReduceMax", ids, keepdims=0)
    one = c("one", 1, np.int64)
    groups = op("groups", "Range", c("first", 0, np.int64), op("count", "Add", last, one), one)
    column = op("column", "Unsqueeze", groups, c("column_axis", [1], np.int64))
    member = op("member", "Cast", op("equal", "Equal", ids, column), to=TensorProto.FLOAT)
    assignment = op("assignment", "Transpose", member, perm=[0, 2, 1])
    channel_axis = c("channel_axis", [1], np.int64)
    sizes = op("sizes", "ReduceSum", assignment, channel_axis, keepdims=1)
    split = op("split", "Greater", last, c("none", 0, np.int64))
    epsilon = c("epsilon", 1e-5)
    # For single phrases keep the original InstanceNormalization exactly.
    added = 0
    for number in (1, 2):
        layer = next(n for n in nodes if n.name == f"/F0.0/norm{number}/norm/InstanceNormalization")
        x, gain, bias = layer.input
        if number == 2:
            stage = _Stage(graph, "phrase_second/")
            op = stage.op

        def moment(name, values):
            local_sum = op(name + "_sum", "MatMul", values, assignment)
            grouped = op(name + "_grouped", "Div", local_sum, sizes)
            return op(name, "MatMul", grouped, member)

        mu = moment("mean", x)
        second = moment("second", op("square", "Mul", x, x))
        variance = op("variance", "Sub", second, op("mean_square", "Mul", mu, mu))
        safe = op("positive", "Max", variance, zero)
        std = op("std", "Sqrt", op("safe", "Add", safe, epsilon))
        normalized = op("normalized", "Div", op("center", "Sub", x, mu), std)
        scale = op("scale", "Unsqueeze", gain, channel_axis)
        offset = op("offset", "Unsqueeze", bias, channel_axis)
        adjusted = op("adjusted", "Add", op("scaled", "Mul", normalized, scale), offset)
        original = layer.output[0]
        result = op("result", "Where", split, adjusted, original)
        consumer = next(n for n in nodes if original in n.input)
        stage.insert_before(consumer.name, {original: result})
        added += len(stage.nodes)
    return added


def build_a(model_bytes):
    """Extend D+ to internal pauses and predict pitch with phrase-local statistics."""
    model = load_model_from_string(build_d_plus(model_bytes))
    added = _extend_fall(model.graph) + _phrase_norm(model.graph)
    assert D_PLUS_SEED - added == A_SEED
    return model.SerializeToString()
