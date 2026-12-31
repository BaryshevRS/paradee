"""Probe the influence of distant speech on the first F0 block in 1.3."""
import hashlib

import numpy as np
import onnx
from onnx import TensorProto
import soundfile as sf

from paradee import Paradee
from paradee._pauses import pcm16
from paradee._smoothing import LEVEL, PITCH, _Stage, build_d_plus
from paradee.tts import DURATIONS, INT8_13_SHA256, SAMPLE_RATE
from pause_fall import MODEL, NOISE, OUT, TEXT, extend_fall, session


def phrase_norm(model, prior_frames=40., *, full_block=False):
    """Estimate F0 statistics by breath group with an utterance-level prior."""
    graph = model.graph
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
    # The first experiment used one second of global statistics for short groups.
    prior = c("prior", prior_frames)
    total = op("total", "Add", sizes, prior)

    split = op("split", "Greater", last, c("none", 0, np.int64))
    epsilon = c("epsilon", 1e-5)
    added = 0
    for number in range(1, 3 if full_block else 2):
        layer = next(n for n in nodes if n.name == f"/F0.0/norm{number}/norm/InstanceNormalization")
        x, gain, bias = layer.input
        if number == 2:
            stage = _Stage(graph, "phrase_second/")
            op = stage.op

        def moment(name, values):
            average = op(name + "_average", "ReduceMean", values, axes=[2], keepdims=1)
            global_sum = op(name + "_prior", "Mul", average, prior)
            local_sum = op(name + "_sum", "MatMul", values, assignment)
            numerator = op(name + "_numerator", "Add", local_sum, global_sum)
            grouped = op(name + "_grouped", "Div", numerator, total)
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
    onnx.checker.check_model(model, full_check=True)
    return added


def engines(prior=40., *, full_block=False):
    source = MODEL / "paradee_int8.onnx"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == INT8_13_SHA256
    speech = Paradee(model_path=source, config_path=MODEL / "config.json", smooth_releases=False)
    model = onnx.load_model_from_string(build_d_plus(source.read_bytes()))
    seed = extend_fall(model)
    taps = (DURATIONS, PITCH, LEVEL, NOISE)
    reference = session(model.SerializeToString(), seed, taps)
    seed -= phrase_norm(model, prior, full_block=full_block)
    candidate = session(model.SerializeToString(), seed, (*taps, "phrase/active"))
    return speech, reference, candidate


def compare(phones, speech, reference, candidate):
    inputs = {
        "input_ids": np.array([[0, *[speech.vocab[c] for c in phones if c in speech.vocab], 0]], np.int64),
        "speed": np.ones(1, np.float32),
        "voice": np.zeros(1, np.int64),
    }
    a, d, p, n, noise = reference.run(None, inputs)
    b, timing, f0, loudness, excitation, active = candidate.run(None, inputs)
    for x, y in ((d, timing), (n, loudness), (noise, excitation)):
        np.testing.assert_array_equal(x, y)
    assert a.shape == b.shape and np.isfinite(b).all() and np.abs(b).max() < 1
    groups = np.flatnonzero(np.diff(np.r_[0, active.ravel()]) == 1)
    if len(groups) <= 1:
        np.testing.assert_array_equal(a, b)
    return a[0], b[0], d, p[0], f0[0], groups


def render(prior, full_block):
    speech, ref, trial = engines(prior, full_block=full_block)
    pairs = []
    for text in TEXT:
        phones = speech.phonemize(text)
        a, b, d, p, f, groups = compare(phones, speech, ref, trial)
        print(text, groups / 40, "mean change", np.mean(abs(p-f)))
        if "ɪt" in phones:
            index = phones.index("ɪt") + 1
            start = int(d[:index].sum()) * 2 - 6
            print(p[start:start+8], f[start:start+8])
        pairs.append((a, b))
    before, after = [pcm16(np.concatenate(parts)) for parts in zip(*pairs, strict=True)]
    return before, after


def main():
    before, after = render(40., False)
    OUT.mkdir(exist_ok=True, parents=True)
    previous = OUT / "that-it.wav"
    if previous.exists():
        np.testing.assert_array_equal(before, sf.read(previous, dtype="int16")[0])
    gap = np.zeros(round(.75 * SAMPLE_RATE), np.int16)
    sf.write(OUT / "phrase-norm-ab.wav", np.concatenate([before, gap, after]), SAMPLE_RATE)
    sf.write(OUT / "phrase-norm.wav", after, SAMPLE_RATE)
    reference, full = render(0., True)
    np.testing.assert_array_equal(reference, before)
    sf.write(OUT / "phrase-block-ab.wav", np.concatenate([after, gap, full]), SAMPLE_RATE)
    sf.write(OUT / "phrase-block.wav", full, SAMPLE_RATE)


if __name__ == "__main__":
    main()
