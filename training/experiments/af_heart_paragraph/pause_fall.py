"""Audition the D+ release correction at internal and terminal pauses in Paradee 1.3."""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto
import onnxruntime as ort
import soundfile as sf

from paradee import Paradee
from paradee._pauses import pcm16
from paradee._smoothing import D_PLUS_SEED, PITCH, _Stage, build_d_plus
from paradee.tts import DURATIONS, INT8_13_SHA256, SAMPLE_RATE, _with_output

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "hf/paradee-1.3"
OUT = HERE.parents[1] / "out/pause-fall"
TEXT = (
    "So you enjoy games like that.",
    "What do you like most about it — the story, the driving, or just messing around in the city?",
)
NOISE = "/head/RandomNormalLike_output_0"
PHASE = "/head/Add_3_output_0"


def extend_fall(model):
    graph = model.graph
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
    onnx.checker.check_model(model, full_check=True)
    return D_PLUS_SEED - len(stage.nodes) - len(phase.nodes) - len(local.nodes)


def session(data, seed, taps):
    for name in taps:
        data = _with_output(data, name)
    ort.set_seed(seed)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])


def main():
    source = MODEL / "paradee_int8.onnx"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == INT8_13_SHA256
    speech = Paradee(model_path=source, config_path=MODEL / "config.json", smooth_releases=False)
    base = build_d_plus(source.read_bytes())
    model = onnx.load_model_from_string(base)
    seed = extend_fall(model)
    taps = (DURATIONS, PITCH, NOISE, PHASE, "fall/trigger")
    OUT.mkdir(exist_ok=True, parents=True)

    def compare(phones, dry, wet):
        args = {
            "input_ids": np.array([[0, *[speech.vocab[c] for c in phones if c in speech.vocab], 0]], np.int64),
            "speed": np.ones(1, np.float32),
            "voice": np.zeros(1, np.int64),
        }
        a, dur, pitch, noise, phase, trigger = dry.run(None, args)
        b, timing, f0, excitation, updated, original, anchor, edge, amount = wet.run(None, args)
        for left, right in ((dur, timing), (pitch, f0), (noise, excitation), (trigger, original)):
            np.testing.assert_array_equal(left, right)
        assert a.shape == b.shape and np.isfinite(b).all() and np.abs(b).max() < 1
        affected = np.zeros(phase.size, bool)
        for k in np.flatnonzero(amount):
            affected[max(0, k * 300 - 150):(k + 4) * 300 + 150] = True
        np.testing.assert_array_equal(phase.ravel()[~affected], updated.ravel()[~affected])
        print("D+ / pauses / edges / pitch changes", *[np.flatnonzero(v)/80 for v in (trigger, anchor, edge, amount)])
        return a[0], b[0]

    def save(name, chunks):
        # Start each listening example from the approved D+ seed.
        dry = session(base, D_PLUS_SEED, taps)
        wet = session(model.SerializeToString(), seed, (*taps, "pause/anchor", "pause/edge", "fall/amount"))
        pairs = [compare(phones, dry, wet) for phones in chunks]
        a, b = [np.concatenate(parts) for parts in zip(*pairs, strict=True)]
        gap = np.zeros(round(.75 * SAMPLE_RATE), np.float32)
        for suffix, audio in (("-ab", np.concatenate([a, gap, b])), ("", b)):
            sf.write(OUT / (name + suffix + ".wav"), pcm16(audio), SAMPLE_RATE, subtype="PCM_16")
        changes = np.flatnonzero(a != b)
        print(name, len(a)/SAMPLE_RATE, [(int(span[0])/SAMPLE_RATE, int(span[-1])/SAMPLE_RATE)
              for span in np.split(changes, np.flatnonzero(np.diff(changes) > 600) + 1) if span.size])

    save("that-it", [speech.phonemize(s) for s in TEXT])
    save("paragraph", [json.loads((HERE / "input.json").read_text())["phonemes"]])


if __name__ == "__main__":
    main()
