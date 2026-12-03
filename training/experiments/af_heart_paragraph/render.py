"""Reproduce the full-paragraph af_heart listening experiment from frozen phonemes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference, utils
import onnxruntime as ort
import soundfile as sf


HERE = Path(__file__).resolve().parent
TRAINING = HERE.parents[1]
ACOUSTICS = ["/decode.3/Mul_output_0", "/Squeeze_output_0"]
DURATION = "/Clip_output_0"
SAMPLE_RATE = 24000
HOP = 300  # One acoustic frame is 12.5 ms; one duration frame is 25 ms.
WORD_START = 1193  # Measured in the full paragraph on the acoustic frame grid.
DONOR_START = 143  # The corresponding lead-in in the short reference.
GAIN = 0.5517859724601755  # RMS match on 14.950–15.050 s in the original run.


def prosody_graph(path, vocab):
    model = onnx.load(path)
    graph = model.graph
    index, embedding = next((i, n) for i, n in enumerate(graph.node)
                            if n.name == "/bert/embeddings/word_embeddings/Gather")
    output = embedding.output[0]
    embedding.output[0] = "literal_prosody"
    graph.input.append(helper.make_tensor_value_info("blend", TensorProto.FLOAT, [1, "tokens", 1]))
    graph.initializer.append(numpy_helper.from_array(np.array(vocab[" "], np.int64), "space_token"))
    nodes = [
        helper.make_node("Gather", [embedding.input[0], "space_token"], ["space_prosody"], axis=0),
        helper.make_node("Sub", ["space_prosody", "literal_prosody"], ["space_delta"]),
        helper.make_node("Mul", ["space_delta", "blend"], ["adjustment"]),
        helper.make_node("Add", ["literal_prosody", "adjustment"], [output]),
    ]
    for offset, node in enumerate(nodes, 1):
        graph.node.insert(index + offset, node)
    graph.output.append(helper.make_tensor_value_info(DURATION, TensorProto.FLOAT, ["tokens"]))
    onnx.checker.check_model(model, full_check=True)
    return shape_inference.infer_shapes(model)


def input_feed(phonemes, vocab, soften):
    weights = {",": .45, ".": .45, "“": .75, "”": .75} if soften else {}
    ids = [0, *[vocab[c] for c in phonemes], 0]
    return {
        "input_ids": np.array([ids], np.int64),
        "speed": np.ones(1, np.float32),
        "voice": np.zeros(1, np.int64),
        "blend": np.array([0, *[weights.get(c, 0) for c in phonemes], 0], np.float32).reshape(1, -1, 1),
    }


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def predictor(model, outputs=ACOUSTICS):
    front = utils.Extractor(model).extract_model(["input_ids", "speed", "voice", "blend"], [*outputs, DURATION])
    index, duration_node = next((i, n) for i, n in enumerate(front.graph.node) if DURATION in n.output)
    duration_node.output[0] = "predicted_duration"
    front.graph.node.insert(index + 1, helper.make_node(
        "ScatterElements", ["predicted_duration", "indices", "frames"], [DURATION], axis=0))
    for name, dtype in [("indices", TensorProto.INT64), ("frames", TensorProto.FLOAT)]:
        front.graph.input.append(helper.make_tensor_value_info(name, dtype, ["count"]))
    return session(front)


def prepare(model, inputs, vocab):
    front = predictor(model)
    paragraph = input_feed(inputs["phonemes"], vocab, soften=True)
    donor = input_feed(inputs["reference_phonemes"], vocab, soften=False)
    token = inputs["reference_vowel_token"]
    assert inputs["reference_phonemes"][token - 1:token + 1] == "I "
    *base, duration = front.run(None, {**paragraph, "indices": np.array([], np.int64), "frames": np.array([], np.float32)})
    *reference, ref_duration = front.run(None, {**donor, "indices": np.array([token], np.int64),
                                               "frames": np.array([8], np.float32)})
    assert ref_duration[token] == 8
    word_inputs = {}
    for name, target, source in zip(ACOUSTICS, base, reference):
        count = min(source.shape[-1] - DONOR_START, target.shape[-1] - WORD_START)
        mix = np.ones(count, np.float32)
        mix[:3] = [0, .5, 1]
        segment = target[..., WORD_START:WORD_START + count]
        segment += mix * (source[..., DONOR_START:DONOR_START + count] - segment)
        word_inputs[name] = target

    head = utils.Extractor(model).extract_model(ACOUSTICS, ["waveform"])
    rng, = [n for n in head.graph.node if n.op_type == "RandomNormalLike"]
    noise_name = rng.output[0]
    noise_info = helper.make_tensor_value_info(noise_name, TensorProto.FLOAT, [1, "samples"])
    model.graph.output.append(noise_info)
    ort.set_seed(42)
    _, noise = session(model).run(["waveform", noise_name], paragraph)
    head.graph.node.remove(rng)
    head.graph.input.append(noise_info)
    word_inputs[noise_name] = noise
    assert noise.size == int(duration.sum()) * 2 * HOP
    ref_end = int(ref_duration[:token + 1].sum()) * 2 * HOP
    end = (WORD_START - DONOR_START) * HOP + ref_end - 2 * HOP
    return session(head), word_inputs, end


def render(head, feeds, end, falling):
    if falling:
        # Keep the consonants and the attack of /aɪ/. Lower the latter part by
        # three semitones, with zero slope at the two ends of the transition.
        pitch = feeds[ACOUSTICS[1]].copy()
        seconds = np.arange(pitch.shape[-1]) * HOP / SAMPLE_RATE
        progress = np.clip((seconds - 15.15) / .225, 0, 1)
        semitones = -3 * (.5 - .5 * np.cos(np.pi * progress))
        pitch *= np.exp2(semitones / 12).astype(np.float32)
        feeds = {**feeds, ACOUSTICS[1]: pitch}
    waveform = head.run(None, feeds)[0][0]
    start = WORD_START * HOP
    waveform[start:start + 600] *= np.linspace(1, GAIN, 600)
    waveform[start + 600:] *= GAIN
    waveform[end - 2100:end] *= .5 + .5 * np.cos(np.linspace(0, np.pi, 2100))
    waveform[end:] = 0
    assert np.isfinite(waveform).all() and np.abs(waveform).max() < 1
    return waveform


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=TRAINING / "hf/paradee-1.3")
    parser.add_argument("--out", type=Path, required=True, help="directory for both listening files")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    vocab = json.loads((args.model_dir / "config.json").read_text())["vocab"]
    model = prosody_graph(args.model_dir / "paradee_int8.onnx", vocab)
    head, feeds, end = prepare(model, json.loads((HERE / "input.json").read_text()), vocab)
    for suffix in ("reference", "falling"):
        path = args.out / f"emma-lisa-full-paragraph-goodbye-{suffix}.wav"
        sf.write(path, render(head, feeds, end, suffix == "falling"), SAMPLE_RATE, subtype="PCM_16")
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path)
