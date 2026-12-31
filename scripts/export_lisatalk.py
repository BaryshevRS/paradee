"""Export both LisaTalk runtimes from the same Paradee 1.3 INT8 graph."""
from pathlib import Path
import json
import numpy as np
import onnxruntime as ort
from paradee._phrase import build_a
from patch_paradee_phones import patch

source = Path("paradee_int8.onnx")
variant = Path("variant_a.onnx")
variant.write_bytes(build_a(source.read_bytes()))
model = Path("paradee_int8_a_phones.onnx")
patch(variant, model)
web = model.with_suffix(".ort")
options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
options.optimized_model_filepath = str(web)
ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

vocab = json.loads(Path("config.json").read_text())["vocab"]
ids = [0, *[vocab[c] for c in "həlˈoʊ"], 0]
inputs = dict(input_ids=np.array([ids], np.int64), voice=np.array([0], np.int64),
              speed=np.array([1], np.float32))
durations = []
for artifact in (model, web):
    session = ort.InferenceSession(str(artifact), providers=["CPUExecutionProvider"])
    audio, frames = session.run(["waveform", "phone_frames"], inputs)
    assert frames.size == len(ids) and frames.min() > 0
    assert audio.size == frames.sum() * 600 and np.isfinite(audio).all()
    assert np.abs(audio).max() > 0.01
    durations.append(frames)
np.testing.assert_array_equal(*durations)
