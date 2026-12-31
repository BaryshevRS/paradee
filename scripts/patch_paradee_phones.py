"""Expose Paradee 1.3's predicted token frame counts without changing its audio graph.

Usage: python scripts/patch_paradee_phones.py INPUT.onnx OUTPUT.onnx
Requires the developer-only ``onnx`` package. Model files stay in ignored .cache/.
"""

import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def patch(source: Path, destination: Path) -> None:
    model = onnx.load(source)
    if len(model.graph.output) != 1 or model.graph.output[0].name != "waveform":
        raise ValueError("Expected the published Paradee 1.3 waveform-only graph")
    producers = {output: node for node in model.graph.node for output in node.output}
    candidates = []
    for node in model.graph.node:
        if node.op_type != "CumSum":
            continue
        cast = producers.get(node.input[0])
        clip = producers.get(cast.input[0]) if cast and cast.op_type == "Cast" else None
        rounded = producers.get(clip.input[0]) if clip and clip.op_type == "Clip" else None
        divide = producers.get(rounded.input[0]) if rounded and rounded.op_type == "Round" else None
        if divide and divide.op_type == "Div" and "speed" in divide.input:
            candidates.append(cast.output[0])
    if len(candidates) != 1:
        raise ValueError(f"Expected one predicted-duration tensor, found {len(candidates)}")
    model.graph.node.append(helper.make_node("Identity", candidates, ["phone_frames"],
                                             name="ExposePhoneFrames"))
    model.graph.output.append(helper.make_tensor_value_info("phone_frames", TensorProto.INT64,
                                                            ["tokens"]))
    onnx.checker.check_model(model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    patch(args.source, args.destination)
    print(f"Exposed Paradee phone_frames in {args.destination}")
