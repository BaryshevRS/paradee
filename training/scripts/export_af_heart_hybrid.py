"""Join Paradee 1.3's text side and Teacher in the Loop's af_heart ONNX decoder."""

import argparse
from pathlib import Path

import onnx
from onnx import compose, shape_inference, utils


# Both released exporters name the aligned text features, pitch and energy alike.
ACOUSTIC_OUTPUTS = ["/MatMul_1_output_0", "/Squeeze_output_0", "/Squeeze_1_output_0"]
DURATIONS = "/Clip_output_0"


def build(paradee: onnx.ModelProto, compact: onnx.ModelProto) -> onnx.ModelProto:
    text = utils.Extractor(shape_inference.infer_shapes(paradee)).extract_model(
        ["input_ids", "speed", "voice"], ACOUSTIC_OUTPUTS + [DURATIONS]
    )
    decoder = utils.Extractor(shape_inference.infer_shapes(compact)).extract_model(
        ACOUSTIC_OUTPUTS, ["waveform"]
    )
    prefix = "compact/"
    decoder = compose.add_prefix(decoder, prefix)
    model = compose.merge_models(
        text,
        decoder,
        io_map=[(name, prefix + name) for name in ACOUSTIC_OUTPUTS],
        outputs=[prefix + "waveform", DURATIONS],
        name="paradee_1_3_af_heart_compact",
    )
    model.graph.node.append(onnx.helper.make_node("Identity", [prefix + "waveform"], ["waveform"]))
    outputs = {output.name: output for output in model.graph.output}
    waveform = outputs[prefix + "waveform"]
    waveform.name = "waveform"
    del model.graph.output[:]
    # Paradee's runtime exposes the duration tensor when it loads the graph.
    model.graph.output.extend([waveform])
    onnx.helper.set_model_props(model, {"voice": "af_heart (index 0)", "sample_rate": "24000"})
    onnx.checker.check_model(model, full_check=True)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paradee", type=Path, help="Released Paradee 1.3 ONNX file")
    parser.add_argument("compact", type=Path, help="Released Teacher in the Loop af_heart ONNX file")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = build(onnx.load(args.paradee), onnx.load(args.compact))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)
    print(f"{args.output}: {args.output.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
