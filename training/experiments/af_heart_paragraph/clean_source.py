"""C with a power bound on the harmonic source, for Paradee 1.3 INT8 only."""
import hashlib
from pathlib import Path

import onnx

from paradee._smoothing import _bound_source, smooth_releases
from paradee.tts import INT8_13_SHA256

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "hf/paradee-1.3/paradee_int8.onnx"
DEST = ROOT / "out/pause-check"
OUTPUT = DEST / "paradee_int8_c_plus.onnx"


def build(raw):
    """Keep the original C release detector, harmonic filter and noise branches."""
    if hashlib.sha256(raw).hexdigest() != INT8_13_SHA256:
        raise ValueError("Expected the original Paradee 1.3 INT8 model")
    model = onnx.load_model_from_string(smooth_releases(raw))
    _bound_source(model.graph)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes(build(MODEL.read_bytes()))
    print(OUTPUT, hashlib.sha256(OUTPUT.read_bytes()).hexdigest())
