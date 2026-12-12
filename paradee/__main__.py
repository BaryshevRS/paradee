"""python -m paradee "Hello there." -o hello.wav"""
import argparse, sys, wave
from pathlib import Path
import numpy as np
from . import Paradee, SAMPLE_RATE


def main():
    ap = argparse.ArgumentParser(prog="paradee", description="Speak text with Paradee and save a WAV file.")
    ap.add_argument("text", nargs="?", help="text to speak (read from stdin when omitted)")
    ap.add_argument("-o", "--out", default="paradee.wav")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--voice", default="af_heart", help="English: af_heart, bf_isabella, am_puck, bm_fable. Hindi: hf_alpha, hm_omega. French: ff_siwis. Spanish: em_alex. (1.2: the English four; 1.0 and 1.1: af_heart only)")
    ap.add_argument("--fp32", action="store_true", help="use the fp32 model instead of int8")
    ap.add_argument("--model-version", default="1.3", choices=["1.3", "1.2", "1.1", "1.0"])
    ap.add_argument("--g2p", default="paradee", choices=["paradee", "espeak"], help="phonemes from Paradee's own G2P (default) or from eSpeak NG (needs paradee[espeak])")
    releases = ap.add_mutually_exclusive_group()
    releases.add_argument("--smooth-releases", action=argparse.BooleanOptionalAction,
                          help="smooth releases in ONNX (default for 1.3 INT8, af_heart, speed 1.0)")
    releases.add_argument("--repair-pauses", action="store_true",
                          help="resynthesize releases before pauses (1.3 INT8, af_heart, speed 1.0)")
    ap.add_argument("--model-dir", type=Path, help="directory with config.json and the local ONNX file")
    a = ap.parse_args()
    if a.model_version != "1.3" or a.fp32 or a.voice != "af_heart" or a.speed != 1:
        if a.repair_pauses or a.smooth_releases:
            ap.error("Release processing requires Paradee 1.3 INT8, af_heart and speed 1.0")
        a.smooth_releases = False
    processing = a.repair_pauses or a.smooth_releases is not False
    text = a.text if a.text is not None else sys.stdin.read()
    local = {}
    if a.model_dir:
        local = {"config_path": a.model_dir / "config.json",
                 "model_path": a.model_dir / ("paradee.onnx" if a.fp32 else "paradee_int8.onnx")}
    if processing:
        import onnxruntime as ort
        from ._smoothing import REFERENCE_SEED
        ort.set_seed(42 if a.repair_pauses else REFERENCE_SEED)
    tts = Paradee(version=a.model_version, quantized=not a.fp32, g2p=a.g2p,
                  repair_pauses=a.repair_pauses, smooth_releases=a.smooth_releases, **local)
    audio = tts(text, speed=a.speed, voice=a.voice)
    if processing:
        from ._pauses import pcm16
        pcm = pcm16(audio)
    else:
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(a.out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SAMPLE_RATE); w.writeframes(pcm.tobytes())
    print(f"wrote {a.out} ({len(audio) / SAMPLE_RATE:.1f} s)")


if __name__ == "__main__":
    main()
