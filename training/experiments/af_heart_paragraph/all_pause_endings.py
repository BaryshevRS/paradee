"""Apply the rated 'today' donor to af_heart speech at measured pauses."""
import argparse
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf

from paradee import Paradee, SAMPLE_RATE
from paradee._pauses import pcm16

MODEL_DIR = Path(__file__).resolve().parents[2] / "hf/paradee-1.3"


class PauseSpeech:
    def __init__(self, workers=3):
        if workers < 1:
            raise ValueError("workers must be positive")
        self.workers = workers
        ort.set_seed(42)
        self.speech = Paradee(version="1.3", repair_pauses=True,
                              model_path=MODEL_DIR / "paradee_int8.onnx",
                              config_path=MODEL_DIR / "config.json")

    def chunk(self, phonemes):
        result, _, stock, log = self.speech._repair.run(self.speech.session, phonemes, self.workers)
        return pcm16(stock), pcm16(result), log

    def generate(self, text):
        for phones in self.speech._chunks(text, "af_heart"):
            yield self.chunk(phones)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text",nargs="?",help="English text (default: stdin)")
    parser.add_argument("-o","--out",required=True,type=Path)
    parser.add_argument("--ab",type=Path,help="Also write stock then patched speech")
    args = parser.parse_args()
    if args.ab and args.ab.resolve()==args.out.resolve():
        parser.error("--ab and --out require different paths")
    text = args.text if args.text is not None else sys.stdin.read()
    stock,patched = [],[]
    length=0
    for original,result,log in PauseSpeech().generate(text):
        for t,word,window in log:
            print(f"{length/SAMPLE_RATE+t:.3f}s  {word}  "+("patched" if window else "skipped"))
        stock.append(original)
        patched.append(result)
        length+=len(original)
    if not length:
        parser.error("Provide text containing speech")
    output = np.concatenate(patched)
    sf.write(args.out,output,SAMPLE_RATE,subtype="PCM_16")
    if args.ab:
        gap = np.zeros(round(.6*SAMPLE_RATE),np.int16)
        sf.write(args.ab,np.concatenate([*stock,gap,output]),SAMPLE_RATE,subtype="PCM_16")


if __name__=="__main__":
    main()
