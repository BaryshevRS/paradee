"""Generate Paradee 1.3 af_heart speech with an opt-in repair for Emma and Lisa before acoustic pauses."""
import argparse
import csv
from pathlib import Path
import re
import sys

import numpy as np
import onnx
from onnx import shape_inference, utils
import onnxruntime as ort
import soundfile as sf

from contextual_endings import find_releases
from ending_atlas import HERE, OUT, VOICE
from harmonic_sidebands import PHASE, FILTER_IM, FILTER_RE
from labeled_releases import RATE, rise, tail_window
from name_releases import match_bands, spectral_band, stabilize_phase
from paradee import Paradee
from pause_branches import MODEL_DIR
from render import ACOUSTICS, DURATION, HOP, session


def regularize_periods(signal, phase, pitch, start, end):
    center = (start+end)//2
    voiced = np.repeat(pitch>50,HOP)
    if not voiced[center]:
        return signal
    left = np.flatnonzero(~voiced[:center])
    right = np.flatnonzero(~voiced[center:])
    t = np.arange(max(start-3600, int(left[-1]+1) if left.size else 0),
                  min(end+1800, int(center+right[0]) if right.size else signal.size))
    cycles = np.unwrap(phase[t].astype(float)*2*np.pi)/(2*np.pi)
    if t.size<2 or np.any(np.diff(cycles)<=0) or cycles[-1]-cycles[0]<10:
        return signal
    weights = np.array([1,8,28,56,70,56,28,8,1])/256
    average = sum(w*np.interp(cycles+lag,cycles,signal[t])
                  for lag,w in zip(range(-4,5),weights,strict=True))
    mix = rise((cycles-cycles[0]-1)/3)*rise((cycles[-1]-cycles-1)/3)
    result = signal.copy()
    result[t] += mix*(average-signal[t])
    return result


class NameSpeech:
    def __init__(self):
        path = MODEL_DIR/"paradee_int8.onnx"
        model = shape_inference.infer_shapes(onnx.load(path))
        self.noise = next(n.output[0] for n in model.graph.node if n.op_type=="RandomNormalLike")
        self.outputs = ["waveform",DURATION,*ACOUSTICS,PHASE,self.noise]
        info = {v.name:v for v in model.graph.value_info}
        names = {v.name for v in model.graph.output}
        model.graph.output.extend(info[n] for n in self.outputs if n not in names)
        ort.set_seed(42)
        self.speech = Paradee(version="1.3", smooth_releases=False,
                              model_path=str(path),config_path=str(MODEL_DIR/"config.json"))
        ort.set_seed(42)
        self.trace = session(model)
        cut = utils.Extractor(model).extract_model
        self.filters = session(cut(ACOUSTICS,[FILTER_RE,FILTER_IM]))
        self.head = session(cut([*ACOUSTICS,self.noise,FILTER_RE,FILTER_IM],["waveform"]))

    def render(self,phones,name=None):
        stock,durations = self.speech._run(phones,1.,VOICE)
        feed = {"input_ids":np.array([[0,*[self.speech.vocab[c] for c in phones if c in self.speech.vocab],0]],np.int64),
                "speed":np.ones(1,np.float32),"voice":np.array([0],np.int64)}
        # Advance both random generators for every chunk, including unmodified sentences.
        ref = dict(zip(self.outputs,self.trace.run(self.outputs,feed),strict=True))
        if not name:
            return stock,stock
        phones = ''.join(c for c in phones if c in self.speech.vocab)
        pitch = ref[ACOUSTICS[1]][0]
        if not np.array_equal(durations,ref[DURATION]):
            raise ValueError("Native and diagnostic model timings differ")
        spans = []
        for release in find_releases(phones,durations,pitch[None],stock):
            # In running speech, four quiet frames can occur during articulation.
            # Require six consecutive quiet frames (75 ms) for these vowel releases.
            if release.pause_end-release.pause < 6:
                continue
            if release.word.strip().replace("ˈ","").replace("ˌ","") not in {"ɛmə","lisə"}:
                continue
            try:
                start,end = tail_window(stock,pitch,release.start,release.pause)
            except ValueError:
                continue
            spans.append((start,end,release.pause_end*HOP))
        if not spans:
            return stock,stock
        acoustic = {k:ref[k] for k in ACOUSTICS}
        real,imag = self.filters.run(None,acoustic)
        def decode(re,im,exc):
            return self.head.run(None,{**acoustic,self.noise:exc,FILTER_RE:re,FILTER_IM:im})[0][0]
        zero = np.zeros_like(ref[self.noise])
        harmonic = decode(real,imag,zero)
        noise = ref["waveform"][0]-harmonic
        stable = match_bands(stabilize_phase(real,imag,zero,decode),harmonic)
        result = stock.astype(float)
        for start,end,pause_end in spans:
            result += self._release_delta(stable,harmonic,noise,ref[PHASE].ravel(),pitch,start,end,pause_end)
        return result,stock

    @staticmethod
    def _release_delta(stable,harmonic,noise,phase,pitch,start,end,pause_end):
        voiced_tone = regularize_periods(stable,phase,pitch,start,end)
        voiced_tone = match_bands(voiced_tone,harmonic)
        noisy_band = spectral_band(noise,1000,3100,300)
        voiced_band = spectral_band(voiced_tone,1000,3100,300)
        kernel = np.hanning(901)
        kernel /= kernel.sum()
        def power(signal):
            return np.convolve(signal*signal,kernel,"same")
        remaining = .4
        gain = np.sqrt(1+(1-remaining**2)*power(noisy_band)/(power(voiced_band)+1e-12)).clip(1,2.4)
        t = np.arange(len(harmonic))
        strength = rise((np.interp(t/HOP,np.arange(pitch.size),pitch)-70)/55)
        stop = min(end+6*HOP,pause_end)
        amount = rise((t-start+6*HOP)/(1.5*HOP))*rise((stop-t)/(2*HOP))
        delta = voiced_tone-harmonic+strength*((gain-1)*voiced_band-(1-remaining)*noisy_band)
        return amount*delta

    def text(self,text):
        for sentence in self.speech._sentences(text):
            named = re.search(r"\b(?:Emma|Lisa)\b",sentence,re.I)
            for phones in self.speech._chunks(sentence,VOICE):
                yield self.render(phones, bool(named))[0]


def example(engine):
    # Reuse the two takes the listener rated, including their exact stock noise.
    original,rate = sf.read(OUT,dtype="int16")
    assert rate==RATE
    with (HERE/"ending_ratings.csv").open() as f:
        for row in csv.DictReader(f):
            word = row["word"]
            phones = engine.speech.phonemize(row["sentence"])
            result,stock = engine.render(phones,word in ("Emma","Lisa"))
            if word in ("Emma","Lisa"):
                pcm = original[int(row["start_sample"]):int(row["end_sample"])]
                assert np.array_equal(np.floor(stock.astype(float)*32768).astype("int16"),pcm)
                if word=="Lisa":
                    yield np.zeros(round(.45*RATE))
                yield result
                if word=="Lisa":
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--example",action="store_true",help="render the two rated names in sequence")
    source.add_argument("text",nargs="?",help="English text, or - for stdin")
    parser.add_argument("-o","--out",required=True,type=Path)
    args = parser.parse_args()
    engine = NameSpeech()
    signals = list(example(engine) if args.example else engine.text(sys.stdin.read() if args.text=="-" else args.text))
    if not signals:
        parser.error("no speech to render")
    result = np.concatenate(signals)
    if not np.isfinite(result).all() or np.max(np.abs(result))>=1:
        raise ValueError("Invalid signal or insufficient output headroom")
    pcm = np.floor(result.astype(float)*32768).astype("int16")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    sf.write(args.out,pcm,RATE,subtype="PCM_16")
    actual,rate = sf.read(args.out,dtype="int16")
    assert rate==RATE and np.array_equal(actual,pcm)
    print(f"{args.out} ({len(actual)/RATE:.2f} s)")


if __name__=="__main__":
    main()
