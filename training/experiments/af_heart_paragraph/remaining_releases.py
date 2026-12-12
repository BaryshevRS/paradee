"""Audit the user's labeled vowel and consonant endings in their actual Paradee 1.3 takes."""
import csv
import json

import numpy as np
import onnx
from onnx import shape_inference, utils
import onnxruntime as ort
import soundfile as sf

from contextual_endings import WORD, pause_ranges
from ending_atlas import HERE, OUT, VOICE, VOWELS
from harmonic_sidebands import PHASE, FILTER_IM, FILTER_RE
from labeled_releases import RATE, db, rise
from name_releases import cycle_difference, match_bands, spectral_band, stabilize_phase
from name_speech import NameSpeech, regularize_periods
from paradee import Paradee
from pause_branches import BURST, MODEL_DIR, ASR, N, STYLE
from render import ACOUSTICS, DURATION, HOP, session


class Trace:
    def __init__(self):
        path = MODEL_DIR/"paradee_int8.onnx"
        ort.set_seed(42)
        self.speech = Paradee(version="1.3", smooth_releases=False,
                              model_path=str(path),config_path=str(MODEL_DIR/"config.json"))
        self.model = shape_inference.infer_shapes(onnx.load(path))
        self.noise = next(n.output[0] for n in self.model.graph.node if n.op_type=="RandomNormalLike")
        self.outputs = ["waveform",DURATION,*ACOUSTICS,self.noise,PHASE,BURST,ASR,N,STYLE]
        known = {v.name:v for v in self.model.graph.value_info}
        external = {v.name for v in self.model.graph.output}
        self.model.graph.output.extend(known[n] for n in self.outputs if n not in external)
        ort.set_seed(42)
        self.run = session(self.model)
        self.cut = utils.Extractor(self.model).extract_model
        self.head = session(self.cut([*ACOUSTICS,self.noise],["waveform"]))

        self.filters = session(self.cut(ACOUSTICS,[FILTER_RE,FILTER_IM]))
        self.filter_head = session(self.cut([*ACOUSTICS,self.noise,FILTER_RE,FILTER_IM],["waveform"]))

    def stable_harmonics(self, ref, harmonic):
        acoustic = {k: ref[k] for k in ACOUSTICS}
        real, imag = self.filters.run(None, acoustic)
        def decode(re, im, excitation):
            feed = {**acoustic, self.noise: excitation, FILTER_RE: re, FILTER_IM: im}
            return self.filter_head.run(None, feed)[0][0]
        trial = stabilize_phase(real, imag, np.zeros_like(ref[self.noise]), decode)
        return match_bands(trial, harmonic)

    def utterance(self,text):
        phones = self.speech.phonemize(text)
        assert list(self.speech._chunks(text,VOICE))==[phones]
        return self.chunk(phones)

    def chunk(self,phones):
        phones = "".join(c for c in phones if c in self.speech.vocab)
        stock,d = self.speech._run(phones,1.,VOICE)
        feed = {"input_ids":np.array([[0,*[self.speech.vocab[c] for c in phones],0]],np.int64),
                "speed":np.ones(1,np.float32),"voice":np.array([0],np.int64)}
        ref = dict(zip(self.outputs,self.run.run(self.outputs,feed),strict=True))
        assert np.array_equal(d,ref[DURATION])
        signal = ref["waveform"][0]
        assert np.max(np.abs(stock-signal))<.001
        acoustic = {n:ref[n] for n in ACOUSTICS}
        h = self.head.run(None,{**acoustic,self.noise:np.zeros_like(ref[self.noise])})[0][0]
        raw = self.head.run(None,{**acoustic,self.noise:ref[self.noise]})[0][0]
        assert np.array_equal(raw,signal)
        return phones,stock,ref,h


def powers(x):
    return 10*np.log10(1e-16+np.mean(x.reshape(-1,HOP).astype(float)**2,axis=1))


def strongest_band(x,start,stop):
    signal=x[start:stop]
    z=np.abs(np.fft.rfft(signal*np.hanning(len(signal))))**2
    hz=np.fft.rfftfreq(len(signal),1/RATE)
    return 10*np.log10((1e-16+sum(z[(hz>=4000)&(hz<10000)]))/(1e-16+sum(z[(hz>=1000)&(hz<4000)])))


def analyze(phones,stock,ref,h,word):
    edges=2*np.r_[0,np.cumsum(ref[DURATION].astype(int))]
    first,last=word.start()+1,word.end()+1
    vowel=max(i for i in range(first,last) if phones[i-1] in VOWELS)
    start,stop=int(edges[first]),int(edges[last])
    next_word=WORD.search(phones,word.end())
    limit=int(edges[next_word.start()+1]) if next_word else len(stock)//HOP
    pitch=ref[ACOUSTICS[1]][0]
    noise=ref["waveform"][0]-h
    ph,pn=powers(h),powers(noise)
    # Alignment tokens can lag the acoustic onset. Take the last contiguous
    # harmonic-dominant run near the final vowel, stopping before a coda release.
    lo=max(0,start-6,int(edges[vowel])-14)
    hi=min(limit,int(edges[vowel+1])+1)
    f=np.arange(lo,hi); active=f[(pitch[f]>60)&(ph[f]>-52)&(ph[f]>pn[f]+3)]
    groups=[g for g in np.split(active,np.flatnonzero(np.diff(active)>1)+1) if g.size>=3]
    _,pauses=pause_ranges(stock)
    pause=next(((a,b) for a,b in pauses if b>=stop-4 and start<a<limit+1 and b-a>=6),None)
    result=dict(word_start_s=start/80,word_end_s=stop/80,pause_s=(pause[1]-pause[0])/80 if pause else 0)
    if not groups:
        return result
    group=groups[-1];end=int(group[-1]+1);begin=max(int(group[0]),end-6)
    win=slice(begin*HOP,end*HOP)
    result.update(voiced_start_s=begin/80,voiced_end_s=end/80,voiced_rms_dbfs=db(stock[win]),
                  vowel_noise_to_harmonic_db=db(noise[win])-db(h[win]))
    # Separate measurement in the release after the vowel, up to 100 ms,
    # including quiet signal if present. Never include the following word.
    end2=min(limit,stop,end+8)
    if end2>end:
        win=slice(end*HOP,end2*HOP)
        result.update(after_voice_end_s=end2/80,after_rms_dbfs=db(stock[win]),
                      after_noise_to_harmonic_db=db(noise[win])-db(h[win]))
    if vowel+1<last:
        # 25 ms at the strongest stochastic output following the vowel; exclude
        # the silent part of a word. Useful for fricatives, not an IPA alignment.
        ix=np.arange(end,min(stop,limit)-1)
        if ix.size:
            k=int(ix[np.argmax(np.maximum(pn[ix],pn[ix+1]))])
            win=slice(k*HOP,(k+2)*HOP)
            result.update(coda_probe_s=k/80,noise_burst_dbfs=db(noise[win]),
                          noise_high_to_mid_db=strongest_band(noise,win.start,win.stop))
    return result


def gather():
    with (HERE/"ending_ratings.csv").open() as f:
        rows=list(csv.DictReader(f))
    atlas,rate=sf.read(OUT,dtype="int16")
    assert rate==RATE
    trace=Trace()
    out=[]
    comparison=[]
    gap=np.zeros(round(.45*RATE),np.int16)
    for row in rows:
        phones,stock,ref,h=trace.utterance(row["sentence"])
        original=atlas[int(row["start_sample"]):int(row["end_sample"])]
        assert np.array_equal(np.floor(stock.astype(float)*32768).astype("int16"),original)
        w=list(WORD.finditer(phones))[-1]
        assert w.group()==row["model_phones"]
        metric = analyze(phones,stock,ref,h,w)
        if row["word"] in {"map", "club", "bag", "costs", "box"}:
            assert metric["pause_s"] >= .075
            start,end = [round(metric[k]*RATE) for k in ("voiced_start_s","voiced_end_s")]
            phase = ref[PHASE].ravel()
            stable = trace.stable_harmonics(ref,h)
            smooth = regularize_periods(stable,phase,ref[ACOUSTICS[1]][0],start,end)
            position = np.arange(len(stock))
            left = max(start-3*HOP,round(metric["word_start_s"]*RATE))
            mix = rise((position-left)/(1.5*HOP))*rise((end-position)/(1.5*HOP))
            new = stock.astype(float)+mix*(match_bands(smooth,h)-h)
            candidate = pcm(new)
            assert np.array_equal(candidate[end:],original[end:])
            assert np.array_equal(candidate[:left],original[:left])
            assert np.any(candidate[left:end]!=original[left:end])
            report = compare_voicing(stock,new,phase,start,end)
            metric.update(report)
            metric["pair_start_s"] = sum(len(part) for part in comparison)/RATE
            comparison.extend([original, gap, candidate, gap, gap])
        out.append(dict(source="atlas",id=row["number"],word=row["word"],label=row["rating"],
                        phones=w.group(),**metric))
    sf.write(OUT.with_name("remaining-vowels-five-pairs.wav"),np.concatenate(comparison),RATE,subtype="PCM_16")
    trace=Trace()
    text=json.loads((HERE/"input.json").read_text())["text"]
    phones,stock,ref,h=trace.utterance(text)
    previous,rate=sf.read(OUT.with_name("emma-lisa-paragraph-acoustic-pauses.wav"),dtype="int16")
    assert rate==RATE and len(previous)==len(stock)
    clean=np.floor(stock.astype(float)*32768).astype("int16")
    assert np.array_equal(clean[6*RATE:],previous[6*RATE:])
    targets={"bˈY":"boy","ˈæsk":"ask","nˈW":"now","ɡˌʊdbˈI":"goodbye"}
    found={}
    for w in WORD.finditer(phones):
        if w.group() in targets:
            name=targets[w.group()]
            metric=analyze(phones,stock,ref,h,w);found[name]=metric
            out.append(dict(source="paragraph",id="",word=name,label="отдельный контекст",phones=w.group(),**metric))
    assert set(found)==set(targets.values())
    dest=OUT.with_name("remaining-releases.csv")
    with dest.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in out for k in row)),lineterminator="\n")
        writer.writeheader();writer.writerows(out)
    return trace,stock,ref,h,previous,found


def pcm(signal):
    return np.clip(np.floor(signal.astype(float)*32768),-32768,32767).astype("int16")


def compare_voicing(stock, trial, phase, start, end):
    def measure(signal):
        return cycle_difference(spectral_band(signal,200,3000,100),phase,start,end)
    return dict(cycle_original_db=measure(stock),cycle_trial_db=measure(trial),
                voiced_level_change_db=db(trial[start:end])-db(stock[start:end]))


def goodbye_pitch_inputs(trace,stock,ref):
    pitch = ref[ACOUSTICS[1]][0]
    _, pauses = pause_ranges(stock)
    quiet = pauses[-1][0]
    frames = np.arange(pitch.size)
    anchor = int(np.flatnonzero((frames<quiet)&(pitch>=120))[-1])
    changed = (frames>=anchor)&(frames<quiet+3)
    contour = pitch[anchor]*np.exp2(-2*rise((frames-anchor)/(quiet-anchor))/12)
    restore = rise((frames-quiet)/3)
    new_pitch = pitch.copy()
    new_pitch[changed] = (contour*(1-restore)+pitch*restore)[changed]
    trunk = session(trace.cut([ASR,ACOUSTICS[1],N,STYLE],[ACOUSTICS[0]]))
    features, = trunk.run(None,{ASR:ref[ASR],ACOUSTICS[1]:new_pitch[None],N:ref[N],STYLE:ref[STYLE]})
    return quiet,anchor,{ACOUSTICS[0]:features,ACOUSTICS[1]:new_pitch[None]}


def render_paragraph(trace,stock,ref,harmonic,previous,found):
    result = previous.copy()
    original = pcm(stock)
    def replace(region, trial):
        assert np.array_equal(previous[region],original[region])
        result[region] = pcm(trial)[region]

    pitch = ref[ACOUSTICS[1]][0]
    phase = ref[PHASE].ravel()
    noise = ref["waveform"][0]-harmonic
    stable = trace.stable_harmonics(ref,harmonic)
    for word in ("boy","now"):
        metric = found[word]
        assert metric["pause_s"] >= .075
        a,b = [round(metric[k]*RATE) for k in ("voiced_start_s","voiced_end_s")]
        delta = NameSpeech._release_delta(stable,harmonic,noise,phase,pitch,a,b,b+6*HOP)
        trial = stock.astype(float)+delta
        replace(delta!=0,trial)
        print(word, compare_voicing(stock,trial,phase,a,b))

    # Specific to the final diphthong in this take. Retain the stochastic
    # excitation, extend voicing until the quiet gap, then re-run the decoder.
    quiet, anchor, feed = goodbye_pitch_inputs(trace,stock,ref)
    def synth(excitation):
        return trace.head.run(None,{**feed,trace.noise:excitation})[0][0]
    assert found["goodbye"]["word_start_s"] < anchor*HOP/RATE < quiet*HOP/RATE
    new_h = synth(np.zeros_like(ref[trace.noise]))
    wave = synth(ref[trace.noise])
    t = np.arange(len(stock))/RATE
    mix = rise((t-anchor*HOP/RATE+.025)/.025)*rise((quiet*HOP/RATE+.075-t)/.05)
    kernel = np.hanning(1201)
    kernel /= kernel.sum()
    def envelope(signal):
        return np.convolve(signal.astype(float)**2,kernel,"same")
    gain = np.sqrt((envelope(stock)+1e-12)/(envelope(wave)+1e-12)).clip(.25,4)
    trial = stock.astype(float)+mix*(gain*wave-stock)
    replace(mix>0,trial)
    loss = anchor + np.flatnonzero(pitch[anchor:quiet]<=10)[0]
    tail = slice(loss*HOP,quiet*HOP)
    print("goodbye",loss*HOP/RATE,quiet*HOP/RATE,db(noise[tail])-db(harmonic[tail]),
          db((gain*(wave-new_h))[tail])-db((gain*new_h)[tail]),db(stock[tail]),db(trial[tail]))
    assert np.array_equal(result[:8*RATE],previous[:8*RATE])
    assert np.array_equal(result[9*RATE:10*RATE],previous[9*RATE:10*RATE])
    sf.write(OUT.with_name("paragraph-boy-now-goodbye.wav"),result,RATE,subtype="PCM_16")


if __name__ == "__main__":
    render_paragraph(*gather())
