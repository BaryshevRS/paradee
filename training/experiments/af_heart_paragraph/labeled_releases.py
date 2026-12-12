"""Measure the labeled Paradee 1.3 releases and render three paired harmonic-branch interventions."""
import csv
from pathlib import Path
import re
import tomllib

import numpy as np
import onnx
from onnx import shape_inference, utils
import onnxruntime as ort
import soundfile as sf

from audition import Renderer, sweep
from ending_atlas import HERE, OUT, TRAINING, VOICE
from harmonic_sidebands import FILTER_IM, FILTER_RE, PHASE
from paradee import Paradee
from pause_branches import BURST, MODEL_DIR
from render import ACOUSTICS, DURATION, HOP, SAMPLE_RATE, session

RATE = SAMPLE_RATE
BASE = OUT.parent
WORDS = ("chat", "hat", "wet")
PREFERRED = {32, 33, 43, 44, 45, 46, 47, 48}


def db(x):
    return 10 * np.log10(max(1e-16, np.mean(np.square(x, dtype=np.float64))))


def tail_window(y, pitch, first, last):
    frames = np.arange(len(pitch))
    rms = 10 * np.log10(1e-16 + np.mean(y.reshape(-1, HOP).astype(float) ** 2, axis=1))
    use = np.flatnonzero((frames >= max(0, first - 6)) & (frames < last) & (pitch > 60) & (rms > -52))
    runs = [r for r in np.split(use, np.flatnonzero(np.diff(use) > 1) + 1) if r.size >= 3]
    if not runs:
        raise ValueError("No measurable voiced run in target")
    run = runs[-1]
    end = int(run[-1] + 1) * HOP
    return max(int(run[0]) * HOP, end - 6 * HOP), end


def rise(value):
    return .5 - .5 * np.cos(np.pi * np.clip(value, 0, 1))


def vowel_band(signal):
    hz = np.fft.rfftfreq(len(signal), 1 / RATE)
    mask = rise((hz - 650) / 250) * rise((1800 - hz) / 400)
    return np.fft.irfft(np.fft.rfft(signal) * mask, n=len(signal))


def compare_cycles(harmonic, pitch, phase, start, end):
    center = (start + end) // 2
    voiced = np.repeat(pitch > 30, HOP)
    left = np.flatnonzero(~voiced[:center])
    right = np.flatnonzero(~voiced[center:])
    t = np.arange(int(left[-1] + 1) if left.size else 0,
                  int(center + right[0]) if right.size else len(harmonic))
    cycles = np.unwrap(phase[t].astype(float) * 2 * np.pi) / (2 * np.pi)
    if np.min(np.diff(cycles)) < -1e-4 or cycles[-1] - cycles[0] < 8:
        raise ValueError("Insufficient monotonically increasing phase")
    use = (t >= start) & (t < end) & (cycles >= cycles[0]+2) & (cycles <= cycles[-1]-2)
    if use.sum() < HOP:
        raise ValueError("Too few voiced samples in cycle comparison")
    raw = vowel_band(harmonic)
    def shifted(offset):
        return np.interp(cycles + offset, cycles, raw[t])
    # Five corresponding positions from neighboring glottal cycles, symmetric in phase.
    smooth = (shifted(-2) + 4*shifted(-1) + 6*raw[t] + 4*shifted(1) + shifted(2)) / 16
    kernel = np.hanning(601)
    kernel /= kernel.sum()
    def energy(x):
        return np.convolve(x*x, kernel, "same")
    scale = np.sqrt((energy(raw[t]) + 1e-12) / (energy(smooth) + 1e-12)).clip(.25, 4)
    weight = rise((t - start + 900) / 480) * rise((end + 150 - t) / 300)
    weight *= rise(cycles - cycles[0] - 1) * rise(cycles[-1] - cycles - 1)
    delta = np.zeros_like(harmonic, dtype=float)
    delta[t] = weight * (scale * smooth - raw[t])

    def residual(band_signal, reference):
        track = band_signal[t]
        prev = np.interp(cycles - 1, cycles, track)
        # Half mean-square of consecutive-cycle differences relative to harmonic power.
        return db((track-prev)[use]) - 10*np.log10(2) - db(reference[t[use]])

    return delta, residual(raw, harmonic), residual(vowel_band(harmonic + delta), harmonic), residual(raw, raw)


def summary(y, harmonic, start, end):
    win = slice(start, end)
    return dict(begin_s=start/RATE, end_s=end/RATE, noise_to_harmonic_db=db((y-harmonic)[win])-db(harmonic[win]))


def native(ratings, data):
    path = MODEL_DIR / "paradee_int8.onnx"
    model = shape_inference.infer_shapes(onnx.load(path))
    noise = next(n.output[0] for n in model.graph.node if n.op_type == "RandomNormalLike")
    taps = ["waveform", DURATION, *ACOUSTICS, noise, BURST, PHASE]
    info = {v.name:v for v in model.graph.value_info}
    outputs = {v.name for v in model.graph.output}
    model.graph.output.extend(info[n] for n in taps if n not in outputs)
    ort.set_seed(42)
    speech = Paradee(version="1.3", smooth_releases=False,
                     model_path=str(path), config_path=str(MODEL_DIR/"config.json"))
    ort.set_seed(42)
    trace = session(model)
    head = session(utils.Extractor(model).extract_model([*ACOUSTICS, noise], ["waveform"]))
    cut = utils.Extractor(model).extract_model
    filters = session(cut(ACOUSTICS,[FILTER_RE,FILTER_IM]))
    with_filter = session(cut([*ACOUSTICS,noise,FILTER_RE,FILTER_IM],["waveform"]))
    measures, pairs = [], {}
    max_error = 0
    for row in ratings:
        phones = speech.phonemize(row["sentence"])
        stock, durations = speech._run(phones, 1., VOICE)
        pcm = data[int(row["start_sample"]):int(row["end_sample"])]
        assert np.array_equal(np.floor(stock.astype(float)*32768).astype("int16"), pcm)
        feed = {"input_ids":np.array([[0, *[speech.vocab[c] for c in phones], 0]], np.int64),
                "voice":np.array([0], np.int64), "speed":np.ones(1,np.float32)}
        ref = dict(zip(taps, trace.run(taps, feed), strict=True))
        y = ref["waveform"][0]
        error = int(np.max(abs(np.floor(y.astype(float)*32768).astype(int)-pcm)))
        max_error = max(error, max_error)
        assert error <= 40 and np.array_equal(durations, ref[DURATION])
        if row["coda"] != "t":
            continue
        acoustic = {k:ref[k] for k in ACOUSTICS}
        replay, = head.run(None, {**acoustic, noise:ref[noise]})
        assert np.array_equal(replay[0], y)
        h = head.run(None, {**acoustic, noise:np.zeros_like(ref[noise])})[0][0]
        word = row["model_phones"]
        off = phones.rindex(word)+1
        bounds = np.r_[0, np.cumsum(durations)] * 2
        pitch = ref[ACOUSTICS[1]][0]
        start,end = tail_window(y,pitch,bounds[off],bounds[off+len(word)])
        phase = ref[PHASE].ravel()
        delta,before,after,within = compare_cycles(h,pitch,phase,start,end)
        real,imag = filters.run(None,acoustic)
        filt = real + 1j*imag
        magnitude = np.abs(filt)
        angle = filt / np.maximum(magnitude,1e-12)
        mid = round((start+end)/HOP)
        def filtered(coef):
            signal, = with_filter.run(None, {**acoustic,noise:np.zeros_like(ref[noise]),
                                               FILTER_RE:coef.real.copy(), FILTER_IM:coef.imag.copy()})
            return signal[0]
        assert np.max(np.abs(filtered(filt)-h))<1e-5
        fixed_phase = filtered(magnitude * angle[...,mid:mid+1])
        fixed_magnitude = filtered(magnitude[...,mid:mid+1] * angle)
        phase_metric = compare_cycles(fixed_phase,pitch,phase,start,end)[3]
        magnitude_metric = compare_cycles(fixed_magnitude,pitch,phase,start,end)[3]
        record = dict(dataset="atlas",id=row["number"],word=row["word"],rating=row["rating"],
                      **summary(y,h,start,end),cycle_db=before,within_band_db=within,
                      fixed_phase_within_db=phase_metric,fixed_magnitude_within_db=magnitude_metric)
        if row["word"] in WORDS:
            updated = np.floor((stock.astype(float) + delta)*32768)
            assert np.max(abs(updated)) < 32767
            updated = updated.astype("int16")
            changed = np.flatnonzero(updated!=pcm)
            # Locate the actual /t/ release in the independent short-noise branch.
            power = np.mean(ref[BURST].reshape(-1,150)**2,axis=1)
            candidates = np.arange(end//150+2,min(len(power),int(bounds[off+len(word)]*2)+1))
            release = int(candidates[np.argmax(power[candidates])])*150
            assert changed[-1]<release and np.array_equal(updated[release:],pcm[release:])
            win = slice(start,end)
            rms_change = db(updated[win]) - db(pcm[win])
            assert abs(rms_change)<.2 and after < before-4
            record.update(candidate_cycle_db=after,rms_change_db=rms_change,
                          first_changed_s=changed[0]/RATE,last_changed_s=changed[-1]/RATE,burst_s=release/RATE)
            pairs[row["word"]] = (pcm,updated)
        measures.append(record)
    print(f"Native atlas replay exact for all {len(ratings)}; trace max PCM error {max_error}")
    return measures,pairs


class BranchProbe:
    def __init__(self,renderer):
        self.head,self.noise = renderer.synth,renderer.noise
        self.oscillator = session(utils.Extractor(renderer.native).extract_model(ACOUSTICS,[PHASE]))

    def run(self,outputs,feed):
        waveform, = self.head.run(outputs,feed)
        self.harmonic = self.head.run(outputs,{**feed,self.noise:np.zeros_like(feed[self.noise])})[0][0]
        self.pitch = feed[ACOUSTICS[1]][0]
        self.phase = self.oscillator.run(None,{k:feed[k] for k in ACOUSTICS})[0].ravel()
        return [waveform]


def app_grid():
    cfg = tomllib.loads((HERE/"app-50.toml").read_text())
    path = BASE / Path(cfg["album"]["output"]).name
    pcm,rate = sf.read(path,dtype="int16")
    assert rate==RATE
    rows = re.findall(r'<tr id="take-(\d+)" data-start="(\d+)" data-end="(\d+)"',path.with_suffix(".html").read_text())
    r = Renderer(cfg)
    probe = BranchProbe(r)
    r.synth = probe
    results = []
    for (number,lo,hi),c in zip(rows,sweep(cfg)[1],strict=True):
        y,_ = r.render(c)
        assert np.array_equal(np.floor(y*32768).astype("int16"), pcm[int(lo):int(hi)])
        _,bounds,_ = r.features(c.voice,c.speed,c.pronunciation,c.duration_scale,c.token_durations_ms)
        start,end = tail_window(y,probe.pitch,*[round(b*RATE/HOP) for b in bounds])
        _,residual,_,_ = compare_cycles(probe.harmonic,probe.pitch,probe.phase,start,end)
        rating = "отмечен" if int(number) in PREFERRED else "отклонён" if int(number) in (49,50) else ""
        results.append(dict(dataset="app-grid",id=number,word="app",rating=rating,
                            **summary(y,probe.harmonic,start,end),cycle_db=residual))
    return results


def main():
    with (HERE/"ending_ratings.csv").open() as f:
        ratings=list(csv.DictReader(f))
    pcm,rate=sf.read(OUT,dtype="int16")
    assert rate==RATE
    measures,pairs=native(ratings,pcm)
    measures.extend(app_grid())
    fields=list(dict.fromkeys(k for row in measures for k in row))
    with (BASE/"labeled-releases.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        writer.writeheader(); writer.writerows(measures)
    pieces=[]
    for word in WORDS:
        for i,signal in enumerate(pairs[word]):
            if pieces: pieces.append(np.zeros(round(.6*RATE),"int16"))
            print(word,("original","candidate")[i],round(sum(map(len,pieces))/RATE,3))
            pieces.append(signal)
    audio=np.concatenate(pieces)
    path=BASE/"chat-hat-wet-harmonics-ab.wav"
    sf.write(path,audio,RATE,subtype="PCM_16")
    saved,rate=sf.read(path,dtype="int16")
    assert rate==RATE and np.array_equal(saved,audio)


if __name__=="__main__":
    main()
