"""Isolate periodic and stochastic components of the final schwa in the two rated names."""
import csv
import json

import numpy as np
import onnx
from onnx import shape_inference, utils
import onnxruntime as ort
import soundfile as sf

from ending_atlas import HERE, OUT, VOICE
from harmonic_sidebands import PHASE, FILTER_IM, FILTER_RE
from labeled_releases import RATE, db, rise, tail_window
from paradee import Paradee
from pause_branches import MODEL_DIR
from render import ACOUSTICS, DURATION, HOP, session


def spectral_band(wave, lo, hi, transition):
    hz = np.fft.rfftfreq(len(wave), 1/RATE)
    weight = rise((hz-lo+transition)/transition) * rise((hi+transition-hz)/transition)
    return np.fft.irfft(np.fft.rfft(wave)*weight, n=len(wave))


def cycle_difference(wave, phase, start, end):
    # Compare corresponding samples exactly one oscillator cycle apart.
    pos = np.arange(start-400, end)
    cycles = np.unwrap(phase[pos].astype(float)*2*np.pi)/(2*np.pi)
    assert np.min(np.diff(cycles)) > 0 and cycles[start-pos[0]]-cycles[0] > 1
    region = pos >= start
    last = np.interp(cycles[region]-1, cycles, wave[pos])
    return db(wave[pos[region]]-last)-db(wave[pos[region]])-10*np.log10(2)


def match_bands(trial, reference):
    # Match the vowel envelope separately in complementary bands, so smoothing
    # a phase discontinuity does not simply make the original formants quieter.
    hz = np.fft.rfftfreq(len(trial),1/RATE)
    src, dst = np.fft.rfft(trial), np.fft.rfft(reference)
    previous = np.ones_like(hz)
    kernel = np.hanning(721)
    kernel /= kernel.sum()
    result = np.zeros(len(trial))
    for edge in (300,700,1400,2700,5000,None):
        high = rise((hz-edge*.83)/(edge*.34)) if edge else np.zeros_like(hz)
        weight = previous-high
        previous = high
        old = np.fft.irfft(dst*weight,n=len(trial))
        new = np.fft.irfft(src*weight,n=len(trial))
        power = lambda y: np.convolve(y*y,kernel,"same")
        scale = np.sqrt((power(old)+1e-14)/(power(new)+1e-14)).clip(.125,8)
        result += new*scale
    return result


def stabilize_phase(real, imag, zero, decode):
    # Keep the magnitude of the learned filter. For even frames interpolate
    # the phase between the two adjacent odd frames on the unit circle.
    response = real+1j*imag
    magnitude = np.abs(response)
    unit = response/np.maximum(1e-14,magnitude)
    even = np.arange(2,unit.shape[-1]-1,2)
    neighbors = unit[...,even-1]+unit[...,even+1]
    unit[...,even] = neighbors/np.maximum(1e-12,np.abs(neighbors))
    corrected = magnitude*unit
    return decode(corrected.real.copy(),corrected.imag.copy(),zero).astype(float)


def main():
    with (HERE/"ending_ratings.csv").open() as f:
        rows = list(csv.DictReader(f))
    path = MODEL_DIR/"paradee_int8.onnx"
    model = shape_inference.infer_shapes(onnx.load(path))
    noise_id = next(n.output[0] for n in model.graph.node if n.op_type=="RandomNormalLike")
    taps = ["waveform",DURATION,*ACOUSTICS,PHASE,noise_id]
    info = {v.name:v for v in model.graph.value_info}
    original_outputs = {v.name for v in model.graph.output}
    model.graph.output.extend(info[n] for n in taps if n not in original_outputs)
    ort.set_seed(42)
    speech = Paradee(version="1.3", smooth_releases=False,
                     model_path=str(path),config_path=str(MODEL_DIR/"config.json"))
    ort.set_seed(42)
    trace = session(model)
    cut = utils.Extractor(model).extract_model
    filters = session(cut(ACOUSTICS,[FILTER_RE,FILTER_IM]))
    head = session(cut([*ACOUSTICS,noise_id,FILTER_RE,FILTER_IM],["waveform"]))
    original,rate = sf.read(OUT,dtype="int16")
    assert rate==RATE
    report,records = {},[]
    gap = np.zeros(round(.60*RATE),np.int16)
    position = 0
    for row in rows:
        # Advance the stock noise generator in exactly the order used in the rated WAV.
        phones = speech.phonemize(row["sentence"])
        stock,durations = speech._run(phones,1.,VOICE)
        feed = {"input_ids":np.array([[0,*[speech.vocab[c] for c in phones],0]],np.int64),
                "speed":np.ones(1,np.float32),"voice":np.array([0],np.int64)}
        ref = dict(zip(taps,trace.run(taps,feed),strict=True))
        word = row["word"]
        if word not in ("Emma","Lisa"):
            continue
        pcm = original[int(row["start_sample"]):int(row["end_sample"])]
        assert row["model_phones"].endswith("ə") and np.array_equal(np.floor(stock.astype(float)*32768).astype("int16"),pcm)
        assert np.array_equal(durations,ref[DURATION])
        signal = ref["waveform"][0]
        trace_error = int(np.max(abs(np.floor(signal.astype(float)*32768).astype(int)-pcm)))
        assert trace_error<=10
        acoustic = {n:ref[n] for n in ACOUSTICS}
        real,imag = filters.run(None,acoustic)
        def decode(re,im,exc):
            return head.run(None,{**acoustic,noise_id:exc,FILTER_RE:re,FILTER_IM:im})[0][0]
        excitation = ref[noise_id]
        zero = np.zeros_like(excitation)
        assert np.allclose(decode(real,imag,excitation),signal,atol=2e-6,rtol=0)
        harmonic = decode(real,imag,zero)
        noise = signal-harmonic
        index = phones.rindex(row["model_phones"])+1
        bounds = 2*np.r_[0,np.cumsum(durations)]
        start,end = tail_window(signal,ref[ACOUSTICS[1]][0],bounds[index],bounds[index+len(row["model_phones"])])
        win = slice(start,end)
        samples = np.arange(signal.size)
        mask = rise((samples-start+6*HOP)/(1.5*HOP))*rise((end+6*HOP-samples)/(2*HOP))

        stable = stabilize_phase(real,imag,zero,decode)
        phase_delta = mask*(match_bands(stable,harmonic)-harmonic)
        noise_delta = mask*(10**(-12/20)-1)*spectral_band(noise,1400,2400,300)

        phase = ref[PHASE].ravel()
        residual = lambda x: cycle_difference(spectral_band(x,200,3000,100),phase,start,end)
        ratio = lambda n: db(spectral_band(n,1400,2400,300)[win])-db(spectral_band(harmonic,1400,2400,300)[win])
        entry = dict(phones=row["model_phones"],window_s=[start/RATE,end/RATE],trace_max_pcm_error=trace_error,
                     harmonic_dbfs=db(harmonic[win]),noise_dbfs=db(noise[win]),
                     next_75ms_dbfs=db(signal[end:end+6*HOP]),
                     cycle_difference_db=[residual(harmonic),residual(harmonic+phase_delta)],
                     noise_to_voice_band_db=[ratio(noise),ratio(noise+noise_delta)],takes={})
        for label,delta in (("original",np.zeros_like(phase_delta)),("phase",phase_delta),("noise",noise_delta)):
            values = np.floor((stock.astype(float)+delta)*32768)
            assert np.max(abs(values)) < 32767
            out = values.astype(np.int16)
            assert np.array_equal(out[mask==0],pcm[mask==0])
            change = db(out[win])-db(pcm[win])
            assert abs(change)<.35
            if records:
                records.append(gap)
                position += len(gap)
            entry["takes"][label] = dict(album_s=position/RATE,level_change_db=change)
            records.append(out)
            position += out.size
        assert np.diff(entry["cycle_difference_db"])[0] < -6 and np.diff(entry["noise_to_voice_band_db"])[0] < -10
        report[word] = entry
        if len(report)==2:
            break
    assert list(report)==["Emma","Lisa"]
    album = np.concatenate(records)
    out_path = OUT.with_name("emma-lisa-final-schwa.wav")
    sf.write(out_path,album,RATE,subtype="PCM_16")
    verify,rate = sf.read(out_path,dtype="int16")
    assert rate==RATE and np.array_equal(verify,album)
    out_path.with_suffix(".json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(report,ensure_ascii=False))
    print("seconds",len(verify)/RATE)


if __name__=="__main__":
    main()
