"""One controlled change to the open part of /aɪ/ in the saved continuous paragraph."""
import json

import numpy as np
import soundfile as sf

from ending_atlas import HERE, OUT
from harmonic_sidebands import PHASE
from labeled_releases import RATE, db, rise
from name_releases import match_bands, spectral_band
from name_speech import regularize_periods
from remaining_releases import Trace, goodbye_pitch_inputs, pcm
from render import ACOUSTICS, HOP, session


def corrected_voice(trace, ref, harmonic, phase, pitch, start, end):
    stable = trace.stable_harmonics(ref,harmonic)
    aligned = regularize_periods(stable,phase,pitch,start,end)
    return match_bands(aligned,harmonic)-harmonic


def cycle_correlation(x, centers, pitch):
    # Align neighboring periods using only a small search around the predicted
    # period. Analyze full voice in a band containing the first two formants.
    wave = spectral_band(x,300,3000,100)
    scores = []
    for center in centers:
        hz = np.interp(center/HOP,np.arange(len(pitch)),pitch)
        period = RATE/hz
        current = wave[center-240:center+240]
        def correlation(lag):
            prev = wave[center-240-lag:center+240-lag]
            return np.dot(current,prev)/(np.linalg.norm(current)*np.linalg.norm(prev))
        scores.append(max(correlation(lag) for lag in range(round(.9*period),round(1.1*period)+1)))
    return np.median(scores)


def main():
    before, rate = sf.read(OUT.with_name("paragraph-boy-now-goodbye.wav"),dtype="int16")
    assert rate == RATE
    trace = Trace()
    _, stock, ref, h = trace.utterance(json.loads((HERE/"input.json").read_text())["text"])
    pitch = ref[ACOUSTICS[1]][0]
    quiet,anchor,acoustic = goodbye_pitch_inputs(trace,stock,ref)
    extended = acoustic[ACOUSTICS[1]][0]
    feed = {**acoustic,trace.noise:ref[trace.noise]}
    render = session(trace.cut(list(feed),["waveform",PHASE]))
    wave, phase = render.run(None,feed)
    voiced = trace.head.run(None,{**feed,trace.noise:np.zeros_like(ref[trace.noise])})[0][0]
    kernel = np.hanning(1201)
    kernel /= kernel.sum()
    def power(x):
        return np.convolve(x.astype(float)**2,kernel,"same")
    gain = np.sqrt((power(stock)+1e-12)/(power(wave[0])+1e-12)).clip(.25,4)
    t = np.arange(len(stock))/RATE
    old_mix = rise((t-anchor*HOP/RATE+.025)/.025)*rise((quiet*HOP/RATE+.075-t)/.05)
    base = stock.astype(float)+old_mix*(gain*wave[0]-stock)
    # This window was chosen from the burst, rising vowel energy and formant
    # movement in THIS take. Interior of the vowel only; preserve its offglide.
    start,end = (round(s*RATE) for s in (15.203,15.332))
    sl = slice(start,end)
    assert np.array_equal(pcm(base)[sl],before[sl])
    delta1 = corrected_voice(trace,ref,h,ref[PHASE].ravel(),pitch,start,end)
    delta2 = corrected_voice(trace,feed,voiced,phase.ravel(),extended,start,end)
    correction = (1-old_mix)*delta1+old_mix*gain*delta2
    new_voice = base+correction
    # Match the local level including the residual noise of this same take.
    level = np.sqrt((power(base)+1e-12)/(power(new_voice)+1e-12)).clip(.5,2)
    mix = rise((t-start/RATE)/.012)*rise((end/RATE-t)/.018)
    adjusted = base+mix*(level*new_voice-base)
    result = before.copy()
    result[sl] = pcm(adjusted)[sl]
    assert np.array_equal(result[:start],before[:start]) and np.array_equal(result[end:],before[end:])
    assert np.any(result[sl]!=before[sl])
    centers = np.arange(start+420,end-420,120)
    scores = [cycle_correlation(x.astype(float)/32768,centers,extended) for x in (before,result)]
    delta_rms = db(result[sl].astype(float))-db(before[sl].astype(float))
    print("sample interval",start,end,"median cycle correlation",*scores,"RMS change dB",delta_rms)
    assert scores[1]>scores[0] and abs(delta_rms)<1
    dest = OUT.with_name("paragraph-goodbye-open-vowel.wav")
    sf.write(dest,result,RATE,subtype="PCM_16")
    verify, rate = sf.read(dest,dtype="int16")
    assert rate==RATE and np.array_equal(result,verify)


if __name__ == "__main__":
    main()
