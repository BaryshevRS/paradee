"""Resynthesize the final /aɪ/ of the current paragraph with the falling reference's acoustics."""
import json

import numpy as np
import soundfile as sf

from ending_atlas import HERE, OUT
from labeled_releases import RATE, db, rise
from pause_branches import MODEL_DIR
from remaining_releases import Trace, goodbye_pitch_inputs, pcm
from render import ACOUSTICS, HOP, prepare, prosody_graph
from repeat_goodbye import FALLING, FALLING_HASH, read_reference


def spectral_distance(signal, reference, centers, source_centers):
    # Compare spectral shapes, removing overall gain per window.
    bands = np.geomspace(350,4000,13)
    window = np.hanning(960)
    freq = np.fft.rfftfreq(len(window),1/RATE)
    def spectrum(wave,seconds):
        i = round(seconds*RATE)-len(window)//2
        power = np.abs(np.fft.rfft(wave[i:i+len(window)]*window))**2
        log_power = np.array([10*np.log10(1e-12+power[(freq>=a)&(freq<b)].sum())
                              for a,b in zip(bands[:-1],bands[1:])])
        return log_power-log_power.mean()
    errors = [np.mean((spectrum(signal,t)-spectrum(reference,s))**2)
              for t,s in zip(centers,source_centers,strict=True)]
    return np.sqrt(np.mean(errors))


def main():
    before, rate = sf.read(OUT.with_name("paragraph-goodbye-open-vowel.wav"),dtype="int16")
    assert rate==RATE
    old = before.astype(float)/32768
    falling = read_reference(FALLING,FALLING_HASH).astype(float)/32768
    inputs = json.loads((HERE/"input.json").read_text())
    vocab = json.loads((MODEL_DIR/"config.json").read_text())["vocab"]
    model = prosody_graph(MODEL_DIR/"paradee_int8.onnx",vocab)
    _, reference, _ = prepare(model,inputs,vocab)
    trace = Trace()
    _,stock,ref,_ = trace.utterance(inputs["text"])
    _,_,base = goodbye_pitch_inputs(trace,stock,ref)
    # Align the vowel after /b/ by its acoustic onset in the two recordings.
    offset_frames = 6
    frame = np.arange(base[ACOUSTICS[1]].shape[-1])
    seconds = frame*HOP/RATE
    source = frame-offset_frames
    assert np.all(source[seconds>=15.17]>=0)
    src = source.clip(0,reference[ACOUSTICS[1]].shape[-1]-1)
    amount = rise((seconds-15.17)/.025)*rise((15.45-seconds)/.05)
    feeds = {trace.noise:ref[trace.noise]}
    for key in ACOUSTICS:
        donor = np.take(reference[key],src,axis=-1)
        if key==ACOUSTICS[1]:
            progress = np.clip((src*HOP/RATE-15.15)/.225,0,1)
            donor *= np.exp2(-1.5*(1-np.cos(np.pi*progress))/12).astype(np.float32)
        feeds[key] = (base[key]+amount*(donor-base[key])).astype(np.float32)
    trial = trace.head.run(None,feeds)[0][0]
    t = np.arange(len(old))/RATE
    mix = rise((t-15.188)/.014)*rise((15.45-t)/.034)
    # Preserve the measured level of the vowel as a whole; retain the decoder's
    # own level changes within the vowel, including its movement toward /ɪ/.
    core = (t>=15.204)&(t<15.410)
    gain = 10**((db(old[core])-db(trial[core]))/20)
    result = before.copy()
    active = mix>0
    result[active] = pcm(old+mix*(gain*trial-old))[active]
    target = result.astype(float)/32768
    centers = np.arange(15.215,15.37,.010)
    compare = lambda signal: spectral_distance(signal,falling,centers,centers-offset_frames*HOP/RATE)
    print("RMS level change",db(target[core])-db(old[core]),"spectral distance to falling",compare(old),compare(target))
    assert abs(db(target[core])-db(old[core]))<.1
    assert compare(target)<compare(old)
    assert np.any(result[core]!=before[core])
    dest = OUT.with_name("paragraph-goodbye-context-vowel.wav")
    sf.write(dest,result,RATE,subtype="PCM_16")
    saved, rate = sf.read(dest,dtype="int16")
    assert rate==RATE and np.array_equal(saved,result) and np.array_equal(saved[~active],before[~active])
    # Start on the quiet gap preceding the last spoken clause in the full take.
    clause = slice(round(13.20*RATE),None)
    gap = np.zeros(round(.35*RATE),np.int16)
    pair = np.concatenate((before[clause],gap,saved[clause]))
    comparison = dest.with_name("goodbye-context-vowel-comparison.wav")
    sf.write(comparison,pair,RATE,subtype="PCM_16")
    saved_pair, rate = sf.read(comparison,dtype="int16")
    assert rate==RATE and np.array_equal(saved_pair,pair)



if __name__=="__main__":
    main()
