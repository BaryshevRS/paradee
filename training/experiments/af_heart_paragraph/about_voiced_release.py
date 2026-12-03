"""Revoice the /aʊ/ through the final pitch collapse in the rated wet/chat/about take."""
import numpy as np
import soundfile as sf

from rated_pause_sentence import TEXT
from remaining_releases import Trace, pcm
from ending_atlas import OUT, VOICE
from contextual_endings import WORD
from render import ACOUSTICS, DURATION, HOP, SAMPLE_RATE, input_feed, predictor, prosody_graph
from pause_branches import MODEL_DIR
from labeled_releases import db,rise


def main():
    rate = SAMPLE_RATE
    trace = Trace()
    phones,stock,ref,_ = trace.utterance(TEXT)
    pair,sr = sf.read(OUT.with_name("rated-pauses-wet-chat-about-ab.wav"),dtype="int16")
    assert sr==rate and len(pair)==2*len(stock)+round(.6*rate)
    assert np.array_equal(pair[:len(stock)],pcm(stock))
    before = pair[-len(stock):]
    word = list(WORD.finditer(phones))[-1]
    assert word.group()=="əbˈWt"
    # The previously edited vowel hands back to native audio at 4.650.
    # After the voiced rebound, there is a closure and then the /t/ release.
    left,right = 4.6125,4.708
    burst = round(4.7375*rate)
    t = np.arange(len(stock))/rate
    f = np.arange(ref[ACOUSTICS[1]].size)*HOP/rate
    target = (t>=left)&(t<right)
    assert np.array_equal(before[round(4.65*rate):],pcm(stock)[round(4.65*rate):])
    ids = np.arange(word.end()+1,dtype=np.int64)
    native = ref[DURATION][ids].astype(np.float32)
    front = predictor(prosody_graph(MODEL_DIR/"paradee_int8.onnx",trace.speech.vocab))
    donor_text = phones[:word.end()]+" "+trace.speech.phonemize("again.",voice=VOICE)
    x,p,d = front.run(None,{**input_feed(donor_text,trace.speech.vocab,False),"indices":ids,"frames":native})
    assert np.array_equal(d[ids],native)
    # Use the features of the positively rated "again" recipe and continue the
    # last voiced pitch into the diphthong's release, ending in the /t/ closure.
    amount = rise((f-left)/.018)*rise((right-f)/.018)
    anchor = ref[ACOUSTICS[1]][0,round(left*rate/HOP)]
    contour = anchor*np.exp2(-2*rise((f-left)/(right-left))/12)
    feed = {trace.noise:ref[trace.noise]}
    for key,donor in zip(ACOUSTICS,(x[..., :len(f)],contour[None]),strict=True):
        feed[key]=(ref[key]+amount*(donor-ref[key])).astype(np.float32)
    raw = trace.head.run(None,feed)[0][0]
    old = before.astype(float)/32768
    core = (t>=4.625)&(t<4.6875)
    scale = 10**((db(old[core])-db(raw[core]))/20)
    mix = rise((t-left)/.018)*rise((right-t)/.018)
    result = before.copy()
    result[target] = pcm(old+mix*(scale*raw-old))[target]
    # Check vowel level on the actual exported mix (including transitions).
    change = db(result[core].astype(float))-db(before[core].astype(float))
    assert abs(change)<1 and np.array_equal(result[burst:],before[burst:])
    assert np.array_equal(result[~target],before[~target])
    k=round(4.6625*rate/HOP)
    print("pitch at rebound",ref[ACOUSTICS[1]][0,k],feed[ACOUSTICS[1]][0,k],"level change",change)
    path=OUT.with_name("wet-chat-about-voiced-release-ab.wav")
    data=np.concatenate([before,np.zeros(round(.6*rate),np.int16),result])
    sf.write(path,data,rate,subtype="PCM_16")
    saved,sr=sf.read(path,dtype="int16")
    assert sr==rate and np.array_equal(saved,data)


if __name__=="__main__":
    main()
