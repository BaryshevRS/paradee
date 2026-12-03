"""Listen to a continuous sentence with variant 2 at every measured speech pause."""
import csv
from itertools import islice

import numpy as np
import soundfile as sf

from marked_audition import HERE, OUT, HOP, RATE, WORD, Trace, analyze, pcm, repairs
from contextual_endings import pause_ranges
from pause_branches import MODEL_DIR
from render import DURATION, predictor, prosody_graph

TEXT = "The map was wet, so I opened the chat, and Emma told me what the trip was all about."


def main():
    with (HERE/"ending_ratings.csv").open() as f:
        words = {r["model_phones"]:r for r in csv.DictReader(f)}
    with (HERE/"marked_endings_ratings.csv").open() as f:
        winners = {r["word"] for r in csv.DictReader(f) if r["variant"]=="2" and r["rating"]=="помогло"}
    trace = Trace()
    front = predictor(prosody_graph(MODEL_DIR/"paradee_int8.onnx",trace.speech.vocab))
    phones,stock,ref,h = trace.utterance(TEXT)
    bounds = 2*np.r_[0,np.cumsum(ref[DURATION])]
    original = pcm(stock)
    result = original.copy()
    checked = []
    for a,b in pause_ranges(stock)[1]:
        if a==0 or b-a<6:
            continue
        word = min(WORD.finditer(phones),key=lambda w:abs(bounds[w.end()+1]-a))
        row = words[word.group()]
        assert row["word"] in winners
        metric = analyze(phones,stock,ref,h,word)
        assert metric["pause_s"]==(b-a)*HOP/RATE
        takes = repairs(trace,front,row,phones,stock,ref,h,word,metric,pause_start=a*HOP/RATE)
        trial,recipe,_ = next(islice(takes,2,3))
        changed = trial!=original
        where = np.flatnonzero(changed)
        assert recipe["continuation"]=="today" and recipe["pitch_st"]==-3
        assert np.all(original[changed]==result[changed]) and where[-1]<a*HOP
        assert where[0]>=round((metric["word_start_s"]-.075)*RATE)
        result[changed] = trial[changed]
        checked.append(row["word"])
        print(row["word"],"pause",a*HOP/RATE,b*HOP/RATE,"changes",where[[0,-1]]/RATE)
    assert checked==["wet","chat","about"]
    pair=np.concatenate([original,np.zeros(round(.6*RATE),np.int16),result])
    path=OUT.with_name("rated-pauses-wet-chat-about-ab.wav")
    sf.write(path,pair,RATE,subtype="PCM_16")
    saved,rate=sf.read(path,dtype="int16")
    assert rate==RATE and np.array_equal(saved,pair)
    print("seconds",len(pair)/RATE)


if __name__=="__main__":
    main()
