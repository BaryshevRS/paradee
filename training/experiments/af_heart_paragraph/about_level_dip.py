"""Isolate the short level dip in the partially improved connected about."""
import numpy as np
import soundfile as sf

from ending_atlas import OUT
from labeled_releases import RATE, db, rise
from render import HOP


def main():
    pair,rate = sf.read(OUT.with_name("wet-chat-about-voiced-release-ab.wav"),dtype="int16")
    gap = np.zeros(round(.6*RATE),np.int16)
    n = (pair.size-gap.size)//2
    assert rate==RATE and n==round(5.25*RATE) and not pair[n:n+len(gap)].any()
    before = pair[-n:]
    signal = before.astype(float)/32768
    # The low frame lies between two strong frames inside the voiced /aʊ/.
    # Interpolate just its level from the flanks, retaining the actual pitch cycles.
    low = round(4.625*RATE)
    left,right = low-HOP,low+2*HOP
    levels = [db(signal[i:i+HOP]) for i in (left,low,low+HOP)]
    desired = (levels[0]+levels[2])/2
    t = np.arange(left,right)
    width = HOP/4
    mix = rise((t-(low-width))/width)*rise((low+HOP+width-t)/width)
    boost_db = np.clip(desired-levels[1],0,6)
    result = before.copy()
    result[left:right] = np.rint(before[t].astype(float)*10**(boost_db*mix/20)).astype(np.int16)
    changed = np.flatnonzero(result!=before)
    assert changed.size and changed[0]>=left and changed[-1]<right
    core = slice(round(4.50*RATE),round(4.708*RATE))
    level_change = db(result[core].astype(float))-db(before[core].astype(float))
    assert abs(level_change)<.5
    def rebound(pcm):
        y = pcm.astype(float)
        return db(y[low+HOP:low+2*HOP])-db(y[low:low+HOP])
    print("changed seconds",changed[[0,-1]]/RATE,"rebound dB",rebound(before),rebound(result),
          "vowel level change dB",level_change)
    assert abs(rebound(result))<abs(rebound(before))-3
    path = OUT.with_name("wet-chat-about-level-dip-ab.wav")
    data = np.concatenate([before,gap,result])
    sf.write(path,data,RATE,subtype="PCM_16")
    saved,sr = sf.read(path,dtype="int16")
    assert sr==RATE and np.array_equal(saved,data)


if __name__=="__main__":
    main()
