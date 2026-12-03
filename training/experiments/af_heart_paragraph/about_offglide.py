"""Pitch-synchronous transfer of the rounded end of /aʊ/ before the /t/ closure."""
import csv
import hashlib
import json

import numpy as np
import soundfile as sf

from ending_atlas import HERE, OUT
from labeled_releases import RATE, db, rise
from remaining_releases import pcm


def main():
    pair,rate = sf.read(OUT.with_name("wet-chat-about-level-dip-ab.wav"),dtype="int16")
    gap = np.zeros(round(.6*RATE),np.int16)
    n = (len(pair)-len(gap))//2
    assert rate==RATE and n==round(5.25*RATE)
    before = pair[-n:]
    old = before.astype(float)/32768
    bank = OUT.with_name("marked-endings-ten.wav")
    rows = json.loads(bank.with_suffix(".json").read_text())
    row = next(r for r in rows if r["word"]=="about" and r["variant"]==2)
    with (HERE/"marked_endings_ratings.csv").open() as f:
        assert any(r["sha256"]==row["sha256"] and r["rating"]=="помогло" for r in csv.DictReader(f))
    source,sr = sf.read(bank,start=row["start"],stop=row["end"],dtype="int16")
    assert sr==rate and hashlib.sha256(source.tobytes()).hexdigest()==row["sha256"]
    source = source.astype(float)/32768

    # Pitch marks in the rounded portion of the positively rated short take.
    # Align successive grains to the same waveform phase by normalized correlation.
    mark = round(1.675*rate)
    marks = [mark]
    while mark<round(1.736*rate):
        previous = source[mark-90:mark+90]
        def similarity(lag):
            segment = source[mark+lag-90:mark+lag+90]
            return np.dot(previous,segment)/(np.linalg.norm(segment)+1e-12)
        mark += max(range(round(rate/151),round(rate/124)+1),key=similarity)
        marks.append(mark)
    centers = np.array(marks)
    start,stop = [round(x*rate) for x in (4.641,4.703)]
    samples = np.arange(start,stop)
    synth = np.zeros(len(old))
    norm = np.zeros(len(old))
    anchor = start-round(rate/116)
    while anchor<stop+round(rate/110):
        progress = np.clip((anchor-start)/(stop-start),0,1)
        period = round(rate/(116-7*progress))
        position = (1.683+.047*progress)*rate
        center = centers[np.argmin(abs(centers-position))]
        offsets = np.arange(-period,period+1)
        weights = .5+.5*np.cos(np.pi*offsets/period)
        synth[anchor+offsets] += weights*source[center+offsets]
        norm[anchor+offsets] += weights
        anchor += period
    synth /= np.maximum(norm,1e-8)
    # Match the local recorded energy while preserving the motion of the /ʊ/.
    kernel = np.hanning(round(.014*rate)+1)
    kernel /= kernel.sum()
    def power(x):
        return np.convolve(x*x,kernel,"same")
    gain = np.sqrt((power(old)+1e-12)/(power(synth)+1e-12)).clip(.1,10)
    mix = rise((samples-start)/(.009*rate))*rise((stop-samples)/(.011*rate))
    preserved = (1-mix)*old[samples]
    replacement = mix*gain[samples]*synth[samples]
    # Account for the overlap when matching RMS across the full edit.
    cross = preserved@replacement
    energy = replacement@replacement
    missing = old[samples]@old[samples]-preserved@preserved
    scale = (-cross+np.sqrt(cross**2+energy*missing))/energy
    new = before.copy()
    new[samples] = pcm(preserved+scale*replacement)
    delta = np.flatnonzero(new!=before)
    assert start<=delta[0]<=delta[-1]<stop
    level = db(new[samples].astype(float))-db(before[samples].astype(float))
    assert abs(level)<.05
    path = OUT.with_name("wet-chat-about-offglide-ab.wav")
    data = np.concatenate((before,gap,new))
    sf.write(path,data,rate,subtype="PCM_16")
    saved,sr = sf.read(path,dtype="int16")
    assert sr==rate and np.array_equal(saved,data)
    print(delta[[0,-1]]/rate,level,len(data)/rate)


if __name__=="__main__":
    main()
