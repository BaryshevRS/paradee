"""Apply the rated 'today' donor to af_heart speech at measured pauses."""
import argparse
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

from contextual_endings import WORD, pause_ranges
from ending_atlas import VOICE, VOWELS
from marked_audition import render_context
from paradee.tts import MAX_PHONEMES
from pause_branches import MODEL_DIR
from remaining_releases import Trace, analyze, pcm
from render import DURATION, HOP, SAMPLE_RATE, input_feed, predictor, prosody_graph

FRAME = HOP / SAMPLE_RATE


class PauseSpeech:
    def __init__(self):
        self.trace = Trace()
        vocab = self.trace.speech.vocab
        self.front = predictor(prosody_graph(MODEL_DIR/"paradee_int8.onnx",vocab))
        self.suffix = " "+self.trace.speech.phonemize("today.",voice=VOICE)

    def donor(self,prefix,durations):
        # Keep the donor within the encoder's 512 positions, even at chunk end.
        trim = max(0,len(prefix)+len(self.suffix)-MAX_PHONEMES)
        if trim:
            space = prefix.find(" ",trim)
            if space>=0:
                trim = space+1
        ids = np.arange(1,len(prefix)-trim+1,dtype=np.int64)
        ids = np.r_[0,ids]
        timing = np.r_[durations[0],durations[1+trim:len(prefix)+1]].astype(np.float32)
        feed = input_feed(prefix[trim:]+self.suffix,self.trace.speech.vocab,False)
        x,f0,actual = self.front.run(None,{**feed,"indices":ids,"frames":timing})
        if not np.array_equal(actual[ids],timing):
            raise ValueError("Donor timing changed")
        return x,f0,2*int(sum(durations[1:trim+1]))

    def chunk(self,phonemes):
        phones,stock,ref,h = self.trace.chunk(phonemes)
        original = pcm(stock)
        result = original.copy()
        durations = ref[DURATION]
        edges = 2*np.r_[0,np.cumsum(durations.astype(int))]
        words = [w for w in WORD.finditer(phones) if any(c.isalpha() for c in w.group())]
        log = []
        last_gap = 0
        for start,end in pause_ranges(stock)[1]:
            if end-start<6:
                continue
            if start==0:
                last_gap=end
                continue
            candidates = [w for w in words if edges[w.start()+1]<start
                          and start-6<=edges[w.end()+1]<=end+4 and edges[w.end()+1]>last_gap]
            pause = start*FRAME
            word = min(candidates,key=lambda w:abs(edges[w.end()+1]-start),default=None)
            if word is None:
                log.append((pause,"(unaligned)",None))
                last_gap=end
                continue
            # A brief quiet gap can contain a reduced word, such as "it" in
            # "say it back". In that case the word before the gap is still
            # part of a connected phrase.
            covers_word = any(
                start <= edges[next_word.start()+1] < edges[next_word.end()+1] <= end
                for next_word in words
            )
            if covers_word:
                log.append((pause,word.group(),None))
                continue
            vowels = [i for i,c in enumerate(word.group()) if c in VOWELS]
            metric = analyze(phones,stock,ref,h,word) if vowels else {}
            lo = max(last_gap*FRAME,(edges[word.start()+1]-6)*FRAME,
                     metric.get("voiced_start_s",pause-.075)-.07,0.)
            hi = min(edges[word.end()+1]*FRAME,pause)
            coda = word.group()[vowels[-1]+1:] if vowels else ""
            # Stop before obstruent release. Voiced sonorant endings can carry the glide.
            if coda and any(c not in "lmnrɹŋjw" for c in coda):
                hi = min(hi,metric.get("voiced_end_s",hi)+FRAME)
            last_gap=end
            if hi-lo<=.025:
                log.append((pause,word.group(),None))
                continue
            x,f0,offset = self.donor(phones[:word.end()],durations)
            signal,_ = render_context(self.trace,stock,ref,x,f0,lo,hi,1.,-3,"both",offset)
            if np.max(np.abs(signal))>=1:
                raise ValueError("PCM overflow in "+word.group())
            trial = pcm(signal)
            changed = trial!=original
            assert np.array_equal(result[changed],original[changed])
            result[changed]=trial[changed]
            log.append((pause,word.group(),(lo,hi)))
        return original,result,log

    def generate(self,text):
        for phones in self.trace.speech._chunks(text,VOICE):
            yield self.chunk(phones)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text",nargs="?",help="English text (default: stdin)")
    parser.add_argument("-o","--out",required=True,type=Path)
    parser.add_argument("--ab",type=Path,help="Also write stock then patched speech")
    args = parser.parse_args()
    if args.ab and args.ab.resolve()==args.out.resolve():
        parser.error("--ab and --out require different paths")
    text = args.text if args.text is not None else sys.stdin.read()
    stock,patched = [],[]
    length=0
    for original,result,log in PauseSpeech().generate(text):
        for t,word,window in log:
            print(f"{length/SAMPLE_RATE+t:.3f}s  {word}  "+("patched" if window else "skipped"))
        stock.append(original)
        patched.append(result)
        length+=len(original)
    if not length:
        parser.error("Provide text containing speech")
    output = np.concatenate(patched)
    sf.write(args.out,output,SAMPLE_RATE,subtype="PCM_16")
    if args.ab:
        gap = np.zeros(round(.6*SAMPLE_RATE),np.int16)
        sf.write(args.ab,np.concatenate([*stock,gap,output]),SAMPLE_RATE,subtype="PCM_16")


if __name__=="__main__":
    main()
