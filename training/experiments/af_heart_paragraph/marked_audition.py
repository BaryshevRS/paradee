"""Generate ten indexed repairs per negative rating on the exact labeled takes."""
import csv
import hashlib
import json
import re
import tempfile
import wave

import numpy as np
import soundfile as sf

from audition import add_cues
from contextual_endings import WORD, pause_ranges
from ending_atlas import HERE, OUT, VOICE
from harmonic_sidebands import PHASE
from labeled_releases import RATE, db, rise
from name_speech import NameSpeech
from pause_branches import MODEL_DIR
from remaining_releases import Trace, analyze, pcm
from render import ACOUSTICS, DURATION, HOP, input_feed, predictor, prosody_graph

ALBUM = OUT.with_name("marked-endings-ten.wav")
ARCHIVE = {"AI": ("ai-96", [88,37,40,76,89]),
           "app": ("headline-chat-app-50", [44,32,33,43,45,46,47,48])}


def previous_choices(word):
    if word not in ARCHIVE:
        return
    album, numbers = ARCHIVE[word]
    page = OUT.with_name(album+".html").read_text()
    for number in numbers:
        match = re.search(fr'id="take-{number}" data-start="(\d+)" data-end="(\d+)" data-near="(\d+)" data-pcm="(\w+)"',page)
        a,b,near = map(int,match.groups()[:3])
        data,rate = sf.read(OUT.with_name(album+".wav"),start=a,stop=b,dtype="int16")
        assert rate==RATE and hashlib.sha256(data.tobytes()).hexdigest()==match[4]
        yield data,dict(method="archive",album=album,take=number),near-a


def render_context(trace,stock,ref,features,f0,lo,hi,strength,semitones,mode,donor_offset=0):
    """Apply one context donor with the original excitation and match the local vowel level."""
    time = np.arange(ref[ACOUSTICS[1]].size)*HOP/RATE
    samples = np.arange(stock.size)/RATE
    def weight(t):
        return rise((t-lo)/.025)*rise((hi-t)/.025)
    mask = weight(time)*strength
    idx = (np.arange(len(time))-donor_offset).clip(0,f0.size-1)
    acoustic = {}
    for k,donor in zip(ACOUSTICS,(features,f0),strict=True):
        original = ref[k]
        target = donor[...,idx]
        if k==ACOUSTICS[1]:
            target = target*np.exp2(semitones*rise((time-lo)/max(.025,hi-lo))/12)
        use = mode not in (("features",) if k==ACOUSTICS[1] else ("pitch",))
        acoustic[k]=(original+mask*(target-original)).astype(np.float32) if use else original
    raw = trace.head.run(None,{**acoustic,trace.noise:ref[trace.noise]})[0][0]
    core = (samples>lo+.01)&(samples<hi-.01)
    gain = float(np.clip(10**((db(stock[core])-db(raw[core]))/20),.35,3))
    signal = stock+weight(samples)*(gain*raw-stock)
    if not np.isfinite(signal).all():
        raise ValueError("Non-finite decoder output")
    return signal,gain


def repairs(trace,front,row,phones,stock,ref,h,word,m,pause_start=None):
    near = round(max(0,m["word_start_s"]-.65)*RATE)
    yield pcm(stock),dict(method="stock"),near
    count = 0
    for take in previous_choices(row["word"]):
        yield take
        count += 1
    pitch = ref[ACOUSTICS[1]][0]
    a,b = [round(m[k]*RATE) for k in ("voiced_start_s","voiced_end_s")]
    if row["rating"]=="гласная" or not row["coda"] or row["word"]=="wet":
        stable = trace.stable_harmonics(ref,h)
        delta = NameSpeech._release_delta(stable,h,ref["waveform"][0]-h,ref[PHASE].ravel(),
                                          pitch,a,b,b if row["coda"] else b+6*HOP)
        yield pcm(stock+delta),dict(method="phase_and_band",voiced_samples=[a,b]),near
        count += 1
    # Anchor the full prefix, including the target, to precisely the original
    # phoneme durations. Only use decoder features belonging to this word.
    prefix = phones[:word.end()]
    ids = np.arange(len(prefix)+1,dtype=np.int64)
    native = ref[DURATION][ids].astype(np.float32)
    start = max(m["word_start_s"]-.075,a/RATE-.07,0)
    quiet_start = pause_ranges(stock)[1][-1][0]*HOP/RATE if pause_start is None else pause_start
    end = min(m["word_end_s"],quiet_start)
    coda = bool(row["coda"])
    # The listener tagged the consonant in well/tour/ask and both parts
    # in booklet/edit/ajar. Probe the coda separately on these recordings.
    target_coda = coda and row["rating"]!="гласная"
    donors = {}
    settings = [("today",1.,-3,"both"),("again",1.,0,"both"),("today",1.,0,"features"),
                ("today",.55,-1.5,"both"),("again",.7,-2,"both"),("today",1.,0,"pitch"),
                ("today",1.,0,"coda" if target_coda else "vowel"),
                ("again",1.,0,"coda" if target_coda else "vowel"),
                ("today",1.,2,"both"),("again",.4,1,"both")]
    for continuation,strength,semitones,mode in settings[:10-count]:
        if continuation not in donors:
            suffix = trace.speech.phonemize(continuation+".",voice=VOICE)
            feed = input_feed(prefix+" "+suffix,trace.speech.vocab,False)
            features,f0,d = front.run(None,{**feed,"indices":ids,"frames":native})
            assert np.array_equal(d[ids],native)
            donors[continuation] = features,f0
        features,f0 = donors[continuation]
        lo = max(start,b/RATE-.025) if mode=="coda" else start
        if mode=="vowel":
            lo=max(lo,b/RATE-.07)
        hi = min(end,b/RATE+.0125) if mode=="vowel" or (coda and not target_coda) else end
        assert hi>lo+.025
        signal,gain = render_context(trace,stock,ref,features,f0,lo,hi,strength,semitones,mode)
        assert np.max(np.abs(signal))<1
        yield pcm(signal),dict(method="context",continuation=continuation,mix=strength,
                               pitch_st=semitones,mode=mode,start_s=lo,end_s=hi,gain=gain),near


def write_page(rows):
    page = (HERE/"ending_atlas.html").read_text()
    page = page.replace("paradee-af-heart-endings-v1-","paradee-marked-repairs-v1-")
    page = page.replace("['','гласная','согласная','обе','неясно','чисто']","['','помогло','частично','без разницы','хуже']")
    page = page.replace("rows.length+' предложений.", "rows.length+' записей. В каждом блоке исходник и 10 вариантов.")
    page = page.replace("Номер, слово или фонема","Номер или слово")
    page = page.replace("В таблице приведено произношение, которое получил синтезатор.","Выберите оценку в строке. Кнопка «Скопировать отметки» собирает результаты по словам и вариантам.")
    page = page.replace("<th>Скрежет</th>","<th>Оценка</th>").replace("<th>Окончание</th>","<th>Вариант</th>")
    page = page.replace("node('td','/'+r.vowel+r.coda+'/')","node('td',r.variant||'Исходник')")
    page = page.replace(".map(r=>r.number)",".map(r=>r.word+' '+(r.variant||'исходник'))")
    return page.replace("__WAV__",ALBUM.name).replace("__DATA__",json.dumps(dict(rows=rows,rate=RATE),ensure_ascii=False))


def main():
    trace = Trace()
    front = predictor(prosody_graph(MODEL_DIR/"paradee_int8.onnx",trace.speech.vocab))
    atlas,rate = sf.read(OUT,dtype="int16")
    assert rate==RATE
    rows = []
    pos = 0
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        from pathlib import Path
        wav = Path(tmp)/ALBUM.name
        with wave.open(str(wav),"wb") as stream, (HERE/"ending_ratings.csv").open() as ratings:
            stream.setparams((1,2,RATE,0,"NONE",""))
            for row in csv.DictReader(ratings):
                phones,stock,ref,h = trace.utterance(row["sentence"])
                if row["rating"] in {"чисто","неясно"}:
                    continue
                assert np.array_equal(pcm(stock),atlas[int(row["start_sample"]):int(row["end_sample"])])
                word = list(WORD.finditer(phones))[-1]
                metric = analyze(phones,stock,ref,h,word)
                assert metric["pause_s"]>0
                hashes=set()
                for variant,(signal,recipe,near) in enumerate(repairs(trace,front,row,phones,stock,ref,h,word,metric)):
                    digest=hashlib.sha256(signal.tobytes()).hexdigest()
                    assert digest not in hashes,(row["word"],variant)
                    hashes.add(digest)
                    if rows:
                        stream.writeframesraw(bytes(2*10800))
                        pos+=10800
                    rows.append(dict(number=len(rows)+1,atlas=row["number"],group=row["word"]+" · "+row["rating"],
                                     word=row["word"],sentence=row["sentence"],ipa=row["model_phones"],vowel=row["vowel"],
                                     coda=row["coda"],variant=variant,recipe=recipe,sha256=digest,start=pos,end=pos+len(signal),near=pos+near))
                    stream.writeframesraw(signal.astype("<i2").tobytes())
                    pos+=len(signal)
                assert len(hashes)==11
                print(row["word"],flush=True)
        assert len(rows)==286
        add_cues(wav,rows)
        with sf.SoundFile(wav) as album:
            assert len(album)==pos
            for r in rows:
                album.seek(r["start"])
                assert hashlib.sha256(album.read(r["end"]-r["start"],dtype="int16").tobytes()).hexdigest()==r["sha256"]
        wav.replace(ALBUM)
        ALBUM.with_suffix(".html").write_text(write_page(rows))
        ALBUM.with_suffix(".json").write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    print("seconds",pos/RATE)


if __name__=="__main__":
    main()
