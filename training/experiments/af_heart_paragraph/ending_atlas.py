"""Generate one stock Paradee 1.3 listening atlas of American English word endings."""
from html import escape
import json
from pathlib import Path
import re
import tempfile
import wave

import numpy as np
import onnxruntime as ort
from paradee import Paradee
from paradee.tts import MAX_PHONEMES, SAMPLE_RATE
from audition import add_cues

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parents[1]
OUT = TRAINING / "out/af_heart-compact/wavs/english-endings-stock.wav"
VOWELS = "AIOWYiuæɑəɛɪʊʌɔɜᵻɐᵊɚ"
TAIL = re.compile(f"([{VOWELS}])([^{VOWELS}]*)$")
# Misaki's compact tokens expanded for display. Keep the actual model input for inspection.
IPA = str.maketrans({"A":"eɪ", "I":"aɪ", "O":"oʊ", "W":"aʊ", "Y":"ɔɪ",
                     "ʤ":"dʒ", "ʧ":"tʃ", "T":"ɾ"})
VOICE = "af_heart"


def ending(word_phones):
    clean = word_phones.replace("ˌ", "").replace("ˈ", "").replace("ɾ", "T").replace("ʔ", "t")
    match = TAIL.search(clean)
    return match.groups() if match else None


def inspect(speech, sentence):
    phones = speech.phonemize(sentence, voice=VOICE).rstrip()
    lexical = phones.rstrip(".?!… ")
    last = lexical.split()[-1]
    if len(phones) > MAX_PHONEMES or set(phones) - set(speech.vocab):
        raise ValueError(f"Sentence outside the stock model input range: {sentence}: {phones}")
    return phones, last, ending(last)


def corpus(speech):
    rows = []
    for line in (HERE / "ending_sentences.txt").read_text().splitlines():
        if line.startswith("# "):
            group = line[2:]
        elif line:
            word = re.search(r"([A-Za-z]+)[?.!]$", line)[1]
            phones, last, key = inspect(speech, line)
            if key is None:
                raise ValueError(f"No final vowel detected in {word}: {last}")
            rows.append(dict(group=group, sentence=line, word=word, phones=phones, last=last,
                             ipa=last.translate(IPA), vowel=key[0].translate(IPA), coda=key[1].translate(IPA)))
    if not 1 <= len(rows) <= 100:
        raise ValueError("Choose between 1 and 100 sentences")
    return rows


def make():
    model = TRAINING / "hf/paradee-1.3"
    ort.set_seed(42)
    speech = Paradee(version="1.3", smooth_releases=False,
                     model_path=str(model/"paradee_int8.onnx"), config_path=str(model/"config.json"))
    rows = corpus(speech)
    gap = round(.75 * SAMPLE_RATE)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        tmp = Path(tmp)
        position = 0
        peak = 0.
        with tempfile.TemporaryFile(dir=tmp) as spool:
            for number, row in enumerate(rows, 1):
                phones = row.pop("phones")
                signal, durations = speech._run(phones, 1., VOICE)
                assert np.isfinite(signal).all() and signal.size > 0 and durations.size == len(phones) + 2
                first = phones.rfind(row["last"]) + 1
                word_start = round(signal.size * int(sum(durations[:first])) / int(sum(durations)))
                row.update(number=number, start=position, end=position+signal.size,
                           near=position+max(0, word_start-round(.70*SAMPLE_RATE)))
                assert row["start"] <= row["near"] < row["end"]
                spool.write(signal.astype("<f4").tobytes())
                position = row["end"] + gap
                peak = max(peak, float(np.max(np.abs(signal))))
            gain = min(1., .999 / peak)
            spool.seek(0)
            wav = tmp / OUT.name
            with wave.open(str(wav), "wb") as out:
                out.setparams((1,2,SAMPLE_RATE,0,"NONE","not compressed"))
                for row in rows:
                    if row["number"] > 1:
                        out.writeframesraw(bytes(2*gap))
                    n = row["end"] - row["start"]
                    y = np.frombuffer(spool.read(4*n), dtype="<f4")
                    out.writeframesraw(np.floor(y.astype(float)*gain*32768).astype("<i2").tobytes())
        add_cues(wav, rows)
        template = (HERE / "ending_atlas.html").read_text()
        payload = dict(rows=rows,rate=SAMPLE_RATE)
        page = wav.with_suffix(".html")
        page.write_text(template.replace("__WAV__", escape(OUT.name)).replace("__DATA__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c")))
        wav.replace(OUT)
        page.replace(OUT.with_suffix(".html"))
    print(f"Takes: {len(rows)}; seconds: {rows[-1]['end']/SAMPLE_RATE}; gain: {gain}; {OUT}",flush=True)


if __name__ == "__main__":
    make()
