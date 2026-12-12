"""Render a Cartesian sweep from TOML as one chaptered Paradee 1.3 WAV."""

import argparse
from dataclasses import dataclass, fields, replace
from functools import lru_cache
import hashlib
import html
from itertools import product
import json
from pathlib import Path
import struct
import tempfile
import tomllib
import wave

import numpy as np
from onnx import TensorProto, helper, utils
import onnxruntime as ort

from paradee import Paradee
from paradee.tts import MAX_PHONEMES
from contextual_endings import WORD
from pause_branches import ASR, F0, HARMONIC_GAIN, MAIN_GAIN, N, PULSE, SHORT_GAIN, STYLE
from render import ACOUSTICS, HOP, SAMPLE_RATE, input_feed, predictor, prosody_graph, session


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
FRAME = HOP / SAMPLE_RATE
FRONT = [ASR, F0, N, STYLE]
UNIT_RE, UNIT_IM = "/head/Div_output_0", "/head/Div_1_output_0"
MODULATION = [f"/head/Gather_{k}_output_0" for k in range(8, 12)]
FILTERS = [HARMONIC_GAIN, MAIN_GAIN, SHORT_GAIN, PULSE, UNIT_RE, UNIT_IM, *MODULATION]


@dataclass(frozen=True)
class Controls:
    voice: str = "af_heart"
    seed: int = 42
    speed: float = 1.
    pronunciation: str = ""
    duration_scale: float = 1.
    token_durations_ms: tuple = ()
    start_offset_ms: float = -55.
    end_offset_ms: float = 0.
    transition_in_ms: float = 60.
    transition_out_ms: float = 40.
    pitch_semitones: float = 0.
    pitch_floor_hz: float = 0.
    pitch_ceiling_hz: float = 0.
    pitch_points_ms_hz: tuple = ()
    voiced_tail_ms: float = 0.
    tail_anchor_hz: float = 160.
    tail_fall_semitones: float = 1.5
    n_scale: float = 1.
    n_bias: float = 0.
    asr_scale: float = 1.
    harmonic_gain_db: float = 0.
    noise_gain_db: float = 0.
    main_noise_db: float = 0.
    short_noise_db: float = 0.
    noise_modulation: tuple = (1., 1., 1., 1.)
    pulse_shift_scale: float = 1.
    pulse_offset_cycles: float = 0.
    spectral_phase_scale: float = 1.
    harmonic_tilt_db_octave: float = 0.
    harmonic_envelope_scale: float = 1.
    word_gain_db: float = 0.
    release_gain_db: float = 0.
    release_lead_ms: float = 110.
    release_transition_ms: float = 80.


def freeze(value):
    return tuple(map(freeze, value)) if isinstance(value, list) else value


def sweep(settings):
    base = Controls(**{key: freeze(v) for key, v in settings["parameters"].items()})
    grid = settings["grid"]
    keys = list(grid)
    if set(keys) - {f.name for f in fields(base)}:
        raise ValueError(f"unknown grid parameter: {set(keys) - {f.name for f in fields(base)}}")
    axes = [tuple(map(freeze, grid[k])) for k in keys]
    if any(not a or len(set(a)) != len(a) for a in axes):
        raise ValueError("each grid axis needs distinct values")
    count = 1
    for axis in axes:
        count *= len(axis)
    extra = settings.get("extra_takes", [])
    count += len(extra)
    if not 1 <= count <= 100:
        raise ValueError(f"the grid gives {count} takes; choose between 1 and 100")
    cases = [replace(base, **dict(zip(keys, row, strict=True))) for row in product(*axes)]
    for overrides in extra:
        cases.append(replace(base, **{k: freeze(v) for k, v in overrides.items()}))
        keys.extend(k for k in overrides if k not in keys)
    if len(set(cases)) != len(cases):
        raise ValueError("the audition contains duplicate settings")
    return keys, cases


def rise(x):
    return .5 - .5 * np.cos(np.pi * np.clip(x, 0, 1))


def window(t, start, end, controls):
    up = max(controls.transition_in_ms / 1000, 1 / SAMPLE_RATE)
    down = max(controls.transition_out_ms / 1000, 1 / SAMPLE_RATE)
    return rise(np.minimum((t - start) / up, (end - t) / down)).astype(np.float32)


def gain(db):
    return np.power(10., np.asarray(db) / 20.)


def adjust_pitch(native, time, mask, start, end, c):
    original = native[0]
    region = (time >= start) & (time < end)
    voiced = np.flatnonzero(region & (original > 10))
    off = min(time.size, voiced[-1] + 1) if voiced.size else np.searchsorted(time, end)
    edited = original.copy()
    active = original > 10
    edited[active] *= 2 ** (c.pitch_semitones / 12)
    if c.pitch_floor_hz:
        edited[active] = np.maximum(edited[active], c.pitch_floor_hz)
    if c.pitch_ceiling_hz:
        edited[active] = np.minimum(edited[active], c.pitch_ceiling_hz)
    if c.voiced_tail_ms and voiced.size:
        breaks = np.flatnonzero(np.diff(voiced) > 1)
        run = voiced[breaks[-1] + 1:] if breaks.size else voiced
        above = run[edited[run] >= c.tail_anchor_hz]
        anchor = above[-1] if above.size else run[np.argmax(edited[run])]
        stop = min(time.size, np.searchsorted(time, end), off + round(c.voiced_tail_ms / (1000 * FRAME)))
        # Continue the same voiced run through the release at the native frame rate.
        if stop > anchor:
            arc = rise(np.linspace(0, 1, stop - anchor))
            edited[anchor:stop] = edited[anchor] * np.exp2(-arc * c.tail_fall_semitones / 12)
    if c.pitch_points_ms_hz:
        points = np.asarray(c.pitch_points_ms_hz, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or np.any(np.diff(points[:, 0]) <= 0) or np.any(points[:, 1] < 0):
            raise ValueError("pitch_points_ms_hz needs ordered [ms, Hz] pairs")
        ms = (time - start) * 1000
        use = (ms >= points[0, 0]) & (ms <= points[-1, 0])
        edited[use] = np.interp(ms[use], points[:, 0], points[:, 1])
    return (original + mask * (edited - original))[None], off * FRAME


class Renderer:
    def __init__(self, cfg):
        model_dir = ROOT / cfg["engine"]["model_dir"]
        path = model_dir / cfg["engine"]["checkpoint"]
        config_path = model_dir / "config.json"
        config = json.loads(config_path.read_text())
        if config["version"] != "1.3":
            raise ValueError("this audition requires Paradee 1.3")
        self.vocab, self.voices = config["vocab"], config["voices"]
        self.speech = Paradee(version="1.3", smooth_releases=False,
                              model_path=str(path), config_path=str(config_path))
        self.text = cfg["speech"]
        model = prosody_graph(path, self.vocab)
        cut = utils.Extractor(model).extract_model
        self.front = predictor(model, FRONT)
        self.trunk = session(cut(FRONT, [ACOUSTICS[0]]))
        self.filters = session(cut(ACOUSTICS, FILTERS))
        self.noise = next(n.output[0] for n in model.graph.node if n.op_type == "RandomNormalLike")
        self.synth = session(cut([*ACOUSTICS, self.noise, *FILTERS], ["waveform"]))
        model.graph.output.append(helper.make_tensor_value_info(self.noise, TensorProto.FLOAT, [1, "samples"]))
        self.native = model
        self.excitations = {}

    @lru_cache(maxsize=16)
    def features(self, voice, speed, pronunciation, duration_scale, token_ms):
        if speed <= 0 or duration_scale <= 0:
            raise ValueError("speed and duration_scale must be positive")
        phones = self.text["phonemes"] or self.speech.phonemize(self.text["text"], voice=voice)
        matches = [w for w in WORD.finditer(phones) if w.group() == self.text["target_phonemes"]]
        if not matches:
            raise ValueError(f"target phonemes absent from: {phones}")
        word = matches[self.text["occurrence"]]
        replacement = pronunciation or word.group()
        phones = phones[:word.start()] + replacement + phones[word.end():]
        if len(phones) > MAX_PHONEMES or any(ch not in self.vocab for ch in phones):
            raise ValueError("the entire utterance must fit the 1.3 phoneme vocabulary and single-pass token limit")
        feed = input_feed(phones, self.vocab, False)
        feed["voice"][:] = self.voices.index(voice)
        feed["speed"][:] = speed
        for punctuation, strength in self.text["punctuation_blend"].items():
            for i, ch in enumerate(phones, 1):
                if ch == punctuation:
                    feed["blend"][0, i, 0] = strength
        indices = np.arange(word.start() + 1, word.start() + len(replacement) + 1, dtype=np.int64)
        def predict(ids, frames):
            return self.front.run(None, {**feed, "indices": ids, "frames": frames})
        *features, durations = predict(np.empty(0, np.int64), np.empty(0, np.float32))
        if duration_scale != 1 or token_ms:
            frames = np.maximum(1, np.rint(durations[indices] * duration_scale))
            if token_ms:
                if len(token_ms) != indices.size:
                    raise ValueError("token_durations_ms needs one value per target phoneme/stress token")
                ms = np.asarray(token_ms)
                frames = np.where(ms > 0, np.maximum(1, np.rint(ms / (2000 * FRAME))), frames)
            *features, durations = predict(indices, frames.astype(np.float32))
        bounds = np.r_[0, np.cumsum(durations)] * (2 * FRAME)
        return features, (float(bounds[indices[0]]), float(bounds[indices[-1] + 1])), feed

    def excitation(self, seed, samples, feed):
        previous = self.excitations.get(seed)
        if previous is None or previous.size < samples:
            # The stock ORT generator has the same seeded prefix at different lengths.
            speed = float(feed["speed"][0])
            while True:
                ort.set_seed(seed)
                value, = session(self.native).run([self.noise], {**feed, "speed": np.array([speed], np.float32)})
                if value.size >= samples:
                    break
                speed *= .5
                if speed < .01:
                    raise ValueError("could not create enough seeded excitation for the requested duration")
            if previous is not None and not np.array_equal(previous, value[:, :previous.size]):
                raise ValueError("native noise prefix changed; paired comparison would be invalid")
            self.excitations[seed] = value
        return self.excitations[seed][:, :samples]

    @lru_cache(maxsize=1)
    def body(self, c):
        features, bounds, feed = self.features(c.voice, c.speed, c.pronunciation, c.duration_scale, c.token_durations_ms)
        asr, pitch, noise_feature, style = features
        start = max(0., bounds[0] + c.start_offset_ms / 1000)
        end = min(pitch.size * FRAME, bounds[1] + c.end_offset_ms / 1000)
        if end <= start:
            raise ValueError("the control window is empty")
        time = np.arange(pitch.size) * FRAME
        mask = window(time, start, end, c)
        new_pitch, off = adjust_pitch(pitch, time, mask, start, end, c)
        adjusted_n = noise_feature + mask * (noise_feature * (c.n_scale - 1) + c.n_bias)
        asr_mask = window(np.arange(asr.shape[-1]) * 2 * FRAME, start, end, c)
        x, = self.trunk.run(None, {ASR: asr * (1 + asr_mask * (c.asr_scale - 1)), F0: new_pitch,
                                  N: adjusted_n, STYLE: style})
        acoustic = {ACOUSTICS[0]: x, F0: new_pitch}
        params = dict(zip(FILTERS, self.filters.run(None, acoustic), strict=True))
        self.adjust_filters(params, start, end, c)
        excitation = self.excitation(c.seed, pitch.size * HOP, feed)
        wave_out, = self.synth.run(None, {**acoustic, **params, self.noise: excitation})
        return wave_out[0], start, end, off

    @staticmethod
    def adjust_filters(p, start, end, c):
        mask = window(np.arange(p[HARMONIC_GAIN].shape[-1]) * FRAME / 2, start, end, c)
        short_mask = window(np.arange(p[SHORT_GAIN].shape[1]) * FRAME / 4, start, end, c)
        p[MAIN_GAIN] *= gain(mask * (c.noise_gain_db + c.main_noise_db))
        p[SHORT_GAIN] *= gain(short_mask[None, :, None] * (c.noise_gain_db + c.short_noise_db))
        for name, strength in zip(MODULATION, c.noise_modulation, strict=True):
            p[name] *= 1 + mask * (strength - 1)
        p[PULSE] = np.clip(p[PULSE] + mask * (p[PULSE] * (c.pulse_shift_scale - 1) + 2 * c.pulse_offset_cycles), -1, 1)
        if c.spectral_phase_scale != 1:
            phase = np.angle(p[UNIT_RE] + 1j * p[UNIT_IM])
            rotation = np.exp(1j * (c.spectral_phase_scale - 1) * mask * phase)
            unit = (p[UNIT_RE] + 1j * p[UNIT_IM]) * rotation
            p[UNIT_RE], p[UNIT_IM] = unit.real.copy(), unit.imag.copy()
        harmonics = p[HARMONIC_GAIN]
        if c.harmonic_envelope_scale != 1:
            if c.harmonic_envelope_scale <= 0:
                raise ValueError("harmonic_envelope_scale must be positive")
            bins = np.arange(harmonics.shape[1])
            position = np.clip(bins / c.harmonic_envelope_scale, 0, bins[-1])
            left = np.minimum(position.astype(int), bins[-1] - 1)
            frac = (position - left).astype(np.float32)[None, :, None]
            warped = harmonics[:, left] + frac * (harmonics[:, left + 1] - harmonics[:, left])
            harmonics += mask * (warped - harmonics)
        freq = np.linspace(0, SAMPLE_RATE / 2, harmonics.shape[1]).clip(min=80)
        db = c.harmonic_gain_db + c.harmonic_tilt_db_octave * np.log2(freq / 1000)
        harmonics *= gain(db[None, :, None] * mask)

    def render(self, controls):
        c = controls
        body = replace(c, word_gain_db=0., release_gain_db=0., release_lead_ms=110., release_transition_ms=80.)
        audio, start, end, off = self.body(body)
        t = np.arange(audio.size) / SAMPLE_RATE
        mask = window(t, start, end, c)
        release = rise((t - off + c.release_lead_ms / 1000) / max(c.release_transition_ms / 1000, 1 / SAMPLE_RATE))
        return audio * gain(mask * (c.word_gain_db + c.release_gain_db * release)), (start, end)


def riff_chunk(name, data):
    return name + struct.pack("<I", len(data)) + data + bytes(len(data) % 2)


def add_cues(path, takes):
    points = []
    labels = []
    for row in takes:
        number, start = row["number"], row["start"]
        points.append(struct.pack("<II4sIII", number, start, b"data", 0, 0, start))
        name = f"#{number:02d}".encode("ascii") + bytes(1)
        labels.append(riff_chunk(b"labl", struct.pack("<I", number) + name))
    with path.open("r+b") as file:
        file.seek(0, 2)
        file.write(riff_chunk(b"cue ", struct.pack("<I", len(points)) + b"".join(points)))
        file.write(riff_chunk(b"LIST", b"adtl" + b"".join(labels)))
        size = file.tell() - 8
        file.seek(4)
        file.write(struct.pack("<I", size))


def timestamp(samples):
    tenths = round(samples * 10 / SAMPLE_RATE)
    return f"{tenths // 600}:{tenths % 600 // 10:02d}.{tenths % 10}"


HEADINGS = {
    "token_durations_ms": "Длительности токенов, мс",
    "pitch_semitones": "Высота, полутоны",
    "harmonic_tilt_db_octave": "Наклон гармоник, дБ/окт.",
    "short_noise_db": "Короткая шумовая ветка, дБ",
    "pitch_floor_hz": "Порог высоты, Гц",
    "end_offset_ms": "Сдвиг конца правки, мс",
    "pronunciation": "Ударение",
    "n_bias": "Смещение N",
    "voiced_tail_ms": "Озвончение, мс",
    "pulse_shift_scale": "Сдвиг импульса, ×",
    "noise_gain_db": "Шум, дБ",
    "word_gain_db": "Слово, дБ",
}


def write_index(path, wav_name, speech, keys, takes):
    esc = html.escape
    header = "".join(f'<th>{esc(HEADINGS.get(k, k))}</th>' for k in keys)
    rows = []
    for take in takes:
        values = []
        for key in keys:
            value = take["values"][key]
            if key == "pronunciation":
                value = value or speech["target_phonemes"]
            values.append(f"<td>{esc(str(value))}</td>")
        rows.append(
            f'<tr id="take-{take["number"]}" data-start="{take["start"]}" data-end="{take["end"]}" '
            f'data-near="{take["near"]}" data-pcm="{take["sha256"]}">'
            f'<th><button data-from="start">№{take["number"]:02d}</button></th>'
            f'<td>{timestamp(take["start"])}</td><td><button data-from="near">К слову</button></td>'
            + "".join(values) + "</tr>"
        )
    page = f"""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Paradee 1.3 · варианты произношения</title>
<style>
body{{font:16px/1.45 system-ui,sans-serif;max-width:69rem;margin:1.5rem auto;padding:0 1rem;color:#1c2330}}
h1{{font-size:1.5rem;margin-bottom:.3rem}} p{{margin:.4rem 0}} .player{{position:sticky;top:0;background:white;padding:.7rem 0;border-bottom:1px solid #aeb8bf}}
audio{{display:block;width:min(100%,44rem);margin-bottom:.4rem}} .table{{overflow-x:auto}}
table{{border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap;margin-top:1rem}}
th,td{{text-align:left;padding:.38rem .55rem;border-bottom:1px solid #d5dadf}}
button{{font:inherit;color:#13466d;cursor:pointer}} tr.current{{background:#dceffc}}
label{{display:inline-flex;align-items:center;gap:.3rem;margin-right:1rem}} output{{font-weight:600}}
</style><h1>Paradee 1.3 · {len(takes)} вариантов</h1>
<p lang="en">{esc(speech["text"])}</p>
<div class="player"><audio controls preload="metadata" src="{esc(wav_name, quote=True)}"></audio>
<label><input id="single" type="checkbox" checked>Остановиться после выбранного дубля</label>
<output></output></div>
<p>Номер запускает всю фразу. «К слову» запускает тот же дубль примерно за секунду до целевого слова.</p>
<div class="table"><table><thead><tr><th>Дубль</th><th>Время</th><th></th>{header}</tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
"""
    script = """
<script>
const audio = document.querySelector("audio");
const rows = Array.from(document.querySelectorAll("tbody tr"));
const single = document.querySelector("#single");
const output = document.querySelector("output");
let selected = null, current = null, pending = null, frame = 0;
const seconds = samples => Number(samples) / __RATE__;
function update() {
  const t = audio.currentTime;
  if (selected && single.checked && t >= seconds(selected.dataset.end)) {
    selected = null;
    audio.pause();
  }
  const row = rows.find(r => t >= seconds(r.dataset.start) && t < seconds(r.dataset.end));
  if (current !== row) {
    if (current) current.classList.remove("current");
    if (row) row.classList.add("current");
    output.textContent = row ? row.querySelector("button").textContent : "";
    current = row;
  }
}
function playRow(row, from) {
  if (audio.readyState === 0) { pending = [row, from]; audio.load(); return; }
  selected = row;
  audio.currentTime = seconds(row.dataset[from]);
  audio.play().catch(err => { output.textContent = err.message; });
  update();
}
audio.addEventListener("loadedmetadata", () => {
  if (pending) { const args = pending; pending = null; playRow(...args); }
});
document.querySelector("tbody").addEventListener("click", event => {
  const button = event.target.closest("button");
  if (button) playRow(button.closest("tr"), button.dataset.from);
});
audio.addEventListener("timeupdate", update);
audio.addEventListener("play", function tick() {
  cancelAnimationFrame(frame);
  update();
  if (!audio.paused) frame = requestAnimationFrame(tick);
});
audio.addEventListener("pause", () => cancelAnimationFrame(frame));
</script></html>
"""
    path.write_text(page + script.replace("__RATE__", str(SAMPLE_RATE)), encoding="utf-8")


def build(cfg, output):
    keys, configs = sweep(cfg)
    album = cfg["album"]
    gap = round(SAMPLE_RATE * album["gap_ms"] / 1000)
    if gap < 0 or album["peak_ceiling_dbfs"] > 0:
        raise ValueError("gap_ms must be nonnegative and peak_ceiling_dbfs at most 0")
    if output.suffix.lower() != ".wav":
        raise ValueError("output must be a .wav path")
    output.parent.mkdir(parents=True, exist_ok=True)
    renderer = Renderer(cfg)
    position, peak = 0, 0.
    takes = []
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        with tempfile.TemporaryFile(dir=folder) as spool:
            for number, c in enumerate(configs, 1):
                samples, (start, _) = renderer.render(c)
                samples = np.asarray(samples, dtype="<f4")
                if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
                    raise ValueError(f"invalid audio in take {number}")
                peak = max(peak, float(np.max(np.abs(samples))))
                takes.append(dict(number=number, start=position, end=position + samples.size,
                                  near=position + max(0, round((start - .9) * SAMPLE_RATE)),
                                  values={k: getattr(c, k) for k in keys}))
                position += samples.size + gap
                spool.write(samples.tobytes())
                if number % 12 == 0 or number == len(configs):
                    print(f"{number}/{len(configs)}", flush=True)
            level = min(gain(album["master_gain_db"]), gain(album["peak_ceiling_dbfs"]) / max(peak, 1e-12))
            spool.seek(0)
            wav = folder / output.name
            with wave.open(str(wav), "wb") as file:
                file.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                for row in takes:
                    if row["number"] > 1:
                        file.writeframesraw(bytes(2 * gap))
                    size = row["end"] - row["start"]
                    samples = np.frombuffer(spool.read(4 * size), dtype="<f4")
                    pcm = np.floor(samples.astype("float64") * level * 32768).clip(-32768, 32767).astype("<i2").tobytes()
                    file.writeframesraw(pcm)
                    row["sha256"] = hashlib.sha256(pcm).hexdigest()
        add_cues(wav, takes)
        index = wav.with_suffix(".html")
        write_index(index, output.name, cfg["speech"], keys, takes)
        wav.replace(output)
        index.replace(output.with_suffix(".html"))
    print(json.dumps({"wav": str(output), "takes": len(takes), "seconds": takes[-1]["end"] / SAMPLE_RATE,
                      "distinct_pcm": len({r["sha256"] for r in takes}), "master_gain_db": 20 * np.log10(level),
                      "peak_dbfs": 20 * np.log10(max(peak, 1e-12) * level)}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "audition.toml")
    parser.add_argument("-o", "--out", type=Path, help="override album.output from TOML")
    args = parser.parse_args()
    with args.config.open("rb") as file:
        cfg = tomllib.load(file)
    build(cfg, args.out or ROOT / cfg["album"]["output"])


if __name__ == "__main__":
    main()
