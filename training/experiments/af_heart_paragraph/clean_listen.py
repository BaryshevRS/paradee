"""Descriptive listening and regression checks for the 1.3 C+ experiment.

Use the same inputs and excitation as the C / uniform comparison. Measure
whether the source bound changes the balance of harmonic and noise energy
in those three passages. Report 12.5 ms level changes on the previous 90
and 200 sets. Select the most affected full utterance for inspection only.
No new independent test set or formal statistical tests (m=0).
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import numpy as np
import onnx
from onnx import numpy_helper
import soundfile as sf

from clean_source import build, MODEL, OUTPUT, DEST
from decoder_benchmark import atlas, reserved, engine, feed, levels, CONFIG, STOCK, HOP
from decoder_listen import PASSAGES, PARAGRAPH, export
from goodbye_plunge import measures
from paradee import Paradee, SAMPLE_RATE
from paradee._pauses import pcm16
from paradee._smoothing import REFERENCE_SEED, smooth_releases
from uniform_decoder import build as uniform, SEED as UNIFORM_SEED


def harmonic_only(graph):
    """Diagnostic run with the shared random excitation set to zero."""
    model = onnx.load_model_from_string(graph)
    source, = [n for n in model.graph.node if n.op_type == "RandomNormalLike"]
    source.op_type = "Mul"
    del source.attribute[:]
    model.graph.initializer.append(numpy_helper.from_array(np.array(0., np.float32), "mute"))
    source.input.append("mute")
    return model.SerializeToString()


def frames(y, width):
    return np.lib.stride_tricks.sliding_window_view(y, width)[::HOP]


def coloration(takes, names=("C", "uniform", "C+")):
    # All selection uses the same reference C. Never use these windows to
    # alter the audio or to decide where the source correction runs.
    short, steady = [], []
    for y, f, _ in takes[0][1:]:
        short.append((np.minimum(f[1:], f[:-1]) > 90) &
                     (levels((frames(y, 600)**2).mean(axis=1)) > -40))
        local = np.lib.stride_tricks.sliding_window_view(f, 5)
        mid = np.median(local, axis=1)
        stable = (mid > 120) & (np.ptp(local, axis=1) < .08 * mid)
        steady.append((stable & (levels((frames(y, 1200)[:-1]**2).mean(axis=1)) > -40),
                       local.mean(axis=1)))
    hz = np.fft.rfftfreq(4800, 1 / SAMPLE_RATE)
    band = (hz >= 80) & (hz < 1000)
    result = {}
    for name, take in zip(names, takes, strict=True):
        energies, contrasts = [], []
        for (y, _, h), mask, (select, f) in zip(take[1:], short, steady, strict=True):
            pair = np.stack([frames(x, 600)[mask] for x in (h, y - h)])
            spectrum = abs(np.fft.rfft(pair * np.hanning(600)))**2
            energies.append(spectrum[..., 150:250].sum(axis=-1))  # 6–10 kHz
            audio = frames(y, 1200)[:-1][select] * np.hanning(1200)
            spec = abs(np.fft.rfft(audio, 4800)[:, band])**2
            order = hz[band] / f[select, None]
            dist = abs(order - order.round())
            contrasts.append(levels((spec * (dist < .18)).sum(axis=1))
                             - levels((spec * (dist > .32)).sum(axis=1)))
        high = np.concatenate(energies, axis=1)
        harm, noise = levels(high.mean(axis=1))
        if name == "C":
            original = harm, noise
        contrast = np.concatenate(contrasts)
        result[name] = dict(high_frames=high.shape[1], steady_frames=len(contrast),
                            harmonic_delta_db=round(float(harm - original[0]), 3),
                            noise_delta_db=round(float(noise - original[1]), 3),
                            noise_over_harmonics_db=round(float(noise - harm), 3),
                            low_contrast_db=round(float(np.median(contrast)), 3),
                            goodbye=measures(take[0][0]))
    return result


def render_passages(graphs):
    tts = Paradee(model_path=MODEL, config_path=MODEL.with_name("config.json"), smooth_releases=False)
    chunks = [list(tts._chunks(text)) for text in (PARAGRAPH["text"], *PASSAGES)]
    takes = []
    for graph, seed in graphs:
        full = engine(graph, seed)
        harmonic = engine(harmonic_only(graph), seed)
        take = []
        for parts in chunks:
            waves = []
            for phones in parts:
                inputs = feed(phones, tts.vocab)
                y, f, _, _ = full.run(None, inputs)
                h, = harmonic.run(["waveform"], inputs)
                assert np.isfinite(y).all() and np.max(abs(y)) < 1
                waves.append((y[0], f[0], h[0]))
            take.append(tuple(np.concatenate(v) for v in zip(*waves, strict=True)))
        takes.append(take)
    return takes


def listen(graphs):
    takes = render_passages(graphs)
    c, old, plus = takes
    for a, b, d in zip(c, old, plus, strict=True):
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[1], d[1])
        np.testing.assert_allclose(a[0] - a[2], d[0] - d[2], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(pcm16(c[0][0]), sf.read(DEST / "says-c.wav", dtype="int16")[0])
    gap = np.zeros(SAMPLE_RATE // 2, np.int16)
    previous = []
    for a, b in zip(c[1:], old[1:], strict=True):
        previous.extend([pcm16(a[0]), gap, pcm16(b[0]), gap])
    if (DEST / "uniform-new-ab.wav").is_file():
        np.testing.assert_array_equal(np.concatenate(previous[:-1]),
                                      sf.read(DEST / "uniform-new-ab.wav", dtype="int16")[0])
    export("c-plus-paragraph", pcm16(plus[0][0]))
    export("c-plus-passages", pcm16(np.concatenate([v[0] for v in plus[1:]])))
    start = round(13.2 * SAMPLE_RATE)
    export("c-plus-ending-ab", np.concatenate([pcm16(c[0][0][start:]), gap, pcm16(plus[0][0][start:])]))
    return coloration(takes)


def evaluate(items, graphs, pool, save_pair=False):
    a, b = [engine(graph, seed) for graph, seed in graphs]
    levels_db, differences, counts = [], [], []
    worst = None
    for row in items:
        inputs = feed(row["phonemes"], CONFIG["vocab"])
        futures = [pool.submit(g.run, None, inputs) for g in (a, b)]
        (c, *before), (trial, *after) = [f.result() for f in futures]
        for x, y in zip(before, after, strict=True):
            np.testing.assert_array_equal(x, y)
        assert c.shape == trial.shape and np.isfinite(trial).all() and np.max(abs(trial)) < 1
        power = np.stack([c, trial]).astype(float).reshape(2, -1, HOP)**2
        total = levels(power.mean(axis=(1, 2)))
        levels_db.append(total[1] - total[0])
        differences.append(levels(np.mean((trial - c).astype(float)**2)) - total[0])
        first, second = levels(power.mean(axis=-1))
        delta = np.where(first > -48, abs(second - first), 0.)
        counts.append(int((delta > 2).sum()))
        if worst is None or delta.max() > worst[0]:
            worst = (delta.max(), row["id"], int(delta.argmax()), c[0], trial[0])
    maximum, identifier, frame, original, changed = worst
    if save_pair:
        gap = np.zeros(SAMPLE_RATE // 2, np.int16)
        export("c-plus-largest-ab", np.concatenate([pcm16(original), gap, pcm16(changed)]))
    return dict(n=len(items), max_total_change_db=round(float(np.max(abs(np.array(levels_db)))), 5),
                median_difference_db_relative_to_C=round(float(np.median(differences)), 3),
                files_over_2_db=int(np.count_nonzero(counts)), frames_over_2_db=sum(counts),
                largest=dict(id=identifier, time_s=frame * HOP / SAMPLE_RATE,
                             delta_db=round(float(maximum), 3),
                             second_take_start_s=len(original) / SAMPLE_RATE + .5))


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    trial = build(STOCK)
    OUTPUT.write_bytes(trial)
    graphs = [(smooth_releases(STOCK), REFERENCE_SEED), (uniform(STOCK), UNIFORM_SEED),
              (trial, REFERENCE_SEED)]
    report = dict(descriptive_only=True, sha256=hashlib.sha256(trial).hexdigest(),
                  listening=listen(graphs))
    with ThreadPoolExecutor(2) as pool:
        report["atlas"] = evaluate(atlas(), graphs[::2], pool)
        report["heldout"] = evaluate(reserved(), graphs[::2], pool, save_pair=True)
    summary = json.dumps(report, indent=2)
    (DEST / "c-plus-check.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
