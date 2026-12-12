"""Compare two in-graph changes at the vowel-to-fricative transition in Paradee 1.3."""
import csv
import json

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf

from frame_modulation import DEST, modulation
from harmonic_sidebands import PHASE, measure, speech_band
from paradee import Paradee, SAMPLE_RATE
from paradee._pauses import pcm16
from paradee._smoothing import (
    PITCH, REFERENCE_SEED, _extend_transitions, _smooth_fades, smooth_releases,
)
from paradee.tts import DURATIONS, _with_output
from pause_branches import HERE, MODEL_DIR, db, rms


def comparison_graphs(source):
    """Build A and B in stages, then exercise the production builder for C."""
    model = onnx.load_model_from_string(source)
    _smooth_fades(model.graph)
    base = model.SerializeToString()
    _extend_transitions(model.graph)
    graphs = [(base, 18), (model.SerializeToString(), REFERENCE_SEED),
              (smooth_releases(source), REFERENCE_SEED)]
    for graph, _ in graphs:
        onnx.checker.check_model(graph, full_check=True)
    return graphs


def session(model, seed):
    ort.set_seed(seed)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(model, options, providers=['CPUExecutionProvider'])


def feed(phones, vocab):
    return {'input_ids': np.array([[0, *[vocab[c] for c in phones if c in vocab], 0]], np.int64),
            'speed': np.ones(1, np.float32), 'voice': np.zeros(1, np.int64)}


def render(model, seed, inputs):
    # Check that diagnostic outputs do not change the take being compared.
    audio, = session(model, seed).run(None, inputs)
    for name in (DURATIONS, PITCH, PHASE, '/head/RandomNormalLike_output_0'):
        model = _with_output(model, name)
    check, *controls = session(model, seed).run(None, inputs)
    np.testing.assert_array_equal(check, audio)
    return audio[0], controls


def sample(t):
    return round(t * SAMPLE_RATE)


def write(name, audio):
    path = DEST / ('says-' + name + '.wav')
    sf.write(path, audio, SAMPLE_RATE, subtype='PCM_16')
    saved, rate = sf.read(path, dtype='int16')
    assert rate == SAMPLE_RATE and np.array_equal(audio, saved)


def compare(waves, phase):
    # These times select listening excerpts and measurements only.
    filtered = speech_band(np.column_stack(waves))
    report, clips = [], []
    gap = np.zeros(sample(.45), np.int16)
    position = 0
    for start, end, vowel, transition in [(2.85, 4.65, 4.025, 4.2), (5.8, 8.0, 7.4625, 7.625)]:
        t = np.arange(sample(vowel), sample(vowel + .075))
        levels, _ = measure(phase[t], t / SAMPLE_RATE, filtered[t])
        for name, audio, sideband in zip('ABC', waves, levels[80][:-2], strict=True):
            clip = pcm16(audio[sample(start):sample(end)])
            report.append(dict(take=name, start_s=round(position / SAMPLE_RATE, 3),
                               transition_s=transition, vowel_rms=db(rms(audio[t])),
                               vowel_sideband_80_db=sideband,
                               modulation_40=round(float(modulation(audio, sample(transition))), 3),
                               consonant_rms=db(rms(audio[sample(transition):sample(transition + .1)]))))
            clips.extend((clip, gap))
            position += len(clip) + len(gap)
    write('abc', np.concatenate(clips[:-1]))
    return report


def check_atlas(graphs, tts):
    engines = [session(model, seed) for model, seed in graphs]
    count = 0
    with (HERE / 'ending_ratings.csv').open() as sentences:
        for row in csv.DictReader(sentences):
            inputs = feed(tts.phonemize(row['sentence']), tts.vocab)
            a, b, c = [engine.run(None, inputs)[0] for engine in engines]
            assert a.size == int(row['end_sample']) - int(row['start_sample'])
            assert np.array_equal(a, b) and np.array_equal(a, c), row['word']
            count += 1
    return count


def check_context(graph, tts, paragraph):
    """Compare voicing of the two consonants with and without the following commas."""
    model, seed = graph
    for key in (PITCH, DURATIONS, 'release/mix', 'transition/mix'):
        model = _with_output(model, key)
    engine = session(model, seed)
    results = {}
    for label, text in [('original', paragraph), ('no_comma', paragraph.replace('says,', 'says'))]:
        phones = tts.phonemize(text)
        assert phones.count('sˈɛz') == 2
        _, pitch, duration, prev, trial = engine.run(None, feed(phones, tts.vocab))
        # Use the aligned z token for this comparison only. Its predicted
        # boundaries can lag the actual sound, especially before a pause.
        edges = 2 * np.r_[0, np.cumsum(duration.ravel().astype(int))]
        results[label] = []
        for i in range(len(phones)):
            if phones.startswith('sˈɛz', i):
                last = slice(edges[i + 4], edges[i + 5])
                word = slice(edges[i + 1], edges[i + 5])
                results[label].append(dict(z_median_hz=round(float(np.median(pitch.ravel()[last])), 1),
                                           extended_frames=int(np.sum((trial > prev).ravel()[word]))))
    return results


def main():
    source = MODEL_DIR / 'paradee_int8.onnx'
    config = MODEL_DIR / 'config.json'
    assert json.loads(config.read_text())['version'] == '1.3'
    tts = Paradee(model_path=source, config_path=config, smooth_releases=False)
    paragraph = json.loads((HERE / 'input.json').read_text())
    phones = tts.phonemize(paragraph['text'])
    assert phones == paragraph['phonemes'] and phones.count('sˈɛz') == 2
    inputs = feed(phones, tts.vocab)
    graphs = comparison_graphs(source.read_bytes())
    reference, controls = render(*graphs[0], inputs)
    accepted, rate = sf.read(DEST / 'inline-v2.wav', dtype='int16')
    assert rate == SAMPLE_RATE and np.array_equal(pcm16(reference), accepted)
    outside = np.ones(reference.size, bool)
    for a, b in [(3.9, 4.4), (7.35, 7.825)]:
        outside[sample(a):sample(b)] = False
    waves = [reference]
    for name, graph in zip(('b', 'c'), graphs[1:], strict=True):
        trial, diagnostics = render(*graph, inputs)
        for x, y in zip(controls, diagnostics, strict=True):
            np.testing.assert_array_equal(x, y)
        assert np.isfinite(trial).all() and np.max(np.abs(trial)) < 1
        np.testing.assert_array_equal(trial[outside], reference[outside])
        if name == 'c':
            approved, rate = sf.read(DEST / 'says-c.wav', dtype='int16')
            assert rate == SAMPLE_RATE
            np.testing.assert_array_equal(pcm16(trial), approved)
        else:
            write(name, pcm16(trial))
        waves.append(trial)
    report = dict(takes=compare(waves, controls[2][0]),
                  context=check_context(graphs[1], tts, paragraph['text']),
                  unchanged_control_sentences=check_atlas(graphs, tts))
    output = json.dumps(report, indent=2)
    (DEST / 'says-report.json').write_text(output + '\n')
    print(output)


if __name__ == '__main__':
    main()
