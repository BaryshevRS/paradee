"""Render What would your days look like in that job? with a contextual release."""

import json

import numpy as np
from onnx import TensorProto, helper, utils
import onnxruntime as ort
import soundfile as sf

from pause_branches import MODEL_DIR, WAVS, at_time, db, rms
from render import ACOUSTICS, HOP, SAMPLE_RATE, input_feed, predictor, prosody_graph, session


OUTPUT = WAVS / "what-would-your-days-look-like-in-that-job-falling.wav"
QUESTION = "wˌʌt wʊd jʊɹ dˈAz lˈʊk lˈIk ɪn ðˈæt ʤˈɑb?"
CONTEXT = QUESTION[:-1] + " tədˈA?"
VOWEL = (1.750, 1.9875)
B_RELEASE = (2.0125, 2.075)


def cosine_weight(position):
    return .5 - .5 * np.cos(np.pi * position.clip(0, 1))


def mix_weight(times):
    rise = (times - VOWEL[0]) / .0375
    fall = (VOWEL[1] - times) / .0375
    return cosine_weight(np.minimum(rise, fall)).astype(np.float32)


def main():
    config = json.loads((MODEL_DIR / "config.json").read_text())
    assert config["version"] == "1.3" and config["voices"][0] == "af_heart"
    vocab = config["vocab"]
    model = prosody_graph(MODEL_DIR / "paradee_int8.onnx", vocab)
    front = predictor(model)
    feed = input_feed(QUESTION, vocab, soften=False)
    *original, durations = front.run(None, {**feed, "indices": np.empty(0, np.int64),
                                            "frames": np.empty(0, np.float32)})
    vowel_token = CONTEXT.rindex("ɑ") + 1
    *context, donor_durations = front.run(
        None, {**input_feed(CONTEXT, vocab, soften=False),
               "indices": np.array([vowel_token], np.int64), "frames": np.array([6], np.float32)})
    assert donor_durations[vowel_token] == 6

    head = utils.Extractor(model).extract_model(ACOUSTICS, ["waveform"])
    rng, = [node for node in head.graph.node if node.op_type == "RandomNormalLike"]
    noise = rng.output[0]
    noise_info = helper.make_tensor_value_info(noise, TensorProto.FLOAT, [1, "samples"])
    model.graph.output.append(noise_info)
    ort.set_seed(42)
    reference, excitation = session(model).run(["waveform", noise], feed)
    head.graph.node.remove(rng)
    head.graph.input.append(noise_info)
    decoder = session(head)
    original_feed = dict(zip(ACOUSTICS, original, strict=True))
    check, = decoder.run(None, {**original_feed, noise: excitation})
    assert np.array_equal(check, reference)

    # Both takes share the same timings through the onset of job. Borrow
    # the voiced vowel and return to the native question before its /b/ release.
    assert np.array_equal(durations[:vowel_token - 1], donor_durations[:vowel_token - 1])
    times = np.arange(original[1].size) * HOP / SAMPLE_RATE
    weight = mix_weight(times)
    adjusted = [base + weight * (donor[..., :times.size] - base)
                for base, donor in zip(original, context, strict=True)]
    semitones = -3 * cosine_weight((times - 1.82) / .15) * weight
    adjusted[1] *= np.exp2(semitones / 12).astype(np.float32)
    new_feed = dict(zip(ACOUSTICS, adjusted, strict=True))
    rendered, = decoder.run(None, {**new_feed, noise: excitation})
    wave = rendered[0]
    center = at_time(1.800, 1.950, SAMPLE_RATE)
    gain = rms(reference[0, center]) / rms(wave[center])
    wave *= np.exp(np.log(gain) * mix_weight(np.arange(wave.size) / SAMPLE_RATE)).astype(np.float32)
    release = at_time(*B_RELEASE, SAMPLE_RATE)
    release_level_delta = db(rms(wave[release]) / rms(reference[0, release]))
    tail_level = p95_tail_level(wave)
    assert abs(release_level_delta) < 1 and tail_level < -65
    assert wave.size == reference.size == int(durations.sum()) * 2 * HOP
    assert np.isfinite(wave).all() and np.abs(wave).max() < 1

    sf.write(OUTPUT, wave, SAMPLE_RATE, subtype="PCM_16")
    info = sf.info(OUTPUT)
    assert (info.frames, info.samplerate, info.channels) == (wave.size, SAMPLE_RATE, 1)
    print(json.dumps({"seconds": info.duration, "vowel_gain_db": db(gain),
                      "b_release_level_delta_db": release_level_delta,
                      "trailing_pause_dbfs": tail_level}, indent=2))


def p95_tail_level(wave):
    start = round(2.0875 * SAMPLE_RATE)
    frames = wave[start:].reshape(-1, HOP).astype(np.float64)
    return db(np.percentile(np.sqrt(np.mean(frames ** 2, axis=1)), 95))


if __name__ == "__main__":
    main()
