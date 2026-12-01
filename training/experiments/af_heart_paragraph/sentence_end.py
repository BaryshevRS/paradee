"""Render the final /baɪ/ of the full paragraph using a sentence-final pronunciation."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from render import (
    ACOUSTICS, GAIN, HERE, HOP, SAMPLE_RATE, TRAINING, WORD_START, input_feed,
    predictor, prepare, prosody_graph,
)


def sentence_end(model_dir):
    vocab = json.loads((model_dir / "config.json").read_text())["vocab"]
    model = prosody_graph(model_dir / "paradee_int8.onnx", vocab)
    front = predictor(model)
    inputs = json.loads((HERE / "input.json").read_text())
    head, feeds, _ = prepare(model, inputs, vocab)

    # Read the last three words through the original period, without a duration
    # override. The donor supplies both the stop release and all frames to EOS.
    clause = inputs["phonemes"].rsplit(", ", 1)[1].removesuffix("”")
    assert clause == "ðˈɛn sˈA ɡˌʊdbˈI."
    donor = front.run(None, {**input_feed(clause, vocab, soften=False),
                             "indices": np.array([], np.int64), "frames": np.array([], np.float32)})
    # Quiet closures immediately before /b/, measured on both waveforms.
    start = round(15.100 * SAMPLE_RATE / HOP)
    donor_start = round(0.975 * SAMPLE_RATE / HOP)
    for name, source in zip(ACOUSTICS, donor[:2]):
        original = feeds[name]
        tail = source[..., donor_start:].copy()
        mix = np.array([0, .5, 1], np.float32)
        tail[..., :3] = original[..., start:start + 3] * (1 - mix) + tail[..., :3] * mix
        feeds[name] = np.concatenate((original[..., :start], tail), axis=-1)

    noise_name, = set(feeds).difference(ACOUSTICS)
    samples = feeds[ACOUSTICS[1]].shape[-1] * HOP
    noise = feeds[noise_name]
    if samples > noise.size:
        extra = np.random.default_rng(42).standard_normal((1, samples - noise.size), dtype=np.float32)
        noise = np.concatenate((noise, extra), axis=-1)
    feeds[noise_name] = noise[:, :samples]
    waveform = head.run(None, feeds)[0][0]
    # The archived level match predates /b/. Gain stays constant throughout /baɪ/.
    word = WORD_START * HOP
    waveform[word:word + 600] *= np.linspace(1, GAIN, 600)
    waveform[word + 600:] *= GAIN
    assert waveform.size == samples and np.isfinite(waveform).all() and np.abs(waveform).max() < 1
    return waveform


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=TRAINING / "hf/paradee-1.3")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, sentence_end(args.model_dir), SAMPLE_RATE, subtype="PCM_16")
