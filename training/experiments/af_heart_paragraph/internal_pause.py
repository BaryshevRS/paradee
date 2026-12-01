"""One continuous reading of the paragraph, stopped inside the comma after goodbye."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

from render import HERE, SAMPLE_RATE, TRAINING, input_feed, prosody_graph, session


def render_to_pause(model_dir):
    vocab = json.loads((model_dir / "config.json").read_text())["vocab"]
    paragraph = json.loads((HERE / "input.json").read_text())["phonemes"]
    assert paragraph.endswith("ɡˌʊdbˈI.”")
    prefix = paragraph.removesuffix(".”")
    # G2P of the original text with “, pause for a moment, and walk away.” inside the quote.
    phonemes = prefix + ", pˈɔz fɔɹ ɐ mˈOmᵊnt, ænd wˈɔk əwˈA.”"
    graph = prosody_graph(model_dir / "paradee_int8.onnx", vocab)
    ort.set_seed(42)
    audio, durations = session(graph).run(None, input_feed(phonemes, vocab, soften=True))
    wave = audio[0]
    # The leading pad token precedes the first phoneme. Search only within
    # the predicted comma, then validate a 40-ms quiet window against the audio.
    comma_token = 1 + len(prefix)
    bounds = np.r_[0, np.cumsum(durations.astype(int))] * 600
    left, right = bounds[comma_token:comma_token + 2]
    half_window = round(.020 * SAMPLE_RATE)
    centers = np.arange(left + half_window, right - half_window + 1, 24)
    levels = [np.mean(wave[c-half_window:c+half_window]**2) for c in centers]
    best = centers[np.argmin(levels)]
    assert min(levels) < 10**(-60/10)
    # End at the sample nearest zero within 2 ms of the chosen center.
    cut = best - 48 + np.argmin(np.abs(wave[best-48:best+49]))
    assert abs(wave[cut-1]) < .001 and np.abs(wave).max() < 1
    print(f"Cut at {cut/SAMPLE_RATE:.3f} s, pause RMS {10*np.log10(min(levels)):.1f} dBFS")
    return wave[:cut]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=TRAINING / "hf/paradee-1.3")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, render_to_pause(args.model_dir), SAMPLE_RATE, subtype="PCM_16")
