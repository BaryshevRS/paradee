"""Replay only the harmonic oscillator on the F0 gate's sample grid (1.3 INT8)."""
import json

import numpy as np
import soundfile as sf

from harmonic_sidebands import PHASE, SOURCE
from pause_branches import F0, WINDOWS, at_time, db, pcm, rms
from rated_pause_sentence import TEXT
from remaining_releases import Trace
from render import ACOUSTICS, HERE, HOP, SAMPLE_RATE as SR, TRAINING, session


OUT = TRAINING / "out/pause-check"
PARAGRAPH = {name: times for name, times in WINDOWS.items() if name != "Emma (in speech)"}
ABOUT = {"about": (4.575, 4.675)}


def align(phase, pitch, start, stop):
    # Anchor at the first sample. Keep the graph's integer wrap positions
    # because the stored angular rates are rounded to half precision.
    original = phase[start:stop].astype(float)
    unwrapped = np.unwrap(original, period=1.)
    hz = np.repeat(pitch[start//HOP:stop//HOP], HOP).astype(float)
    integral = original[0] + np.r_[0., np.cumsum(hz[:-1])] / SR
    phase[start:stop] = integral + np.rint(original-unwrapped)
    # Within each frame, measure the mean oscillator rate on each half.
    def errors(cycles):
        half = cycles.reshape(-1, HOP//2)
        rates = np.mean(np.diff(half, axis=1), axis=1)*SR
        return round(float(np.max(abs(rates-hz[::HOP//2]))), 3)
    return [errors(unwrapped), errors(np.unwrap(phase[start:stop].astype(float), period=1.))]


def compare(name, text, windows):
    trace = Trace()
    _, stock, ref, harmonic = trace.utterance(text)
    pitch = ref[F0][0]
    changed = ref[PHASE].copy()
    allowed = np.zeros(stock.size, bool)
    report = {}
    for word, (a, b) in windows.items():
        start = round(a*SR)
        # Return to the native phase only with the harmonic source already off.
        end = round(b*SR/HOP)
        end += int(np.flatnonzero(pitch[end:] <= 10)[0])
        stop = end*HOP
        assert start % HOP == 0 and np.all(pitch[start//HOP:end] > 10)
        assert end*HOP <= round((b+.15)*SR)
        err = align(changed[0], pitch, start, stop)
        assert err[1] < .01
        # Each changed sample enters a centered 600-point STFT and inverse.
        allowed[start-2*HOP:stop+2*HOP] = True
        report[word] = dict(source_s=[a, stop/SR], max_half_frame_error_hz=err)

    # Inject only the sum of gated sines. The pulsed noise also reads phase,
    # so replacing the shared phase in the full head would change the noise.
    source = session(trace.cut([*ACOUSTICS, PHASE], [SOURCE]))
    head = session(trace.cut([*ACOUSTICS, trace.noise, SOURCE], ["waveform"]))
    acoustic = {k: ref[k] for k in ACOUSTICS}
    def replay(phase, noise):
        bank, = source.run(None, {**acoustic, PHASE: phase})
        return head.run(None, {**acoustic, trace.noise: noise, SOURCE: bank})[0][0]

    noise = ref[trace.noise]
    baseline = replay(ref[PHASE], noise)
    assert np.array_equal(baseline, ref["waveform"][0])
    trial = replay(changed, noise)
    new_harmonic = replay(changed, np.zeros_like(noise))
    delta = trial.astype(float) - baseline
    assert np.max(abs(delta - (new_harmonic.astype(float)-harmonic))) < 2e-6
    assert not delta[~allowed].any()
    # Preserve the public API samples, including small tracing roundoff.
    aligned = stock.astype(float) + delta
    for word, (a, b) in windows.items():
        region = at_time(a, b, SR)
        local = slice(region.start-2*HOP, round(report[word]["source_s"][1]*SR)+2*HOP)
        diffs = np.flatnonzero(pcm(stock[local]) != pcm(aligned[local])) + local.start
        report[word].update(changed_s=(diffs[[0,-1]]/SR).tolist(), measured_s=[a,b],
                            rms_dbfs=[db(rms(x[region])) for x in (stock, aligned)],
                            delta_dbfs=db(rms(delta[region])))
    # Check that a different integration anchor does not simply move one
    # strong pulse into or out of a particular measurement frame.
    target, t = ("about", 4.65) if "about" in windows else ("goodbye", 15.3)
    if target == "about":
        assert np.array_equal(stock[round(4.7375*SR):], aligned[round(4.7375*SR):])
    else:
        late = at_time(15.3375, 15.45, SR)
        report[target]["late_dbfs"] = [db(rms(x[late])) for x in (stock, aligned)]
    def levels(x):
        i = round(t*SR)
        return [db(rms(frame)) for frame in x[i:i+3*HOP].reshape(3, HOP)]
    probes = {"stock": levels(stock), "0": levels(aligned)}
    left, right = [round(s*SR) for s in report[target]["source_s"]]
    for offset in (-2, -1, 1, 2):
        phase = ref[PHASE].copy()
        align(phase[0], pitch, left+offset*HOP, right)
        probes[str(offset)] = levels(stock.astype(float) + (replay(phase, noise)-baseline))
    report[target].update(probe_start_s=t, frame_dbfs_by_anchor_offset=probes)
    gap = np.zeros(round(.6*SR), np.int16)
    pair = np.concatenate([pcm(stock), gap, pcm(aligned)])
    path = OUT / f"oscillator-{name}-ab.wav"
    sf.write(path, pair, SR, subtype="PCM_16")
    saved, rate = sf.read(path, dtype="int16")
    assert rate == SR and np.array_equal(pair, saved)
    return dict(second_s=(stock.size+gap.size)/SR, windows=report)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    paragraph = json.loads((HERE/"input.json").read_text())["text"]
    result = {"paragraph": compare("paragraph", paragraph, PARAGRAPH),
              "about": compare("about", TEXT, ABOUT)}
    print(json.dumps(result, indent=2))
