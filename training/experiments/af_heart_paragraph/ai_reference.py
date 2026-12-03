"""Use the evolving vowel from the clean AI in job3 as a Paradee 1.3 decoder reference."""

import numpy as np

from ai_release import energy_envelope
from render import ACOUSTICS, HOP, SAMPLE_RATE


FRAME = HOP / SAMPLE_RATE
# Landmarks in the af_heart job3 control, ending before the /t/ in "tech".
DONOR_TIMES = (.850, .880, .965, 1.050, 1.069)


def rise(position):
    return .5 - .5 * np.cos(np.pi * np.clip(position, 0, 1))


def blend_window(time, start, full, release, end):
    return rise(np.minimum((time - start) / (full - start), (end - time) / (end - release)))


def interpolate_frames(values, positions):
    left = np.floor(positions).astype(int).clip(0, values.shape[-1] - 2)
    fraction = (positions - left).clip(0, 1).astype(np.float32)
    return values[..., left] * (1 - fraction) + values[..., left + 1] * fraction


def restore_falling_pitch(wave, pitch, start, close, frame_times, sample_offset):
    """Keep the original early fall and extend its voiced part through the offglide."""
    import parselmouth
    from parselmouth.praat import call

    ordinary = pitch[(pitch > 100) & (pitch < 400)]
    if not ordinary.size:
        return None
    end_hz = np.percentile(ordinary, 10)
    join = start + FRAME
    first = round(join / FRAME)
    crossing = np.flatnonzero(pitch[first:] < end_hz)
    if not crossing.size or crossing[0] == 0:
        return None
    last = first + crossing[0]
    original_end = np.interp(end_hz, pitch[[last, last - 1]], frame_times[[last, last - 1]])

    sound = parselmouth.Sound(wave.astype(np.float64), SAMPLE_RATE)
    local = np.arange(0, sound.duration - .001, .005)
    time = local + sample_offset / SAMPLE_RATE
    tracked = sound.to_pitch_ac(time_step=.005, pitch_floor=65, pitch_ceiling=400)
    freq = tracked.selected_array["frequency"]
    voiced = freq > 0
    if voiced.sum() < 3:
        return None
    measured = np.interp(local, tracked.xs()[voiced], freq[voiced])
    mapped = np.interp(time, [0, join, close + .010, close + .120],
                       [0, join, original_end, original_end + FRAME])
    native = np.interp(mapped, frame_times, pitch)
    target = measured + rise((time - start + FRAME) / .020) * (native - measured)

    # TD-PSOLA places successive measured voice pulses at the new pitch marks.
    # The duration tier and the spectral evolution of the vowel are retained.
    manipulation = call(sound, "To Manipulation", .005, 65, 400)
    tier = call("Create PitchTier", "terminal_AI", 0, sound.duration)
    for when, hz in zip(local, target, strict=True):
        if hz > 50:
            call(tier, "Add point", float(when), float(hz))
    call([tier, manipulation], "Replace pitch tier")
    return call(manipulation, "Get resynthesis (overlap-add)").values[0]


def render_reference_ai(original, donor, decoder, noise_name, excitation, reference, output, fall, pause):
    _, peak, _ = fall
    start, close = (peak + 2) * FRAME, (pause - 2) * FRAME
    if close - start < .125:
        return None
    # Map the open nucleus between the end of /eɪ/ and the closure of /aɪ/.
    nucleus = start + .4 * (close - start)
    time = np.arange(original[1].size) * FRAME
    source = np.interp(time, [start - .020, start, nucleus, close, close + .025], DONOR_TIMES)
    weight = blend_window(time, start, start + .035, close + .008, close + .040).astype(np.float32)
    inputs = {name: dry + weight * (interpolate_frames(control, source / FRAME) - dry)
              for name, dry, control in zip(ACOUSTICS, original, donor, strict=True)}
    decoded, = decoder.run(None, {**inputs, noise_name: excitation})
    region = slice(max(0, round((start - .100) * SAMPLE_RATE)),
                   min(output.size, round((close + .150) * SAMPLE_RATE)))
    voice = restore_falling_pitch(decoded[0, region], original[1][0], start, close, time, region.start)
    if voice is None:
        return None

    samples = np.arange(region.start, region.stop) / SAMPLE_RATE
    mix = blend_window(samples, start - .005, start + .012, close + .030, close + .070)
    raw = reference[region].astype(np.float64)
    candidate = raw + mix * (voice - raw)
    gain = (energy_envelope(raw, .030) + .0001) / (energy_envelope(candidate, .030) + .0001)
    candidate *= 1 + mix * (gain.clip(.06, 6.) - 1)
    changed = mix > 0
    if not np.isfinite(candidate).all() or np.abs(candidate).max() >= 1:
        return None
    np.copyto(output[region], candidate, where=changed, casting="unsafe")
    return [start, close]
