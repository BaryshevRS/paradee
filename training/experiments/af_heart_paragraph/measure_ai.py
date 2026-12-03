"""Measure the vowels and the release of AI in time-aligned job2/job3 WAVs."""

import argparse
import json
from pathlib import Path

import numpy as np
import parselmouth
import soundfile as sf


ROOT = Path(__file__).resolve().parents[3]
RATE = 24000
PARTS = ("first_vowel", "open_vowel", "closing_glide")
CASES = {
    "job2": ((5.175, 5.235), (5.3275, 5.3775), (5.4375, 5.4875)),
    "job3": ((5.650, 5.710), (5.8025, 5.8525), (5.9250, 5.9750)),
}
CLEAN = ((.805, .865), (.945, .980), (1.025, 1.060))


def load_pcm(path):
    with sf.SoundFile(path) as wav:
        if (wav.samplerate, wav.channels, wav.subtype) != (RATE, 1, "PCM_16"):
            raise ValueError(f"{path} must be 24 kHz mono PCM16")
        return wav.read(dtype="int16")


def level(wave):
    return 10 * np.log10(max(np.mean(wave ** 2), 1e-14))


def median_or_none(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return round(float(np.median(finite)), 2) if finite.size else None


def frames(pcm, windows):
    wave = pcm.astype(np.float64) / 32768
    sound = parselmouth.Sound(wave, RATE)
    formant = sound.to_formant_burg(time_step=.005, maximum_formant=5500)
    pitch = sound.to_pitch_ac(time_step=.005, pitch_floor=60, pitch_ceiling=400)
    hnr = sound.to_harmonicity_cc(time_step=.005, minimum_pitch=65, silence_threshold=.01, periods_per_window=1.)
    # One common grid for level, formants and pitch. The HNR medians below use
    # Praat's own frame centres and omit its undefined frames.
    sample = np.arange(round((windows[0][0] - .020) * RATE), round((windows[-1][1] + .045) * RATE), 120)
    time = sample / RATE
    offset = round(.010 * RATE)
    dbfs = np.array([level(wave[i - offset:i + offset]) for i in sample])
    formants = [np.array([formant.get_value_at_time(k, t) for t in time]) for k in (1, 2)]
    nearest = np.rint((time - pitch.x1) / pitch.dx).astype(int).clip(0, pitch.nx - 1)
    f0 = pitch.selected_array["frequency"][nearest]
    return {"sample": sample, "level": dbfs, "f1": formants[0], "f2": formants[1], "f0": f0,
            "strength": pitch.selected_array["strength"][nearest],
            "hnr_sample": np.rint(hnr.xs() * RATE).astype(int), "hnr": hnr.values[0]}


def in_window(samples, start, end):
    return (samples >= round(start * RATE)) & (samples < round(end * RATE))


def describe(pcm, track, windows, ref_peak_db):
    report = {}
    for label, (a, b) in zip(PARTS, windows, strict=True):
        use = in_window(track["sample"], a, b)
        periodic = use & (track["f0"] > 0) & (track["strength"] >= .75)
        use_hnr = in_window(track["hnr_sample"], a, b) & (track["hnr"] != -200)
        report[label] = {
            "interval_s": [a, b],
            "rms_dbfs": round(float(level(pcm[round(a * RATE):round(b * RATE)].astype(float) / 32768)), 2),
            "f1_hz": median_or_none(track["f1"][use]), "f2_hz": median_or_none(track["f2"][use]),
            "voiced_f1_hz": median_or_none(track["f1"][periodic]),
            "voiced_f2_hz": median_or_none(track["f2"][periodic]),
            "pitch_hz_on_reliable_frames": median_or_none(track["f0"][periodic]),
            "reliable_pitch_frames": int(periodic.sum()), "frames": int(use.sum()),
            "hnr_db": median_or_none(track["hnr"][use_hnr]),
            "level_support_ms": {f"peak_minus_{margin}_db":
                                 5 * int(np.sum(use & (track["level"] >= ref_peak_db - margin)))
                                 for margin in (15, 18, 21)},
        }
    return report


def compare(reference, candidate, case):
    windows = CASES[case]
    if reference.shape != candidate.shape:
        raise ValueError("the candidate must preserve the duration of the entire reference utterance")
    source, result = frames(reference, windows), frames(candidate, windows)
    whole_word = in_window(source["sample"], windows[0][0], windows[-1][1])
    peak = float(source["level"][whole_word].max())
    changed = np.flatnonzero(reference != candidate)
    # A pitch displacement is interpretable only where both tracks are strong.
    reliable = whole_word & (source["strength"] >= .75) & (source["f0"] > 0)
    paired = reliable & (result["strength"] >= .75) & (result["f0"] > 0)
    cents = np.abs(1200 * np.log2(result["f0"][paired] / source["f0"][paired]))
    first = slice(round(windows[0][0] * RATE), round(windows[0][1] * RATE))
    return {"seconds": reference.size / RATE, "word_peak_dbfs": round(peak, 2),
            "changed_samples_s": (changed[[0, -1]] / RATE).tolist() if changed.size else [],
            "reference": describe(reference, source, windows, peak),
            "candidate": describe(candidate, result, windows, peak),
            "first_vowel_pcm_equal": np.array_equal(reference[first], candidate[first]),
            "reference_reliable_pitch_frames": int(reliable.sum()),
            "matching_pitch_frame_count": int(paired.sum()),
            "matching_pitch_p90_abs_error_cents": round(float(np.percentile(cents, 90)), 2) if cents.size else None}


def checks(report, clean):
    """Local regression criteria for these two recordings and this control voice."""
    ref, new = report["reference"]["closing_glide"], report["candidate"]["closing_glide"]
    opened, clean_open, clean_end = report["candidate"]["open_vowel"], clean["open_vowel"], clean["closing_glide"]
    formants = ("voiced_f1_hz", "voiced_f2_hz")
    voiced = all(part[k] is not None for part in (opened, new) for k in formants)
    reference_f1_drop = clean_open["voiced_f1_hz"] - clean_end["voiced_f1_hz"]
    reference_f2_rise = clean_end["voiced_f2_hz"] - clean_open["voiced_f2_hz"]
    pitch_error = report["matching_pitch_p90_abs_error_cents"]
    return {
        "first_vowel_unchanged": report["first_vowel_pcm_equal"],
        "closing_level_within_3_db": abs(new["rms_dbfs"] - ref["rms_dbfs"]) <= 3,
        "closing_support_shortened_by_at_most_10_ms": (
            new["level_support_ms"]["peak_minus_18_db"] >= ref["level_support_ms"]["peak_minus_18_db"] - 10),
        "closing_pitch_reliable_on_half_of_frames": new["reliable_pitch_frames"] * 2 >= new["frames"],
        "preserves_native_reliable_pitch": (pitch_error is not None and pitch_error <= 100
                                           and report["matching_pitch_frame_count"] >= .8 * report["reference_reliable_pitch_frames"]),
        "voiced_formants_make_at_least_half_the_clean_glide": (
            voiced and opened["voiced_f1_hz"] - new["voiced_f1_hz"] >= .5 * reference_f1_drop
            and new["voiced_f2_hz"] - opened["voiced_f2_hz"] >= .5 * reference_f2_rise),
        "open_and_closing_hnr_within_6_db_of_clean_or_higher": all(
            part["hnr_db"] is not None and part["hnr_db"] >= control["hnr_db"] - 6
            for part, control in ((opened, clean_open), (new, clean_end))),
    }


def plot(path, records, windows):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 7.4), sharex=True, constrained_layout=True)
    for index, (name, pcm) in enumerate(records):
        track = frames(pcm, windows)
        t = track["sample"] / RATE
        width = 3.8 if index == 0 else 1.7
        line, = axes[0].plot(t, track["level"], label=name, linewidth=width)
        for ax, column in zip(axes[1:], ("f1", "f2"), strict=True):
            # Do not draw confident-looking vowel tracks in weak noise.
            valid = (track["strength"] >= .75) & (track["f0"] > 0)
            ax.plot(t, np.where(valid, track[column], np.nan), color=line.get_color(), linewidth=width)
    for ax, ylabel in zip(axes, ("Уровень, дБFS", "F1, Гц", "F2, Гц"), strict=True):
        ax.set_ylabel(ylabel)
        ax.axvspan(*windows[-1], color="0.5", alpha=.13)
        ax.grid(axis="y", alpha=.24)
    axes[0].legend(loc="lower left", frameon=False, ncol=3, fontsize=9)
    axes[-1].set_xlabel("Время от начала фразы, с")
    fig.suptitle("Финальное AI. Серым выделен переход к «й»")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="job3")
    parser.add_argument("candidate", nargs="+", type=Path)
    parser.add_argument("--plot", type=Path, help="optionally save the level and formant tracks with matplotlib")
    parser.add_argument("--check", action="store_true", help="exit 1 for a failed local regression criterion")
    args = parser.parse_args()
    original = load_pcm(ROOT / f"{args.case}.wav")
    clean_pcm = original if args.case == "job3" else load_pcm(ROOT / "job3.wav")
    clean_track = frames(clean_pcm, CLEAN)
    mask = in_window(clean_track["sample"], CLEAN[0][0], CLEAN[-1][1])
    clean = describe(clean_pcm, clean_track, CLEAN, float(clean_track["level"][mask].max()))
    tracks = [("Исходник", original)]
    report = {}
    failures = False
    for path in args.candidate:
        candidate = load_pcm(path)
        item = compare(original, candidate, args.case)
        item["checks"] = checks(item, clean)
        failures |= not all(item["checks"].values())
        report[str(path)] = item
        titles = {f"{args.case}-ai-periodic": "Предыдущая правка", f"{args.case}-ai-glide": "Новая правка"}
        tracks.append((titles.get(path.stem, path.stem), candidate))
    report["clean_AI_before_tech"] = clean
    if args.plot:
        plot(args.plot, tracks, CASES[args.case])
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.check and failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
