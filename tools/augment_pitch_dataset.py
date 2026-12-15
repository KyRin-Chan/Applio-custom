"""Create small offline pitch-shifted WAV variants for an RVC dataset."""

from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path

import numpy as np
import soundfile as sf


def _load_backend(name):
    if name == "stftpitchshift":
        from stftpitchshift import StftPitchShift

        return StftPitchShift
    if name == "parselmouth":
        import parselmouth

        return parselmouth
    if name == "pyworld":
        import pyworld

        return pyworld
    if name == "librosa":
        import librosa

        return librosa
    raise ValueError(f"Unknown pitch-shift backend: {name}")


def _shift_channel(audio, sample_rate, semitones, backend):
    factor = 2.0 ** (float(semitones) / 12.0)
    if backend == "stftpitchshift":
        StftPitchShift = _load_backend(backend)
        signal = np.asarray(audio, dtype=np.float32)
        framesize = 1024 if int(sample_rate) <= 24000 else 2048
        hopsize = framesize // 8
        pitcher = StftPitchShift(framesize, hopsize, int(sample_rate))
        shifted = pitcher.shiftpitch(
            signal,
            factors=factor,
            quefrency=0.001,
            normalization=True,
        )
        return np.asarray(shifted, dtype=np.float32)
    if backend == "parselmouth":
        pm = _load_backend(backend)
        sound = pm.Sound(np.asarray(audio, dtype=np.float64), sampling_frequency=sample_rate)
        manipulation = pm.praat.call(sound, "To Manipulation", 0.01, 60, 750)
        pitch_tier = pm.praat.call(manipulation, "Extract pitch tier")
        pm.praat.call(pitch_tier, "Multiply frequencies", sound.xmin, sound.xmax, factor)
        pm.praat.call([manipulation, pitch_tier], "Replace pitch tier")
        shifted = pm.praat.call(manipulation, "Get resynthesis (overlap-add)")
        return np.asarray(shifted.values[0], dtype=np.float32)
    if backend == "pyworld":
        world = _load_backend(backend)
        signal = np.asarray(audio, dtype=np.float64)
        frame_period = 5.0
        f0, times = world.harvest(signal, sample_rate, frame_period=frame_period)
        f0 = world.stonemask(signal, f0, times, sample_rate)
        spectrum = world.cheaptrick(signal, f0, times, sample_rate)
        aperiodicity = world.d4c(signal, f0, times, sample_rate)
        shifted = world.synthesize(f0 * factor, spectrum, aperiodicity, sample_rate, frame_period)
        return np.asarray(shifted, dtype=np.float32)
    librosa = _load_backend("librosa")
    try:
        shifted = librosa.effects.pitch_shift(
            y=np.asarray(audio, dtype=np.float32), sr=sample_rate, n_steps=float(semitones)
        )
    except TypeError:  # librosa < 0.10
        shifted = librosa.effects.pitch_shift(
            np.asarray(audio, dtype=np.float32), sample_rate, n_steps=float(semitones)
        )
    return np.asarray(shifted, dtype=np.float32)


def _resample(audio, source_sr, target_sr):
    if target_sr is None or int(target_sr) == int(source_sr):
        return audio, int(source_sr)
    if int(target_sr) <= 0:
        raise ValueError("target_sr must be a positive integer")
    from scipy.signal import resample_poly

    divisor = math.gcd(int(source_sr), int(target_sr))
    result = resample_poly(audio, int(target_sr) // divisor, int(source_sr) // divisor, axis=0)
    return np.asarray(result, dtype=np.float32), int(target_sr)


def augment_pitch_dataset(
    input_dir,
    output_dir,
    semitones=(-2.0, 2.0),
    backend="auto",
    copy_originals=True,
    target_sr=None,
    max_peak=0.98,
    allow_extreme=False,
):
    """Write pitch-shifted WAVs and return a summary dictionary."""
    input_dir = Path(input_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    if backend not in {"auto", "stftpitchshift", "parselmouth", "pyworld", "librosa"}:
        raise ValueError("backend must be auto, stftpitchshift, parselmouth, pyworld, or librosa")
    if not 0.0 < float(max_peak) <= 1.0:
        raise ValueError("max_peak must be in (0, 1]")
    shifts = tuple(float(shift) for shift in semitones)
    if not shifts:
        raise ValueError("At least one semitone shift is required")
    if not allow_extreme and any(shift != 0.0 and not -4.0 <= shift <= 4.0 for shift in shifts):
        raise ValueError("Pitch shifts must be between -4 and +4 semitones unless allow_extreme=True")

    excluded = output_dir == input_dir or input_dir in output_dir.parents
    wav_files = sorted(
        path for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".wav"
        and not (excluded and (path == output_dir or output_dir in path.parents))
    )
    stats = {"files_found": len(wav_files), "originals_copied": 0, "generated": 0, "skipped": 0, "backend": backend}
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates = [backend] if backend != "auto" else ["stftpitchshift", "parselmouth", "pyworld", "librosa"]
    available = {}
    if backend == "auto":
        for name in candidates:
            available[name] = importlib.util.find_spec(name) is not None
        if not any(available[name] for name in ("stftpitchshift", "parselmouth", "pyworld")):
            print("Pitch backend notice: stftpitchshift, parselmouth, and pyworld are unavailable; falling back to librosa.effects.pitch_shift (formants may not be preserved).")
        candidates = [name for name in candidates if available[name]]

    for source in wav_files:
        relative = source.relative_to(input_dir)
        destination_dir = output_dir / relative.parent
        try:
            audio, source_sr = sf.read(source, dtype="float32", always_2d=True)
            if audio.size == 0 or not np.isfinite(audio).all():
                stats["skipped"] += 1
                continue
            audio, sample_rate = _resample(audio, source_sr, target_sr)
        except Exception:
            stats["skipped"] += 1
            continue

        destination_dir.mkdir(parents=True, exist_ok=True)
        if copy_originals:
            original_path = destination_dir / source.name
            try:
                sf.write(original_path, audio, sample_rate, subtype="PCM_16")
                stats["originals_copied"] += 1
            except Exception:
                stats["skipped"] += 1

        for shift in shifts:
            if shift == 0.0:
                continue
            successful = False
            errors = []
            for name in candidates:
                try:
                    channel_outputs = [
                        _shift_channel(audio[:, channel], sample_rate, shift, name)
                        for channel in range(audio.shape[1])
                    ]
                    min_length = min(map(len, channel_outputs))
                    shifted_audio = np.stack([channel[:min_length] for channel in channel_outputs], axis=1)
                    if shifted_audio.size == 0 or not np.isfinite(shifted_audio).all():
                        raise ValueError("pitch backend returned empty or non-finite audio")
                    peak = float(np.max(np.abs(shifted_audio)))
                    if peak > max_peak:
                        shifted_audio *= float(max_peak) / peak
                    output_path = destination_dir / f"{source.stem}_ps{shift:+g}.wav"
                    sf.write(output_path, shifted_audio, sample_rate, subtype="PCM_16")
                    stats["generated"] += 1
                    stats["backend"] = name
                    successful = True
                    if backend == "auto" and name == "librosa" and errors and not stats.get("fallback_printed"):
                        print("Pitch backend notice: higher-quality pitch shifting failed; using librosa.effects.pitch_shift for remaining fallback outputs.")
                        stats["fallback_printed"] = True
                    break
                except Exception as error:
                    errors.append(error)
                    if backend != "auto":
                        raise RuntimeError(f"{name} pitch shifting failed for {source.name}: {error}") from error
            if not successful:
                stats["skipped"] += 1

    stats.pop("fallback_printed", None)
    print(
        "Pitch augmentation: "
        f"{stats['files_found']} files, {stats['originals_copied']} originals copied, "
        f"{stats['generated']} variants generated, {stats['skipped']} skipped."
    )
    return stats


def _parse_shifts(value):
    try:
        return tuple(float(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("semitones must be comma-separated numbers, e.g. -2,2") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--semitones", type=_parse_shifts, default=(-2.0, 2.0))
    parser.add_argument("--backend", choices=["auto", "stftpitchshift", "parselmouth", "pyworld", "librosa"], default="auto")
    parser.add_argument("--copy-originals", dest="copy_originals", action="store_true", default=True)
    parser.add_argument("--no-copy-originals", dest="copy_originals", action="store_false")
    parser.add_argument("--target-sr", type=int)
    parser.add_argument("--max-peak", type=float, default=0.98)
    parser.add_argument("--allow-extreme", action="store_true")
    args = parser.parse_args(argv)
    augment_pitch_dataset(
        args.input_dir, args.output_dir, semitones=args.semitones, backend=args.backend,
        copy_originals=args.copy_originals, target_sr=args.target_sr,
        max_peak=args.max_peak, allow_extreme=args.allow_extreme,
    )


if __name__ == "__main__":
    main()
