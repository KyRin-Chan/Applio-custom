import importlib.util
import shutil
import sys
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
TEST_TEMP_ROOT = ROOT / "tests" / ".stage3_pitch_test"
TEST_TEMP_ROOT.mkdir(exist_ok=True)


def tearDownModule():
    shutil.rmtree(TEST_TEMP_ROOT, ignore_errors=True)


sys.path.insert(0, str(ROOT))
from rvc.train.data_utils import DistributedBucketSampler

spec = importlib.util.spec_from_file_location(
    "augment_pitch_dataset", ROOT / "tools" / "augment_pitch_dataset.py"
)
augment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(augment)


class PitchBalanceSamplerTests(unittest.TestCase):
    def test_pitch_balance_increases_high_pitch_sampling_and_preserves_size(self):
        with self.subTest("temporary F0 feature files"):
            temp_dir = TEST_TEMP_ROOT / "sampler"
            temp_dir.mkdir(exist_ok=True)
            rows = []
            for index in range(44):
                f0_path = Path(temp_dir) / f"pitch_{index}.npy"
                value = 220.0 if index < 40 else 660.0
                np.save(f0_path, np.full(20, value, dtype=np.float32))
                rows.append(["unused.wav", "text", "unused.npy", str(f0_path), "0"])

            class Dataset:
                lengths = [20] * 44
                audiopaths_and_text = rows

                def __len__(self):
                    return len(self.lengths)

            outputs = []
            for strength in (0.0, 0.8):
                sampler = DistributedBucketSampler(
                    Dataset(), batch_size=4, boundaries=[0, 100],
                    num_replicas=1, rank=0, shuffle=True,
                    pitch_balance_strength=strength,
                )
                sampler.set_epoch(17)
                batches = list(sampler)
                self.assertEqual(len(batches) * sampler.batch_size, sampler.num_samples)
                outputs.append([sample for batch in batches for sample in batch])

            baseline_high = sum(index >= 40 for index in outputs[0]) / len(outputs[0])
            balanced_high = sum(index >= 40 for index in outputs[1]) / len(outputs[1])
            self.assertGreater(balanced_high, baseline_high + 0.1)
            self.assertGreater(balanced_high, baseline_high * 2)


class PitchAugmentationTests(unittest.TestCase):
    @staticmethod
    def _dominant_frequency(audio, sample_rate):
        signal = audio if audio.ndim == 1 else audio[:, 0]
        spectrum = np.abs(np.fft.rfft(signal * np.hanning(len(signal))))
        frequencies = np.fft.rfftfreq(len(signal), 1.0 / sample_rate)
        return float(frequencies[np.argmax(spectrum)])

    def test_librosa_augmentation_has_limited_peak_and_expected_pitch_direction(self):
        sample_rate = 22050
        time = np.arange(sample_rate, dtype=np.float32) / sample_rate
        audio = 0.5 * np.sin(2 * np.pi * 220 * time) + 0.15 * np.sin(2 * np.pi * 440 * time)
        with self.subTest("temporary WAV dataset"):
            root = TEST_TEMP_ROOT / "augmentation"
            input_dir, output_dir = root / "input", root / "output"
            input_dir.mkdir(parents=True, exist_ok=True)
            output_dir.mkdir(parents=True, exist_ok=True)
            for stale_file in output_dir.glob("tone_ps*.wav"):
                stale_file.unlink()
            sf.write(input_dir / "tone.wav", audio, sample_rate)
            stats = augment.augment_pitch_dataset(
                input_dir, output_dir, semitones=(-2, 2), backend="librosa",
                copy_originals=False, max_peak=0.98,
            )
            self.assertEqual(stats["generated"], 2)
            outputs = sorted(output_dir.glob("tone_ps*.wav"))
            self.assertEqual(len(outputs), 2)
            shifted = {}
            for path in outputs:
                samples, sr = sf.read(path)
                self.assertLessEqual(float(np.max(np.abs(samples))), 0.98)
                shifted[-2 if "-2" in path.name else 2] = self._dominant_frequency(samples, sr)
            self.assertLess(shifted[-2], 220.0)
            self.assertGreater(shifted[2], 220.0)

    def test_auto_backend_uses_stftpitchshift_and_preserves_pitch_direction(self):
        sample_rate = 22050
        time = np.arange(sample_rate, dtype=np.float32) / sample_rate
        audio = 0.5 * np.sin(2 * np.pi * 220 * time) + 0.15 * np.sin(2 * np.pi * 440 * time)
        with self.subTest("temporary WAV dataset for stftpitchshift"):
            root = TEST_TEMP_ROOT / "augmentation_stft"
            input_dir, output_dir = root / "input", root / "output"
            input_dir.mkdir(parents=True, exist_ok=True)
            output_dir.mkdir(parents=True, exist_ok=True)
            for stale_file in output_dir.glob("tone_ps*.wav"):
                stale_file.unlink()
            sf.write(input_dir / "tone.wav", audio, sample_rate)
            stats = augment.augment_pitch_dataset(
                input_dir, output_dir, semitones=(-2, 2), backend="auto",
                copy_originals=False, max_peak=0.98,
            )
            self.assertEqual(stats["backend"], "stftpitchshift")
            self.assertEqual(stats["generated"], 2)
            outputs = sorted(output_dir.glob("tone_ps*.wav"))
            self.assertEqual(len(outputs), 2)
            shifted = {}
            for path in outputs:
                samples, sr = sf.read(path)
                self.assertLessEqual(float(np.max(np.abs(samples))), 0.98)
                shifted[-2 if "-2" in path.name else 2] = self._dominant_frequency(samples, sr)
            self.assertLess(shifted[-2], 220.0)
            self.assertGreater(shifted[2], 220.0)

    def test_extreme_shifts_are_rejected_by_default(self):
        with self.subTest("temporary empty dataset"):
            input_dir = TEST_TEMP_ROOT / "extreme" / "input"
            input_dir.mkdir(parents=True, exist_ok=True)
            with self.assertRaises(ValueError):
                augment.augment_pitch_dataset(
                    input_dir, input_dir.parent / "output", semitones=(-6, 6), backend="librosa"
                )


if __name__ == "__main__":
    unittest.main()
