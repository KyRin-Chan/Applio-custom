import os
import numpy as np
import soundfile as sf
import torch
import torch.utils.data

from rvc.train.mel_processing import spectrogram_torch
from rvc.train.utils import load_filepaths_and_text, load_wav_to_torch


def estimate_audio_frames(audiopath: str, hop_length: int) -> int:
    """Return exact audio frame count via header metadata, with float32 WAV fallback."""
    try:
        return int(sf.info(audiopath).frames) // hop_length
    except Exception:
        return max(0, os.path.getsize(audiopath) - 44) // (4 * hop_length)


class TextAudioLoaderMultiNSFsid(torch.utils.data.Dataset):
    """
    Dataset that loads text and audio pairs.

    Args:
        hparams: Hyperparameters.
    """

    def __init__(self, hparams, return_spec=True):
        self.return_spec = bool(return_spec)
        self.audiopaths_and_text = load_filepaths_and_text(hparams.training_files)
        self.max_wav_value = hparams.max_wav_value
        self.sample_rate = hparams.sample_rate
        self.filter_length = hparams.filter_length
        self.hop_length = hparams.hop_length
        self.win_length = hparams.win_length
        self.sample_rate = hparams.sample_rate
        self.min_text_len = getattr(hparams, "min_text_len", 1)
        self.max_text_len = getattr(hparams, "max_text_len", 5000)
        self._filter()

    def _filter(self):
        """
        Filters audio paths and text pairs based on text length.
        """
        audiopaths_and_text_new = []
        lengths = []
        for audiopath, text, pitch, pitchf, dv in self.audiopaths_and_text:
            if self.min_text_len <= len(text) and len(text) <= self.max_text_len:
                if not os.path.exists(audiopath):
                    # Check fallback locations relative to APPLIO_CODE_ROOT, APPLIO_ROOT, or repo root
                    alt_roots = [
                        os.environ.get("APPLIO_CODE_ROOT"),
                        os.environ.get("APPLIO_ROOT"),
                        os.path.abspath(
                            os.path.join(os.path.dirname(__file__), "..", "..")
                        ),
                    ]
                    found = False
                    for root in alt_roots:
                        if root:
                            cand = os.path.join(root, audiopath)
                            if os.path.exists(cand):
                                audiopath = cand
                                found = True
                                break
                    if not found and not os.path.exists(audiopath):
                        print(
                            f"Warning: Audio file not found at '{audiopath}', skipping."
                        )
                        continue
                audiopaths_and_text_new.append([audiopath, text, pitch, pitchf, dv])
                lengths.append(estimate_audio_frames(audiopath, self.hop_length))
        self.audiopaths_and_text = audiopaths_and_text_new
        self.lengths = lengths

    def get_sid(self, sid):
        """
        Converts speaker ID to a LongTensor.

        Args:
            sid (str): Speaker ID.
        """
        try:
            sid = torch.LongTensor([int(sid)])
        except ValueError as error:
            print(f"Error converting speaker ID '{sid}' to integer. Exception: {error}")
            sid = torch.LongTensor([0])
        return sid

    def get_audio_text_pair(self, audiopath_and_text):
        """
        Loads and processes audio and text data for a single pair.

        Args:
            audiopath_and_text (list): List containing audio path, text, pitch, pitchf, and speaker ID.
        """
        file = audiopath_and_text[0]
        phone = audiopath_and_text[1]
        pitch = audiopath_and_text[2]
        pitchf = audiopath_and_text[3]
        dv = audiopath_and_text[4]

        phone, pitch, pitchf = self.get_labels(phone, pitch, pitchf)
        spec, wav = self.get_audio(file)
        dv = self.get_sid(dv)

        len_phone = phone.size()[0]
        if spec is None:
            pad_len = int((self.filter_length - self.hop_length) / 2)
            len_spec = max(
                0,
                ((wav.size(-1) + 2 * pad_len - self.filter_length) // self.hop_length)
                + 1,
            )
        else:
            len_spec = spec.size()[-1]
        len_pitch = pitch.size(0)
        len_pitchf = pitchf.size(0)
        len_min = min(len_phone, len_spec, len_pitch, len_pitchf)
        len_wav = len_min * self.hop_length
        if spec is None:
            if (
                len_phone != len_min
                or len_spec != len_min
                or len_pitch != len_min
                or len_pitchf != len_min
            ):
                wav = wav[:, :len_wav]
                phone = phone[:len_min, :]
                pitch = pitch[:len_min]
                pitchf = pitchf[:len_min]
        elif (
            len_phone != len_min
            or len_spec != len_min
            or len_pitch != len_min
            or len_pitchf != len_min
        ):
            spec = spec[:, :len_min]
            wav = wav[:, :len_wav]

            phone = phone[:len_min, :]
            pitch = pitch[:len_min]
            pitchf = pitchf[:len_min]

        return (spec, wav, phone, pitch, pitchf, dv)

    def get_labels(self, phone, pitch, pitchf):
        """
        Loads and processes phoneme, pitch, and pitchf labels.

        Args:
            phone (str): Path to phoneme label file.
            pitch (str): Path to pitch label file.
            pitchf (str): Path to pitchf label file.
        """
        phone = np.load(phone)
        phone = np.repeat(phone, 2, axis=0)
        pitch = np.load(pitch)
        pitchf = np.load(pitchf)
        n_num = min(phone.shape[0], pitch.shape[0], pitchf.shape[0], 900)
        phone = phone[:n_num, :]
        pitch = pitch[:n_num]
        pitchf = pitchf[:n_num]
        phone = torch.FloatTensor(phone)
        pitch = torch.LongTensor(pitch)
        pitchf = torch.FloatTensor(pitchf)
        return phone, pitch, pitchf

    def get_audio(self, filename):
        """
        Loads and processes audio data.

        Args:
            filename (str): Path to audio file.
        """
        audio, sample_rate = load_wav_to_torch(filename)
        if sample_rate != self.sample_rate:
            raise ValueError(
                f"{sample_rate} SR doesn't match target {self.sample_rate} SR"
            )
        audio_norm = audio
        audio_norm = audio_norm.unsqueeze(0)
        if not self.return_spec:
            return None, audio_norm
        spec = spectrogram_torch(
            audio_norm,
            self.filter_length,
            self.hop_length,
            self.win_length,
            center=False,
        )
        spec = torch.squeeze(spec, 0)
        return spec, audio_norm

    def __getitem__(self, index):
        """
        Returns a single audio-text pair.

        Args:
            index (int): Index of the data sample.
        """
        return self.get_audio_text_pair(self.audiopaths_and_text[index])

    def __len__(self):
        """
        Returns the length of the dataset.
        """
        return len(self.audiopaths_and_text)


class TextAudioCollateMultiNSFsid:
    """
    Collates text and audio data for training.

    Args:
        return_ids (bool, optional): Whether to return sample IDs. Defaults to False.
    """

    def __init__(self, return_ids=False):
        self.return_ids = return_ids

    def __call__(self, batch):
        """
        Collates a batch of data samples.

        Args:
            batch (list): List of data samples.
        """
        has_spec = batch[0][0] is not None
        if has_spec:
            device = batch[0][0].device
            sorted_batch = sorted(batch, key=lambda x: x[0].size(1), reverse=True)
            spec_lens = [x[0].size(1) for x in sorted_batch]
        else:
            device = batch[0][1].device
            sorted_batch = sorted(batch, key=lambda x: x[2].size(0), reverse=True)
            spec_lens = [x[2].size(0) for x in sorted_batch]
        wave_lens = [x[1].size(1) for x in sorted_batch]
        phone_lens = [x[2].size(0) for x in sorted_batch]
        spec_lengths = torch.tensor(spec_lens, dtype=torch.long, device=device)
        wave_lengths = torch.tensor(wave_lens, dtype=torch.long, device=device)
        phone_lengths = torch.tensor(phone_lens, dtype=torch.long, device=device)
        sid = torch.stack([x[5].reshape(()) for x in sorted_batch], dim=0).to(
            dtype=torch.long, device=device
        )

        if not has_spec:
            spec_padded = None
        elif min(spec_lens) == max(spec_lens):
            spec_padded = torch.stack([x[0] for x in sorted_batch], dim=0).to(
                dtype=torch.float32
            )
        else:
            spec_padded = (
                torch.nn.utils.rnn.pad_sequence(
                    [x[0].transpose(0, 1) for x in sorted_batch], batch_first=True
                )
                .transpose(1, 2)
                .contiguous()
                .to(dtype=torch.float32)
            )

        if min(wave_lens) == max(wave_lens):
            wave_padded = torch.stack([x[1] for x in sorted_batch], dim=0).to(
                dtype=torch.float32
            )
        else:
            wave_padded = (
                torch.nn.utils.rnn.pad_sequence(
                    [x[1].squeeze(0) for x in sorted_batch], batch_first=True
                )
                .unsqueeze(1)
                .to(dtype=torch.float32)
            )

        phone_padded = torch.nn.utils.rnn.pad_sequence(
            [x[2] for x in sorted_batch], batch_first=True
        ).to(dtype=torch.float32)
        pitch_padded = torch.nn.utils.rnn.pad_sequence(
            [x[3] for x in sorted_batch], batch_first=True
        ).to(dtype=torch.long)
        pitchf_padded = torch.nn.utils.rnn.pad_sequence(
            [x[4] for x in sorted_batch], batch_first=True
        ).to(dtype=torch.float32)

        return (
            phone_padded,
            phone_lengths,
            pitch_padded,
            pitchf_padded,
            spec_padded,
            spec_lengths,
            wave_padded,
            wave_lengths,
            sid,
        )


class DistributedBucketSampler(torch.utils.data.distributed.DistributedSampler):
    """
    Distributed sampler that groups data into buckets based on length.

    Args:
        dataset (torch.utils.data.Dataset): Dataset to sample from.
        batch_size (int): Batch size.
        boundaries (list): List of length boundaries for buckets.
        num_replicas (int, optional): Number of processes participating in distributed training. Defaults to None.
        rank (int, optional): Rank of the current process. Defaults to None.
        shuffle (bool, optional): Whether to shuffle the data. Defaults to True.
    """

    def __init__(
        self,
        dataset,
        batch_size,
        boundaries,
        num_replicas=None,
        rank=None,
        shuffle=True,
        pitch_balance_strength: float = 0.0,
        pitch_bucket_count: int = 8,
        max_pitch_weight: float = 4.0,
    ):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle)
        self.lengths = dataset.lengths
        self.batch_size = batch_size
        self.boundaries = boundaries
        self.pitch_balance_strength = float(pitch_balance_strength)
        self.pitch_bucket_count = max(1, int(pitch_bucket_count))
        self.max_pitch_weight = float(max_pitch_weight)
        self.pitch_weights = None
        if self.pitch_balance_strength > 0.0:
            self.pitch_weights = self._compute_pitch_weights(dataset)

        self.buckets, self.num_samples_per_bucket = self._create_buckets()
        self.total_size = sum(self.num_samples_per_bucket)
        self.num_samples = self.total_size // self.num_replicas

    def _compute_pitch_weights(self, dataset):
        """Build per-item weights from the median voiced F0 in each pitch file."""
        rows = getattr(dataset, "audiopaths_and_text", ())
        medians = np.full(len(self.lengths), np.nan, dtype=np.float64)
        for index, row in enumerate(rows[: len(medians)]):
            try:
                pitchf_path = row[3]
                if not pitchf_path or not os.path.isfile(pitchf_path):
                    continue
                pitchf = np.asarray(np.load(pitchf_path, mmap_mode="r")).reshape(-1)
                voiced = pitchf[np.isfinite(pitchf) & (pitchf > 0)]
                if voiced.size:
                    medians[index] = float(np.median(voiced))
            except (OSError, ValueError, TypeError, IndexError):
                continue

        valid = np.isfinite(medians)
        weights = np.ones(len(medians), dtype=np.float64)
        if not valid.any():
            return torch.as_tensor(weights, dtype=torch.double)

        valid_values = medians[valid]
        bucket_count = min(self.pitch_bucket_count, int(valid.sum()))
        # Quantile edges avoid empty buckets where possible; duplicate edges
        # from repeated F0 values are collapsed by unique/digitize.
        edges = np.unique(
            np.quantile(valid_values, np.linspace(0.0, 1.0, bucket_count + 1)[1:-1])
        )
        assignments = np.searchsorted(edges, valid_values, side="left")
        counts = np.bincount(assignments, minlength=len(edges) + 1)
        inverse_frequency = np.power(counts[assignments].astype(np.float64), -self.pitch_balance_strength)
        weights[valid] = inverse_frequency
        weights /= weights.mean()
        weights = np.clip(weights, 0.25, self.max_pitch_weight)
        return torch.as_tensor(weights, dtype=torch.double)

    def _create_buckets(self):
        """
        Creates buckets of data samples based on length.
        """
        buckets = [[] for _ in range(len(self.boundaries) - 1)]
        for i in range(len(self.lengths)):
            length = self.lengths[i]
            idx_bucket = self._bisect(length)
            if idx_bucket != -1:
                buckets[idx_bucket].append(i)

        for i in range(len(buckets) - 1, -1, -1):  #
            if len(buckets[i]) == 0:
                buckets.pop(i)
                self.boundaries.pop(i + 1)

        num_samples_per_bucket = []
        for i in range(len(buckets)):
            len_bucket = len(buckets[i])
            total_batch_size = self.num_replicas * self.batch_size
            rem = (
                total_batch_size - (len_bucket % total_batch_size)
            ) % total_batch_size
            num_samples_per_bucket.append(len_bucket + rem)
        return buckets, num_samples_per_bucket

    def __iter__(self):
        """
        Iterates over batches of data samples.
        """
        g = torch.Generator()
        g.manual_seed(self.epoch)

        indices = []
        if self.shuffle:
            for bucket in self.buckets:
                indices.append(torch.randperm(len(bucket), generator=g).tolist())
        else:
            for bucket in self.buckets:
                indices.append(list(range(len(bucket))))

        batches = []
        for i in range(len(self.buckets)):
            bucket = self.buckets[i]
            len_bucket = len(bucket)
            ids_bucket = indices[i]
            num_samples_bucket = self.num_samples_per_bucket[i]

            if self.pitch_weights is not None:
                bucket_weights = self.pitch_weights[
                    torch.as_tensor(bucket, dtype=torch.long)
                ]
                sampled = torch.multinomial(
                    bucket_weights,
                    num_samples_bucket,
                    replacement=True,
                    generator=g,
                ).tolist()
                ids_bucket = [bucket_idx for bucket_idx in sampled]
            else:
                rem = num_samples_bucket - len_bucket
                ids_bucket = (
                    ids_bucket
                    + ids_bucket * (rem // len_bucket)
                    + ids_bucket[: (rem % len_bucket)]
                )

            ids_bucket = ids_bucket[self.rank :: self.num_replicas]

            # batching
            for j in range(len(ids_bucket) // self.batch_size):
                batch = [
                    bucket[idx]
                    for idx in ids_bucket[
                        j * self.batch_size : (j + 1) * self.batch_size
                    ]
                ]
                batches.append(batch)

        if self.shuffle:
            batch_ids = torch.randperm(len(batches), generator=g).tolist()
            batches = [batches[i] for i in batch_ids]
        self.batches = batches

        assert len(self.batches) * self.batch_size == self.num_samples
        return iter(self.batches)

    def _bisect(self, x, lo=0, hi=None):
        """
        Performs binary search to find the bucket index for a given length.

        Args:
            x (int): Length to find the bucket for.
            lo (int, optional): Lower bound of the search range. Defaults to 0.
            hi (int, optional): Upper bound of the search range. Defaults to None.
        """
        if hi is None:
            hi = len(self.boundaries) - 1

        if hi > lo:
            mid = (hi + lo) // 2
            if self.boundaries[mid] < x and x <= self.boundaries[mid + 1]:
                return mid
            elif x <= self.boundaries[mid]:
                return self._bisect(x, lo, mid)
            else:
                return self._bisect(x, mid + 1, hi)
        else:
            return -1

    def __len__(self):
        """
        Returns the length of the sampler.
        """
        return self.num_samples // self.batch_size
