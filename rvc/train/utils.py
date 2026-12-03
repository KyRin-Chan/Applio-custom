import os
import glob
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

MATPLOTLIB_FLAG = False
_PLOT_LOCK = threading.Lock()


def replace_keys_in_dict(d, old_key_part, new_key_part):
    """
    Recursively replace parts of the keys in a dictionary.

    Args:
        d (dict or OrderedDict): The dictionary to update.
        old_key_part (str): The part of the key to replace.
        new_key_part (str): The new part of the key.
    """
    updated_dict = OrderedDict() if isinstance(d, OrderedDict) else {}
    for key, value in d.items():
        new_key = (
            key.replace(old_key_part, new_key_part) if isinstance(key, str) else key
        )
        updated_dict[new_key] = (
            replace_keys_in_dict(value, old_key_part, new_key_part)
            if isinstance(value, dict)
            else value
        )
    return updated_dict


def load_checkpoint(checkpoint_path, model, optimizer=None, load_opt=1, ema=None):
    """
    Load a checkpoint into a model and optionally the optimizer.

    Args:
        checkpoint_path (str): Path to the checkpoint file.
        model (torch.nn.Module): The model to load the checkpoint into.
        optimizer (torch.optim.Optimizer, optional): The optimizer to load the state from. Defaults to None.
        load_opt (int, optional): Whether to load the optimizer state. Defaults to 1.
        ema (ModelEMA, optional): EMA wrapper whose shadow state should be restored if present.
    """
    assert os.path.isfile(
        checkpoint_path
    ), f"Checkpoint file not found: {checkpoint_path}"

    checkpoint_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint_dict = replace_keys_in_dict(
        replace_keys_in_dict(
            checkpoint_dict, ".weight_v", ".parametrizations.weight.original1"
        ),
        ".weight_g",
        ".parametrizations.weight.original0",
    )

    # Update model state_dict
    model_state_dict = (
        model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    )
    new_state_dict = {
        k: checkpoint_dict["model"].get(k, v) for k, v in model_state_dict.items()
    }

    # Load state_dict into model
    if hasattr(model, "module"):
        model.module.load_state_dict(new_state_dict, strict=False)
    else:
        model.load_state_dict(new_state_dict, strict=False)

    if optimizer and load_opt == 1:
        try:
            optimizer.load_state_dict(checkpoint_dict.get("optimizer", {}))
        except ValueError as e:
            print(
                f"Warning: Could not restore optimizer state from '{checkpoint_path}' ({e}); reinitializing optimizer state."
            )

    if ema is not None:
        if "ema" in checkpoint_dict:
            ema.load_state_dict(checkpoint_dict["ema"])
        else:
            ema.reset_from_model(model)

    print(
        f"Loaded checkpoint '{checkpoint_path}' (epoch {checkpoint_dict['iteration']})"
    )
    return (
        model,
        optimizer,
        checkpoint_dict.get("learning_rate", 0),
        checkpoint_dict["iteration"],
        checkpoint_dict.get("scaler", {}),
    )


def snapshot_to_cpu(obj):
    """Recursively copy tensors in a nested structure to CPU memory."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, OrderedDict):
        return OrderedDict((k, snapshot_to_cpu(v)) for k, v in obj.items())
    if isinstance(obj, dict):
        return {k: snapshot_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [snapshot_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(snapshot_to_cpu(v) for v in obj)
    return obj


def build_checkpoint_snapshot(
    model, optimizer, learning_rate, iteration, scaler, ema=None
):
    """Build an isolated CPU-resident checkpoint payload for async or sync saving."""
    state_dict = (
        model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    )
    checkpoint_data = {
        "model": snapshot_to_cpu(state_dict),
        "iteration": iteration,
        "optimizer": snapshot_to_cpu(optimizer.state_dict()),
        "learning_rate": learning_rate,
        "scaler": snapshot_to_cpu(scaler.state_dict()),
    }
    if ema is not None:
        checkpoint_data["ema"] = ema.state_dict()
    return checkpoint_data


def write_checkpoint_snapshot(checkpoint_data, checkpoint_path):
    """Serialize and atomically replace a checkpoint file from a CPU snapshot."""
    checkpoint_dir = os.path.dirname(checkpoint_path)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
    tmp_path = f"{checkpoint_path}.tmp.{os.getpid()}"
    payload = replace_keys_in_dict(
        replace_keys_in_dict(
            checkpoint_data, ".parametrizations.weight.original1", ".weight_v"
        ),
        ".parametrizations.weight.original0",
        ".weight_g",
    )
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, checkpoint_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise

    print(
        f"Saved model '{checkpoint_path}' (epoch {checkpoint_data['iteration']})",
        flush=True,
    )


def save_checkpoint(
    model, optimizer, learning_rate, iteration, checkpoint_path, scaler, ema=None
):
    """
    Save the model and optimizer state to a checkpoint file.

    Args:
        model (torch.nn.Module): The model to save.
        optimizer (torch.optim.Optimizer): The optimizer to save the state of.
        learning_rate (float): The current learning rate.
        iteration (int): The current iteration.
        checkpoint_path (str): The path to save the checkpoint to.
        scaler (torch.amp.GradScaler): GradScaler state.
        ema (ModelEMA, optional): Optional EMA state to persist alongside the checkpoint.
    """
    checkpoint_data = build_checkpoint_snapshot(
        model, optimizer, learning_rate, iteration, scaler, ema=ema
    )
    write_checkpoint_snapshot(checkpoint_data, checkpoint_path)


def summarize(
    writer,
    global_step,
    scalars={},
    histograms={},
    images={},
    audios={},
    audio_sample_rate=22050,
):
    """
    Log various summaries to a TensorBoard writer.

    Args:
        writer (SummaryWriter): The TensorBoard writer.
        global_step (int): The current global step.
        scalars (dict, optional): Dictionary of scalar values to log.
        histograms (dict, optional): Dictionary of histogram values to log.
        images (dict, optional): Dictionary of image values to log.
        audios (dict, optional): Dictionary of audio values to log.
        audio_sample_rate (int, optional): Sampling rate of the audio data.
    """
    for k, v in scalars.items():
        writer.add_scalar(k, v, global_step)
    for k, v in histograms.items():
        writer.add_histogram(k, v, global_step)
    for k, v in images.items():
        writer.add_image(k, v, global_step, dataformats="HWC")
    for k, v in audios.items():
        writer.add_audio(k, v, global_step, audio_sample_rate)


def latest_checkpoint_path(dir_path, regex="G_*.pth"):
    """
    Get the latest checkpoint file in a directory.

    Args:
        dir_path (str): The directory to search for checkpoints.
        regex (str, optional): The regular expression to match checkpoint files.
    """
    checkpoints = sorted(
        glob.glob(os.path.join(dir_path, regex)),
        key=lambda f: int("".join(filter(str.isdigit, f))),
    )
    return checkpoints[-1] if checkpoints else None


def plot_spectrogram_to_numpy(spectrogram):
    """
    Convert a spectrogram to a NumPy array for visualization.

    Args:
        spectrogram (numpy.ndarray): The spectrogram to plot.
    """
    global MATPLOTLIB_FLAG
    with _PLOT_LOCK:
        if not MATPLOTLIB_FLAG:
            plt.switch_backend("Agg")
            MATPLOTLIB_FLAG = True

        fig, ax = plt.subplots(figsize=(10, 2))
        im = ax.imshow(spectrogram, aspect="auto", origin="lower", interpolation="none")
        plt.colorbar(im, ax=ax)
        plt.xlabel("Frames")
        plt.ylabel("Channels")
        plt.tight_layout()

        fig.canvas.draw()
        buf = fig.canvas.renderer.buffer_rgba()
        w, h = fig.canvas.get_width_height()
        data = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)[..., :3].copy()

        plt.close(fig)
        return data


class AsyncTrainIO:
    """
    Background executors for TensorBoard rendering/logging and checkpoint saving.

    All SummaryWriter operations run on a single-worker executor so TensorBoard
    writes stay serialized and off the GPU training thread. Checkpoint serialization
    and disk writes run on a separate single-worker executor with backpressure so
    at most one CPU checkpoint snapshot is queued at a time.
    """

    def __init__(self):
        self._tb_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="tb_render"
        )
        self._save_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ckpt_save"
        )
        self._tb_last_future = None
        self._tb_render_future = None
        self._save_future = None

    def submit_tb_scalars(self, writer, global_step, scalars):
        """Log scalar metrics asynchronously on the single TensorBoard worker."""
        if writer is None:
            return
        self._tb_last_future = self._tb_executor.submit(
            summarize,
            writer=writer,
            global_step=global_step,
            scalars=scalars,
        )

    def submit_tb(
        self,
        writer,
        global_step,
        scalars=None,
        image_arrays=None,
        audios=None,
        audio_sample_rate=22050,
        allow_skip_images=True,
    ):
        """Render spectrogram images and log TensorBoard summaries asynchronously."""
        if writer is None:
            return
        scalars = scalars or {}
        image_arrays = image_arrays or {}
        audios = audios or {}

        if (
            allow_skip_images
            and not audios
            and self._tb_render_future is not None
            and not self._tb_render_future.done()
        ):
            self.submit_tb_scalars(writer, global_step, scalars)
            return

        def _render_and_log():
            images = {
                k: plot_spectrogram_to_numpy(arr) for k, arr in image_arrays.items()
            }
            summarize(
                writer=writer,
                global_step=global_step,
                images=images,
                scalars=scalars,
                audios=audios,
                audio_sample_rate=audio_sample_rate,
            )

        future = self._tb_executor.submit(_render_and_log)
        self._tb_last_future = future
        if image_arrays or audios:
            self._tb_render_future = future

    def wait_saves(self):
        """Wait for any in-flight checkpoint save/export job to finish."""
        if self._save_future is not None:
            future = self._save_future
            self._save_future = None
            future.result()

    def submit_save(self, fn, *args, **kwargs):
        """Wait for prior save completion, then run checkpoint/model saving asynchronously."""
        self.wait_saves()
        self._save_future = self._save_executor.submit(fn, *args, **kwargs)
        return self._save_future

    def flush(self):
        """Wait for all pending TensorBoard and checkpoint jobs to finish."""
        self.wait_saves()
        if self._tb_last_future is not None:
            future = self._tb_last_future
            self._tb_last_future = None
            self._tb_render_future = None
            future.result()

    def shutdown(self):
        """Flush all pending background tasks and shut down worker threads."""
        try:
            self.flush()
        finally:
            self._save_executor.shutdown(wait=True)
            self._tb_executor.shutdown(wait=True)


def load_wav_to_torch(full_path):
    """
    Load a WAV file into a PyTorch tensor.

    Args:
        full_path (str): The path to the WAV file.
    """
    data, sample_rate = sf.read(full_path, dtype="float32")
    return torch.FloatTensor(data), sample_rate


def load_filepaths_and_text(filename, split="|"):
    """
    Load filepaths and associated text from a file.

    Args:
        filename (str): The path to the file.
        split (str, optional): The delimiter used to split the lines.
    """
    with open(filename, encoding="utf-8") as f:
        return [line.strip().split(split) for line in f]


class HParams:
    """
    A class for storing and accessing hyperparameters.
    """

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            self[k] = HParams(**v) if isinstance(v, dict) else v

    def keys(self):
        return self.__dict__.keys()

    def items(self):
        return self.__dict__.items()

    def values(self):
        return self.__dict__.values()

    def __len__(self):
        return len(self.__dict__)

    def __getitem__(self, key):
        return self.__dict__[key]

    def __setitem__(self, key, value):
        self.__dict__[key] = value

    def __contains__(self, key):
        return key in self.__dict__

    def __repr__(self):
        return repr(self.__dict__)
