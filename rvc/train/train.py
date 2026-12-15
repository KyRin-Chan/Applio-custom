import os
import sys
import importlib.util

sys.path.append(os.getcwd())
from rvc.lib.terminal import capture_worker_output

capture_worker_output()

if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

os.environ["USE_LIBUV"] = "0" if sys.platform == "win32" else "1"
import argparse
import contextlib
import datetime
import glob
import json
import shutil
from collections import deque
from random import randint, shuffle
from time import time as ttime

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

now_dir = os.getcwd()
sys.path.append(os.path.join(now_dir))

from rvc.lib.algorithm.generators.refinegan_legacy import is_legacy_refinegan_state_dict
from rvc.train.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
from rvc.train.mel_processing import (
    MultiScaleMelSpectrogramLoss,
    mel_spectrogram_torch,
    spectrogram_torch,
    spec_to_mel_torch,
)
from rvc.train.optim_utils import (
    ModelEMA,
    build_optimizers,
    build_schedulers,
    compute_batch_lr_scale,
    get_alignment_stage,
    compute_adv_scale,
)
from rvc.train.utils import (
    AsyncTrainIO,
    HParams,
    build_checkpoint_snapshot,
    estimate_dataset_median_f0,
    latest_checkpoint_path,
    load_checkpoint,
    load_wav_to_torch,
    plot_spectrogram_to_numpy,
    save_checkpoint,
    shift_reference_pitch,
    snapshot_to_cpu,
    summarize,
    write_checkpoint_snapshot,
)

# Zluda hijack
import rvc.lib.zluda
from rvc.lib.algorithm import commons
from rvc.lib.user_config import load_config, get_logs_dir
from rvc.train.process.extract_model import extract_model


def _dataloader_worker_init_fn(worker_id):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

# Parse command line arguments
model_name = sys.argv[1]
save_every_epoch = int(sys.argv[2])
total_epoch = int(sys.argv[3])
pretrainG = sys.argv[4]
pretrainD = sys.argv[5]
gpus = sys.argv[6]
batch_size = int(sys.argv[7])
sample_rate = int(sys.argv[8])


def _strtobool(val):
    return val.lower() in ("yes", "true", "t", "y", "1")


save_only_latest = _strtobool(sys.argv[9])
save_every_weights = _strtobool(sys.argv[10])
cache_data_in_gpu = _strtobool(sys.argv[11])
cleanup = _strtobool(sys.argv[12])
vocoder = sys.argv[13]
checkpointing = _strtobool(sys.argv[14])


def _parse_extra_train_args(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--multiscale-mel-loss", type=_strtobool, default=False)
    parser.add_argument("--use-cosine-lr", type=_strtobool, default=False)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--cosine-eta-min", type=float, default=1e-5)
    parser.add_argument("--use-ema", type=_strtobool, default=False)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--d-lr-coeff", type=float, default=1.0)
    parser.add_argument("--g-lr-coeff", type=float, default=1.0)
    parser.add_argument("--auto-scale-lr", type=_strtobool, default=False)
    parser.add_argument("--learning-rate", type=float, default=0.0)
    parser.add_argument("--freeze-g-epochs", type=int, default=0)
    parser.add_argument("--align-enc-q-epochs", type=int, default=0)
    parser.add_argument("--align-flow-epochs", type=int, default=0)
    parser.add_argument("--g-dec-lr-mult", type=float, default=1.0)
    parser.add_argument("--g-emb-g-lr-mult", type=float, default=1.0)
    parser.add_argument("--adv-rampup-epochs", type=int, default=0)
    parser.add_argument(
        "--optimizer",
        type=str,
        default="AdamW",
        choices=["AdamW", "RAdam", "AnyPrecisionAdamW"],
    )
    parser.add_argument("--grad-clip", type=float, default=0.0)
    parser.add_argument("--grad-clip-g", type=float, default=0.0)
    parser.add_argument("--grad-clip-d", type=float, default=0.0)
    parser.add_argument("--use-mrd-hybrid", type=_strtobool, default=False)
    parser.add_argument("--mrd-warmup-epochs", type=int, default=16)
    parser.add_argument("--mrd-weight", type=float, default=0.25)
    parser.add_argument("--torch-compile", type=_strtobool, default=False)
    parser.add_argument("--pitch-balance-strength", type=float, default=0.0)
    parser.add_argument(
        "--torch-compile-mode",
        type=str,
        default="default",
        choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"],
    )
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        print(f"Warning: Ignoring unrecognized training args: {unknown}")
    return args


extra_args = _parse_extra_train_args(sys.argv[15:])

randomized = True
d_lr_coeff = extra_args.d_lr_coeff
g_lr_coeff = extra_args.g_lr_coeff
auto_scale_lr = extra_args.auto_scale_lr
custom_learning_rate = float(extra_args.learning_rate)
freeze_g_epochs = max(0, int(extra_args.freeze_g_epochs))
align_enc_q_epochs = max(0, int(extra_args.align_enc_q_epochs))
align_flow_epochs = max(0, int(extra_args.align_flow_epochs))
g_dec_lr_mult = float(extra_args.g_dec_lr_mult)
g_emb_g_lr_mult = float(extra_args.g_emb_g_lr_mult)
adv_rampup_epochs = max(0, int(extra_args.adv_rampup_epochs))
d_step_per_g_step = 1
multiscale_mel_loss = extra_args.multiscale_mel_loss
use_cosine_lr = extra_args.use_cosine_lr
warmup_epochs = extra_args.warmup_epochs
cosine_eta_min = extra_args.cosine_eta_min
use_ema = extra_args.use_ema
ema_decay = extra_args.ema_decay
optimizer_name = extra_args.optimizer
grad_clip_g = (
    extra_args.grad_clip_g if extra_args.grad_clip_g > 0 else extra_args.grad_clip
)
grad_clip_d = (
    extra_args.grad_clip_d if extra_args.grad_clip_d > 0 else extra_args.grad_clip
)
use_mrd_hybrid = extra_args.use_mrd_hybrid
mrd_warmup_epochs = max(0, extra_args.mrd_warmup_epochs)
mrd_weight = max(0.0, float(extra_args.mrd_weight))
use_torch_compile = extra_args.torch_compile
torch_compile_mode = extra_args.torch_compile_mode
disc_version = "v2"

if vocoder == "RefineGAN":
    disc_version = "v3"
elif vocoder == "RefineGAN (Legacy)":
    disc_version = "v2"


def detect_disc_version(state_dict: dict, default: str) -> str:
    """Detect MultiPeriodDiscriminator version (v1/v2/v3/v2_mrd) from a checkpoint state_dict."""
    if not isinstance(state_dict, dict) or not state_dict:
        return default
    if any(key.startswith("discriminators.9.") for key in state_dict):
        return "v2_mrd"
    if not any(key.startswith("discriminators.7.") for key in state_dict):
        return "v1"
    for key in (
        "discriminators.6.conv_post.parametrizations.weight.original1",
        "discriminators.6.conv_post.weight_v",
        "discriminators.6.conv_post.weight",
    ):
        tensor = state_dict.get(key)
        if isinstance(tensor, torch.Tensor):
            if (tensor.ndim >= 2 and tensor.shape[1] == 32) or (
                tensor.ndim == 4 and tensor.shape[-1] == 3
            ):
                return "v3"
            return "v2"
    return default

current_dir = os.getcwd()

mixed_fp32_bf16 = False
try:
    precision = load_config()["precision"]
    if (
        precision in ("bf16", "fp32+bf16")
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    ):
        train_dtype = torch.bfloat16
        mixed_fp32_bf16 = precision == "fp32+bf16"
    elif precision == "fp16" and torch.cuda.is_available():
        train_dtype = torch.float16
    else:
        train_dtype = torch.float32
except (FileNotFoundError, json.JSONDecodeError, KeyError):
    train_dtype = torch.float32

experiment_dir = os.path.join(get_logs_dir(), model_name)
config_save_path = os.path.join(experiment_dir, "config.json")
dataset_path = os.path.join(experiment_dir, "sliced_audios")
model_info_path = os.path.join(experiment_dir, "model_info.json")

try:
    with open(config_save_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    config = HParams(**config)
except FileNotFoundError:
    print(
        f"Config file not found at {config_save_path}. Did you run preprocessing and feature extraction steps?"
    )
    sys.exit(1)

config.data.training_files = os.path.join(experiment_dir, "filelist.txt")

is_amd = getattr(torch.version, "hip", None) is not None or (
    torch.cuda.is_available()
    and (
        "AMD" in torch.cuda.get_device_name().upper()
        or "RADEON" in torch.cuda.get_device_name().upper()
        or torch.cuda.get_device_name().endswith("[ZLUDA]")
    )
)

if is_amd:
    if getattr(torch.version, "hip", None) is None:
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
    try:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    except Exception:
        pass
else:
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    # TF32 settings, should improve performance in some cases
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception as e:
        print(f"Torch tf32: {e}")

global_step = 0
last_loss_gen_all = 0
lowest_value = {"step": 0, "value": float("inf"), "epoch": 0}
training_file_path = os.path.join(experiment_dir, "training_data.json")

avg_losses = {
    "grad_d_50": deque(maxlen=50),
    "grad_g_50": deque(maxlen=50),
    "disc_loss_50": deque(maxlen=50),
    "adv_loss_50": deque(maxlen=50),
    "fm_loss_50": deque(maxlen=50),
    "kl_loss_50": deque(maxlen=50),
    "mel_loss_50": deque(maxlen=50),
    "gen_loss_50": deque(maxlen=50),
}

import logging

logging.getLogger("torch").setLevel(logging.ERROR)


class EpochRecorder:
    """
    Records the time elapsed per epoch.
    """

    def __init__(self):
        self.last_time = ttime()

    def record(self):
        """
        Records the elapsed time and returns a formatted string.
        """
        now_time = ttime()
        elapsed_time = now_time - self.last_time
        self.last_time = now_time
        elapsed_time = round(elapsed_time, 1)
        elapsed_time_str = str(datetime.timedelta(seconds=int(elapsed_time)))
        current_time = datetime.datetime.now().strftime("%H:%M:%S")
        return f"time={current_time} | training_speed={elapsed_time_str}"


def main():
    """
    Main function to start the training process.
    """
    global training_file_path, last_loss_gen_all, gpus

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(randint(20000, 55555))
    # Check sample rate
    wavs = glob.glob(
        os.path.join(os.path.join(experiment_dir, "sliced_audios"), "*.wav")
    )
    if wavs:
        _, sr = load_wav_to_torch(wavs[0])
        if sr != config.data.sample_rate:
            print(
                f"Error: Pretrained model sample rate ({config.data.sample_rate} Hz) does not match dataset audio sample rate ({sr} Hz)."
            )
            os._exit(1)
    else:
        print("No wav file found.")

    if gpus != "-" and torch.cuda.is_available():
        device = torch.device("cuda")
        gpus = [int(item) for item in gpus.split("-")]
        n_gpus = len(gpus)
    elif gpus != "-" and torch.backends.mps.is_available():
        device = torch.device("mps")
        gpus = [0]
        n_gpus = 1
        print("Training on Apple Silicon MPS (FP32; CPU spectral loss).")
    else:
        device = torch.device("cpu")
        gpus = [0]
        n_gpus = 1
        print("Training with CPU, this will take a long time.")

    def start():
        """
        Starts the training process with multi-GPU support or CPU.
        """
        children = []
        pid_data = {"process_pids": []}
        with open(config_save_path, "r", encoding="utf-8") as pid_file:
            try:
                existing_data = json.load(pid_file)
                pid_data.update(existing_data)
                # Drop stale PIDs and stop flag from prior runs before appending new ones.
                pid_data["process_pids"] = []
                pid_data.pop("training_stopped", None)
            except json.JSONDecodeError:
                pass
        with open(config_save_path, "w") as pid_file:
            for rank, device_id in enumerate(gpus):
                subproc = mp.Process(
                    target=run,
                    args=(
                        rank,
                        n_gpus,
                        experiment_dir,
                        pretrainG,
                        pretrainD,
                        total_epoch,
                        save_every_weights,
                        config,
                        device,
                        device_id,
                    ),
                )
                children.append(subproc)
                subproc.start()
                pid_data["process_pids"].append(subproc.pid)
            json.dump(pid_data, pid_file, indent=4)

        for i in range(n_gpus):
            children[i].join()

        failed_children = [c for c in children if c.exitcode and c.exitcode != 0]
        if failed_children:
            exit_code = failed_children[0].exitcode or 1
            stopped_by_user = False
            try:
                with open(config_save_path, "r", encoding="utf-8") as pid_file:
                    stopped_by_user = bool(json.load(pid_file).get("training_stopped"))
            except Exception:
                pass
            if stopped_by_user:
                print("Training stopped by user.", flush=True)
            else:
                print(
                    f"Error: Training worker process failed with exit code {exit_code}.",
                    flush=True,
                )
            sys.exit(exit_code)

    if cleanup:
        print("Removing files from the prior training attempt...")

        # Clean up unnecessary files
        for root, dirs, files in os.walk(
            os.path.join(get_logs_dir(), model_name), topdown=False
        ):
            for name in files:
                file_path = os.path.join(root, name)
                file_name, file_extension = os.path.splitext(name)
                if (
                    file_extension == ".0"
                    or (file_name.startswith("D_") and file_extension == ".pth")
                    or (file_name.startswith("G_") and file_extension == ".pth")
                    or (file_name.startswith("added") and file_extension == ".index")
                ):
                    os.remove(file_path)
            for name in dirs:
                if name == "eval":
                    folder_path = os.path.join(root, name)
                    for item in os.listdir(folder_path):
                        item_path = os.path.join(folder_path, item)
                        if os.path.isfile(item_path):
                            os.remove(item_path)
                    os.rmdir(folder_path)

        print("Cleanup done!")

    start()


def run(
    rank,
    n_gpus,
    experiment_dir,
    pretrainG,
    pretrainD,
    custom_total_epoch,
    custom_save_every_weights,
    config,
    device,
    device_id,
):
    """
    Runs the training loop on a specific GPU or CPU.

    Args:
        rank (int): The rank of the current process within the distributed training setup.
        n_gpus (int): The total number of GPUs available for training.
        experiment_dir (str): The directory where experiment logs and checkpoints will be saved.
        pretrainG (str): Path to the pre-trained generator model.
        pretrainD (str): Path to the pre-trained discriminator model.
        custom_total_epoch (int): The total number of epochs for training.
        custom_save_every_weights (int): The interval (in epochs) at which to save model weights.
        config (object): Configuration object containing training parameters.
        device (torch.device): The device to use for training (CPU or GPU).
    """
    global global_step

    if rank == 0:
        writer_eval = SummaryWriter(log_dir=os.path.join(experiment_dir, "eval"))
    else:
        writer_eval = None

    if n_gpus > 1 and device.type == "cuda":
        master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
        if master_addr == "localhost":
            master_addr = "127.0.0.1"
        master_port = os.environ.get("MASTER_PORT", "24149")
        os.environ["MASTER_ADDR"] = master_addr
        os.environ["MASTER_PORT"] = master_port

        try:
            dist.init_process_group(
                backend="gloo" if sys.platform == "win32" else "nccl",
                init_method=f"tcp://{master_addr}:{master_port}",
                world_size=n_gpus,
                rank=rank,
            )
        except Exception as e:
            print(
                f"Warning: Failed to initialize distributed process group: {e}. Continuing without DDP."
            )

    torch.manual_seed(config.train.seed)

    if torch.cuda.is_available():
        torch.cuda.set_device(device_id)
        if (
            getattr(torch.version, "hip", None) is not None
            or "AMD" in torch.cuda.get_device_name(device_id).upper()
            or "RADEON" in torch.cuda.get_device_name(device_id).upper()
            or torch.cuda.get_device_name(device_id).endswith("[ZLUDA]")
        ):
            if getattr(torch.version, "hip", None) is None:
                torch.backends.cudnn.enabled = False
                torch.backends.cudnn.benchmark = False

    # Create datasets and dataloaders
    from data_utils import (
        DistributedBucketSampler,
        TextAudioCollateMultiNSFsid,
        TextAudioLoaderMultiNSFsid,
    )

    train_dataset = TextAudioLoaderMultiNSFsid(
        config.data, return_spec=(device.type != "cuda")
    )
    collate_fn = TextAudioCollateMultiNSFsid()
    train_sampler = DistributedBucketSampler(
        train_dataset,
        batch_size,
        [50, 100, 200, 300, 400, 500, 600, 700, 800, 900],
        num_replicas=n_gpus,
        rank=rank,
        shuffle=True,
        pitch_balance_strength=extra_args.pitch_balance_strength,
    )

    if device.type == "mps":
        num_workers = 2
    elif sys.platform == "win32":
        num_workers = 4
    else:
        num_workers = min(4, max(2, (os.cpu_count() or 4) // max(1, n_gpus)))

    train_loader = DataLoader(
        train_dataset,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=device.type == "cuda",
        collate_fn=collate_fn,
        batch_sampler=train_sampler,
        persistent_workers=True,
        prefetch_factor=2 if device.type == "mps" else 4,
        worker_init_fn=_dataloader_worker_init_fn,
    )

    # Validations
    if len(train_loader) < 3:
        print(
            f"Not enough data present in the training set ({len(train_dataset)} segments -> {len(train_loader)} batches with batch size {batch_size}). "
            "Perhaps you forgot to slice the audio files in preprocess? "
            "Add more audio, re-run preprocess without 'Skip' cutting, or lower the batch size."
        )
        os._exit(1)

    # defaults
    embedder_name = "contentvec"
    spk_dim = config.model.spk_embed_dim  # 109 default speakers

    try:
        with open(model_info_path, "r", encoding="utf-8") as f:
            model_info = json.load(f)
            embedder_name = model_info["embedder_model"]
            spk_dim = model_info["speakers_id"]
    except Exception as e:
        print(f"Could not load model info file: {e}. Using defaults.")
    print(f"Dataset has {spk_dim} speakers.")
    # Try to load speaker dim from latest checkpoint
    try:
        chk_path = latest_checkpoint_path(experiment_dir, "G_*.pth")

        if chk_path:
            ckpt = torch.load(chk_path, map_location="cpu", weights_only=True)
            spk_dim = ckpt["model"]["emb_g.weight"].shape[0]
            print(f"Saved generator has {spk_dim} speakers.")
            del ckpt
    except Exception as e:
        print(f"Failed to load checkpoint: {e}. Using default number of speakers.")

    # update config before the model init
    print(f"Initializing the generator with {spk_dim} speakers.")
    config.model.spk_embed_dim = spk_dim

    # Auto-detect legacy RefineGAN generator and discriminator version from resume/pretrain checkpoints
    effective_vocoder = vocoder
    effective_disc_version = disc_version

    resume_g_path = latest_checkpoint_path(experiment_dir, "G_*.pth")
    inspect_g_path = (
        resume_g_path
        if resume_g_path
        else (
            pretrainG
            if pretrainG not in ("", "None") and os.path.isfile(pretrainG)
            else None
        )
    )
    if inspect_g_path and effective_vocoder == "RefineGAN":
        try:
            ckpt = torch.load(inspect_g_path, map_location="cpu", weights_only=True)
            sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else {}
            if is_legacy_refinegan_state_dict(sd):
                effective_vocoder = "RefineGAN (Legacy)"
                if effective_disc_version == "v3":
                    effective_disc_version = "v2"
                if rank == 0:
                    print(
                        "Detected legacy RefineGAN checkpoint; switching vocoder to 'RefineGAN (Legacy)'."
                    )
            del ckpt
        except Exception as e:
            if rank == 0:
                print(f"Warning: Could not inspect G checkpoint for RefineGAN version: {e}")

    resume_d_path = latest_checkpoint_path(experiment_dir, "D_*.pth")
    resume_d_detected_disc = None
    saved_mrd_start_epoch = None
    inspect_d_path = (
        resume_d_path
        if resume_d_path
        else (
            pretrainD
            if pretrainD not in ("", "None") and os.path.isfile(pretrainD)
            else None
        )
    )
    if inspect_d_path:
        try:
            ckpt = torch.load(inspect_d_path, map_location="cpu", weights_only=True)
            sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else {}
            detected_disc = detect_disc_version(sd, effective_disc_version)
            if resume_d_path:
                resume_d_detected_disc = detected_disc
                if isinstance(ckpt, dict) and ckpt.get("mrd_start_epoch") is not None:
                    saved_mrd_start_epoch = int(ckpt["mrd_start_epoch"])
            if detected_disc != effective_disc_version:
                if rank == 0:
                    print(
                        f"Detected discriminator version '{detected_disc}' from checkpoint (was '{effective_disc_version}')."
                    )
                effective_disc_version = detected_disc
            del ckpt
        except Exception as e:
            if rank == 0:
                print(f"Warning: Could not inspect D checkpoint for discriminator version: {e}")

    if use_mrd_hybrid and effective_disc_version == "v2":
        effective_disc_version = "v2_mrd"
        if rank == 0:
            print(
                f"Enabling Hybrid Discriminator (v2 MPD + 3 MRD heads, warmup={mrd_warmup_epochs} epochs)."
            )
    elif not use_mrd_hybrid and effective_disc_version == "v2_mrd":
        if rank == 0:
            print(
                "Keeping Hybrid Discriminator ('v2_mrd') because the checkpoint already uses Hybrid MRD heads."
            )

    # Initialize models and optimizers
    from rvc.lib.algorithm.discriminators import MultiPeriodDiscriminator
    from rvc.lib.algorithm.synthesizers import Synthesizer

    net_g = Synthesizer(
        config.data.filter_length // 2 + 1,
        config.train.segment_size // config.data.hop_length,
        **config.model,
        use_f0=True,
        sr=config.data.sample_rate,
        vocoder=effective_vocoder,
        checkpointing=checkpointing,
        randomized=randomized,
        fp32_precision_guard=mixed_fp32_bf16,
    )

    net_d = MultiPeriodDiscriminator(
        config.model.use_spectral_norm,
        checkpointing=checkpointing,
        version=effective_disc_version,
        fp32_precision_guard=mixed_fp32_bf16,
    )

    if torch.cuda.is_available():
        net_g = net_g.cuda(device_id)
        net_d = net_d.cuda(device_id)
    else:
        net_g = net_g.to(device)
        net_d = net_d.to(device)

    if custom_learning_rate > 0:
        config.train.learning_rate = custom_learning_rate

    lr_scale = (
        compute_batch_lr_scale(batch_size, n_gpus) if auto_scale_lr else 1.0
    )
    scaled_learning_rate = config.train.learning_rate * lr_scale
    effective_lr_g = scaled_learning_rate * g_lr_coeff
    effective_lr_d = scaled_learning_rate * d_lr_coeff

    optim_g, optim_d = build_optimizers(
        net_g,
        net_d,
        optimizer_name=optimizer_name,
        learning_rate=scaled_learning_rate,
        betas=config.train.betas,
        eps=config.train.eps,
        g_lr_coeff=g_lr_coeff,
        d_lr_coeff=d_lr_coeff,
        train_dtype=train_dtype,
        use_fused=(device.type == "cuda" and not is_amd),
        g_dec_lr_mult=g_dec_lr_mult,
        g_emb_g_lr_mult=g_emb_g_lr_mult,
    )
    base_lrs_d = [group["lr"] for group in optim_d.param_groups]

    if rank == 0:
        mrd_lr_str = (
            f", lr_d_mrd={base_lrs_d[1]:.2e}" if len(base_lrs_d) > 1 else ""
        )
        optim_g_fused = bool(optim_g.defaults.get("fused", False))
        optim_d_fused = bool(optim_d.defaults.get("fused", False))
        print(
            f"Optimizer: {optimizer_name} (base_lr={config.train.learning_rate:.2e}, g_lr_coeff={g_lr_coeff}, d_lr_coeff={d_lr_coeff}) | "
            f"fused=(G:{optim_g_fused}, D:{optim_d_fused}) | "
            f"auto_scale_lr={auto_scale_lr} (scale={lr_scale:.3f}, lr_g={effective_lr_g:.2e}, lr_d={effective_lr_d:.2e}{mrd_lr_str}) | "
            f"Scheduler: {'CosineAnnealingLR' if use_cosine_lr else 'ExponentialLR'} "
            f"(warmup_epochs={warmup_epochs}, eta_min={cosine_eta_min}) | "
            f"EMA: {use_ema} (decay={ema_decay}, start_steps=200) | "
            f"grad_clip_g: {grad_clip_g}, grad_clip_d: {grad_clip_d}"
        )
    if multiscale_mel_loss:
        fn_mel_loss = MultiScaleMelSpectrogramLoss(sample_rate=config.data.sample_rate)
        print("Using Multi-Scale Mel loss function")
    else:
        fn_mel_loss = torch.nn.L1Loss()
        print("Using Single-Scale Mel loss function")

    # Wrap models with DDP for multi-gpu processing
    if n_gpus > 1 and device.type == "cuda" and dist.is_initialized():
        net_g = DDP(net_g, device_ids=[device_id])
        net_d = DDP(net_d, device_ids=[device_id])

    ema_g = (
        ModelEMA(net_g, decay=ema_decay, start_steps=200)
        if (use_ema and rank == 0)
        else None
    )

    if rank == 0 and mixed_fp32_bf16:
        print("Using Mixed Precision (FP32+BF16) for training.")
    elif rank == 0 and train_dtype == torch.bfloat16:
        print("Using BFloat16 for training.")
    elif rank == 0 and train_dtype == torch.float16:
        print("Using Float16 for training.")

    # Load checkpoint if available
    scaler_dict = {}
    resumed_from_ckpt = False
    print("Starting training...", flush=True)
    if resume_d_path and resume_g_path:
        try:
            _, _, _, epoch_str, scaler_dict = load_checkpoint(
                resume_d_path, net_d, optim_d
            )
            _, _, _, epoch_str, _ = load_checkpoint(
                resume_g_path, net_g, optim_g, ema=ema_g
            )
            epoch_str += 1
            global_step = (epoch_str - 1) * len(train_loader)
            resumed_from_ckpt = True
        except Exception as e:
            print(
                f"Error: Failed to resume from checkpoint (G='{resume_g_path}', D='{resume_d_path}'): {e}",
                flush=True,
            )
            sys.exit(1)
    elif resume_d_path or resume_g_path:
        print(
            f"Error: Incomplete checkpoint pair for resume (G='{resume_g_path}', D='{resume_d_path}'). "
            "Enable 'Fresh Training' (cleanup) or restore both G and D checkpoints.",
            flush=True,
        )
        sys.exit(1)
    else:
        epoch_str = 1
        global_step = 0

        if pretrainG not in ("", "None"):
            if rank == 0:
                print(f"Loaded pretrained (G) '{pretrainG}'")
            try:
                ckpt = torch.load(pretrainG, map_location="cpu", weights_only=True)[
                    "model"
                ]
                print(
                    f"Overriding the pretrain speaker embedding size to {spk_dim} speakers."
                )
                raw_g = net_g.module if hasattr(net_g, "module") else net_g
                target_emb = raw_g.emb_g.weight
                pretrain_emb = ckpt.get("emb_g.weight")
                if (
                    isinstance(pretrain_emb, torch.Tensor)
                    and pretrain_emb.ndim == 2
                    and pretrain_emb.shape[1] == target_emb.shape[1]
                    and pretrain_emb.shape[0] > 0
                ):
                    if spk_dim == 1:
                        ckpt["emb_g.weight"] = (
                            pretrain_emb.float()
                            .mean(dim=0, keepdim=True)
                            .to(dtype=target_emb.dtype)
                        )
                    elif spk_dim <= pretrain_emb.shape[0]:
                        ckpt["emb_g.weight"] = (
                            pretrain_emb[:spk_dim].to(dtype=target_emb.dtype).clone()
                        )
                    else:
                        mean_emb = pretrain_emb.float().mean(dim=0, keepdim=True)
                        std_emb = pretrain_emb.float().std(
                            dim=0, keepdim=True, unbiased=False
                        )
                        new_emb = mean_emb.repeat(spk_dim, 1)
                        new_emb[: pretrain_emb.shape[0]] = pretrain_emb.float()
                        extra = spk_dim - pretrain_emb.shape[0]
                        new_emb[pretrain_emb.shape[0] :] += (
                            torch.randn(extra, pretrain_emb.shape[1]) * std_emb * 1e-3
                        )
                        ckpt["emb_g.weight"] = new_emb.to(dtype=target_emb.dtype)
                else:
                    ckpt["emb_g.weight"] = target_emb.detach().clone()
                raw_g.load_state_dict(ckpt)
                del ckpt
            except Exception as e:
                print(
                    "The parameters of the pretrain model such as the sample rate or architecture do not match the selected model."
                )
                print(e)
                sys.exit(1)

        if pretrainD not in ("", "None"):
            if rank == 0:
                print(f"Loaded pretrained (D) '{pretrainD}'")
            try:
                ckpt = torch.load(pretrainD, map_location="cpu", weights_only=True)[
                    "model"
                ]
                d_module = net_d.module if hasattr(net_d, "module") else net_d
                if effective_disc_version == "v2_mrd" and not any(
                    k.startswith("discriminators.9.") for k in ckpt
                ):
                    incompatible = d_module.load_state_dict(ckpt, strict=False)
                    allowed_missing = (
                        "discriminators.9.",
                        "discriminators.10.",
                        "discriminators.11.",
                    )
                    bad_missing = [
                        k
                        for k in incompatible.missing_keys
                        if not k.startswith(allowed_missing)
                    ]
                    if incompatible.unexpected_keys or bad_missing:
                        raise RuntimeError(
                            f"Incompatible v2 pretrainD for v2_mrd: unexpected={incompatible.unexpected_keys}, missing={bad_missing}"
                        )
                    if rank == 0:
                        print(
                            "Loaded v2 pretrained (D) into Hybrid v2+MRD discriminator (MRD heads 9-11 initialized fresh)."
                        )
                else:
                    d_module.load_state_dict(ckpt)
                del ckpt
            except Exception as e:
                print(
                    "The parameters of the pretrain model such as the sample rate or architecture do not match the selected model."
                )
                print(e)
                sys.exit(1)

        if ema_g is not None:
            ema_g = ModelEMA(net_g, decay=ema_decay, start_steps=200)

    if effective_disc_version == "v2_mrd":
        if resumed_from_ckpt and resume_d_detected_disc == "v2":
            mrd_start_epoch = epoch_str
            if rank == 0:
                print(
                    f"Upgraded resumed v2 checkpoint to Hybrid v2+MRD at epoch {epoch_str}; "
                    f"starting MRD burn-in/warmup from epoch {mrd_start_epoch}."
                )
        elif saved_mrd_start_epoch is not None:
            mrd_start_epoch = saved_mrd_start_epoch
        else:
            mrd_start_epoch = 1
    else:
        mrd_start_epoch = 1

    active_compile_mode = None
    if use_torch_compile:
        has_triton = importlib.util.find_spec("triton") is not None
        if not has_triton:
            if rank == 0:
                print(
                    "Warning: torch.compile requires Triton, which is not installed; continuing in eager mode."
                )
        elif device.type == "cuda" and not is_amd and hasattr(net_d, "compile"):
            effective_compile_mode = torch_compile_mode
            if effective_compile_mode == "reduce-overhead" and (
                sys.platform == "win32" or checkpointing
            ):
                effective_compile_mode = "default"
                if rank == 0:
                    reason = "Windows" if sys.platform == "win32" else "gradient checkpointing"
                    print(
                        f"Warning: torch.compile mode='reduce-overhead' is not used with {reason}; "
                        "falling back to mode='default'."
                    )
            if effective_compile_mode == "reduce-overhead" and use_mrd_hybrid and rank == 0:
                print(
                    "torch.compile mode='reduce-overhead': Hybrid MRD spectrogram processing remains eager; "
                    "the rest of the compiled models use CUDA Graphs."
                )
            has_cxx = True
            if sys.platform != "win32":
                cxx_candidates = [
                    os.environ.get("CXX"),
                    "g++",
                    "clang++",
                    "c++",
                ]
                has_cxx = any(c and shutil.which(c) for c in cxx_candidates)
            if not has_cxx:
                if rank == 0:
                    print(
                        "Warning: torch.compile requires a C++ compiler (g++), which was not found. "
                        "Install it (e.g. `apt-get update && apt-get install -y g++`) to use torch.compile; continuing in eager mode."
                    )
            else:
                raw_g = net_g.module if hasattr(net_g, "module") else net_g
                raw_d = net_d.module if hasattr(net_d, "module") else net_d
                try:
                    if (
                        hasattr(torch, "_inductor")
                        and hasattr(torch._inductor, "config")
                        and hasattr(torch._inductor.config, "compile_threads")
                    ):
                        torch._inductor.config.compile_threads = min(
                            4, max(1, (os.cpu_count() or 4) // 2)
                        )
                    raw_g.dec.compile(mode=effective_compile_mode)
                    raw_d.compile(mode=effective_compile_mode)
                    active_compile_mode = effective_compile_mode
                    if rank == 0:
                        print(
                            f"Enabled targeted torch.compile (mode='{effective_compile_mode}') for net_g.dec and net_d."
                        )
                except Exception as e:
                    if rank == 0:
                        print(
                            f"Warning: Failed to enable torch.compile ({e}); continuing in eager mode."
                        )
        elif rank == 0:
            print(
                "Warning: torch.compile requested, but requires non-AMD CUDA and PyTorch 2.x; continuing in eager mode."
            )

    # Initialize schedulers
    scheduler_g, scheduler_d = build_schedulers(
        optim_g,
        optim_d,
        total_epoch=total_epoch,
        epoch_str=epoch_str,
        lr_decay=config.train.lr_decay,
        use_cosine_lr=use_cosine_lr,
        warmup_epochs=warmup_epochs,
        eta_min=cosine_eta_min,
        base_lr_g=[group["lr"] for group in optim_g.param_groups],
        base_lr_d=base_lrs_d,
        optimizer_name=optimizer_name,
    )

    use_scaler = device.type == "cuda" and train_dtype == torch.float16
    scaler = torch.amp.GradScaler(enabled=use_scaler)
    if len(scaler_dict) > 0:
        scaler.load_state_dict(scaler_dict)

    cache = {}
    # collect the reference audio for tensorboard evaluation
    if os.path.isfile(
        os.path.join(get_logs_dir(), "reference", embedder_name, "feats.npy")
    ):
        print("Using", embedder_name, "reference set for validation")
        max_ref_frames = 1000
        phone = np.load(
            os.path.join(get_logs_dir(), "reference", embedder_name, "feats.npy")
        )
        # expanding x2 to match pitch size
        phone = np.repeat(phone, 2, axis=0)[:max_ref_frames]
        phone_lengths = torch.LongTensor([phone.shape[0]]).to(device)
        phone = torch.FloatTensor(phone).unsqueeze(0).to(device)
        pitch_raw = np.load(
            os.path.join(get_logs_dir(), "reference", "pitch_coarse.npy")
        )[:-1][: phone.shape[1]]
        pitchf_raw = np.load(
            os.path.join(get_logs_dir(), "reference", "pitch_fine.npy")
        )[:-1][: phone.shape[1]]
        target_median_f0 = (
            estimate_dataset_median_f0(
                train_dataset.audiopaths_and_text, target_sid=0
            )
            if rank == 0
            else None
        )
        if target_median_f0 is not None:
            pitch_np, pitchf_np, shift_semitones, ref_median_f0 = (
                shift_reference_pitch(pitchf_raw, target_median_f0)
            )
            if ref_median_f0 is not None:
                print(
                    f"Auto-shifted reference F0 for validation: "
                    f"{ref_median_f0:.1f} Hz -> {target_median_f0:.1f} Hz "
                    f"({shift_semitones:+.2f} semitones)"
                )
        else:
            pitch_np, pitchf_np = pitch_raw, pitchf_raw
        # removed last frame to match features
        pitch = torch.LongTensor(pitch_np).unsqueeze(0).to(device)
        pitchf = torch.FloatTensor(pitchf_np).unsqueeze(0).to(device)
        sid = torch.LongTensor([0]).to(device)
        reference = (
            phone,
            phone_lengths,
            pitch,
            pitchf,
            sid,
        )
    else:
        print("No custom reference found, using a default audio sample for validation")
        info = next(iter(train_loader))
        phone, phone_lengths, pitch, pitchf, _, _, _, _, sid = info
        reference = (
            phone.to(device),
            phone_lengths.to(device),
            pitch.to(device),
            pitchf.to(device),
            sid.to(device),
        )

    async_io = AsyncTrainIO() if rank == 0 else None
    try:
        previous_alignment_stage = get_alignment_stage(epoch_str - 1, align_enc_q_epochs, align_flow_epochs)
        for epoch in range(epoch_str, total_epoch + 1):
            alignment_stage = get_alignment_stage(epoch, align_enc_q_epochs, align_flow_epochs)
            align_enc_q_this_epoch = alignment_stage == "enc_q"
            align_flow_this_epoch = alignment_stage == "flow"
            aligning_this_epoch = align_enc_q_this_epoch or align_flow_this_epoch
            freeze_g_this_epoch = (
                (not aligning_this_epoch)
                and freeze_g_epochs > 0
                and epoch <= freeze_g_epochs
            )
            raw_g = net_g.module if hasattr(net_g, "module") else net_g
            if aligning_this_epoch:
                allowed_prefixes = ("enc_q.",) if align_enc_q_this_epoch else ("enc_q.", "flow.")
                for name, p in raw_g.named_parameters():
                    p.requires_grad_(name.startswith(allowed_prefixes))
            elif previous_alignment_stage in ("enc_q", "flow"):
                for p in raw_g.parameters():
                    p.requires_grad_(True)
                optim_g.state.clear()
                if ema_g is not None:
                    ema_g.reset_from_model(net_g)
                if rank == 0:
                    ema_note = " and reset EMA" if ema_g is not None else ""
                    print("Alignment warmup finished; unfroze the full generator, reset optim_g state" + ema_note + ".", flush=True)
            if previous_alignment_stage == "enc_q" and align_flow_this_epoch:
                optim_g.state.clear()
                if rank == 0:
                    print("enc_q alignment finished; starting enc_q + flow alignment and reset optim_g state.", flush=True)
            previous_alignment_stage = alignment_stage
            train_and_evaluate(
                rank,
                epoch,
                config,
                [net_g, net_d],
                [optim_g, optim_d],
                [train_loader, None],
                [writer_eval],
                cache,
                custom_save_every_weights,
                custom_total_epoch,
                device,
                device_id,
                reference,
                fn_mel_loss,
                scaler,
                ema_g=ema_g,
                async_io=async_io,
                vocoder_name=effective_vocoder,
                disc_version_name=effective_disc_version,
                mrd_start_epoch=mrd_start_epoch,
                freeze_g=freeze_g_this_epoch,
                compile_mode=active_compile_mode,
                align_enc_q=align_enc_q_this_epoch,
                align_flow=align_flow_this_epoch,
                adv_rampup_epochs=adv_rampup_epochs,
                align_flow_epochs=align_flow_epochs,
            )

            if not freeze_g_this_epoch and not aligning_this_epoch:
                scheduler_g.step()
            scheduler_d.step()
    finally:
        if async_io is not None:
            async_io.shutdown()
        if writer_eval is not None:
            writer_eval.close()


def train_and_evaluate(
    rank,
    epoch,
    hps,
    nets,
    optims,
    loaders,
    writers,
    cache,
    custom_save_every_weights,
    custom_total_epoch,
    device,
    device_id,
    reference,
    fn_mel_loss,
    scaler,
    ema_g=None,
    async_io=None,
    vocoder_name=vocoder,
    disc_version_name=disc_version,
    mrd_start_epoch=1,
    freeze_g: bool = False,
    compile_mode: str = None,
    align_enc_q: bool = False,
    align_flow: bool = False,
    adv_rampup_epochs: int = 0,
    align_flow_epochs: int = 0,
):
    """
    Trains and evaluates the model for one epoch.

    Args:
        rank (int): Rank of the current process.
        epoch (int): Current epoch number.
        hps (Namespace): Hyperparameters.
        nets (list): List of models [net_g, net_d].
        optims (list): List of optimizers [optim_g, optim_d].
        loaders (list): List of dataloaders [train_loader, eval_loader].
        writers (list): List of TensorBoard writers [writer_eval].
        cache (list): List to cache data in GPU memory.
        use_cpu (bool): Whether to use CPU for training.
    """
    global global_step, lowest_value, loss_disc

    if rank == 0 and freeze_g:
        print(
            f"Freeze G (D-only warmup): epoch={epoch}/{freeze_g_epochs} - training Discriminator only."
        )
    adv_scale = compute_adv_scale(epoch, align_enc_q_epochs, align_flow_epochs, adv_rampup_epochs) if not (freeze_g or align_enc_q or align_flow) else 1.0
    if rank == 0 and (align_enc_q or align_flow):
        stage = "enc_q" if align_enc_q else "enc_q + flow"
        print(f"Alignment warmup ({stage}): epoch={epoch}; generator uses mel+kl only.")
    elif rank == 0 and adv_scale < 1.0:
        print(f"Adversarial/FM ramp-up: epoch={epoch}, adv_scale={adv_scale:.3f}.")

    if epoch == 1:
        lowest_value = {"step": 0, "value": float("inf"), "epoch": 0}

    net_g, net_d = nets
    optim_g, optim_d = optims
    train_loader = loaders[0] if loaders is not None else None
    if writers is not None:
        writer = writers[0]

    train_loader.batch_sampler.set_epoch(epoch)

    net_g.train()
    net_d.train()

    if disc_version_name == "v2_mrd":
        raw_d = net_d.module if hasattr(net_d, "module") else net_d
        num_base_disc = getattr(raw_d, "num_base_discriminators", 9)
        num_mrd_disc = getattr(raw_d, "num_mrd_discriminators", 3)
        steps_per_epoch = max(1, len(train_loader))
        total_train_steps = max(1, custom_total_epoch * steps_per_epoch)
        mrd_start_step = max(0, (mrd_start_epoch - 1) * steps_per_epoch)
        mrd_elapsed_steps = max(0, global_step - mrd_start_step)
        if mrd_warmup_epochs <= 0:
            eff_burnin_steps = 0
            eff_ramp_steps = 0
            mrd_progress = 1.0
            mrd_phase = "active"
        else:
            burnin_epochs = mrd_warmup_epochs // 2 if mrd_warmup_epochs >= 2 else 0
            ramp_epochs = max(1, mrd_warmup_epochs - burnin_epochs)
            max_warmup_steps = max(2, int(total_train_steps * 0.4))
            eff_burnin_steps = (
                min(max(150, burnin_epochs * steps_per_epoch), 600, max_warmup_steps // 2)
                if burnin_epochs > 0
                else 0
            )
            eff_ramp_steps = min(
                max(150, ramp_epochs * steps_per_epoch),
                600,
                max(1, max_warmup_steps - eff_burnin_steps),
            )
            if eff_burnin_steps > 0 and mrd_elapsed_steps < eff_burnin_steps:
                mrd_progress = 0.0
                mrd_phase = "burn-in (D-only)"
            else:
                mrd_progress = min(
                    1.0,
                    (mrd_elapsed_steps - eff_burnin_steps + steps_per_epoch)
                    / float(eff_ramp_steps),
                )
                mrd_phase = "ramp" if mrd_progress < 1.0 else "active"
        mrd_fm_w = mrd_weight * mrd_progress
        mrd_adv_w = min(1.0, mrd_weight * 1.5) * mrd_progress
        g_fm_weights = [1.0] * num_base_disc + [mrd_fm_w] * num_mrd_disc
        g_adv_weights = [1.0] * num_base_disc + [mrd_adv_w] * num_mrd_disc
        skip_mrd_for_g = mrd_progress == 0.0
        total_mrd_warmup_steps = eff_burnin_steps + eff_ramp_steps
        if rank == 0 and (
            mrd_progress < 1.0
            or (
                total_mrd_warmup_steps > 0
                and mrd_elapsed_steps < total_mrd_warmup_steps + steps_per_epoch
            )
        ):
            print(
                f"Hybrid MRD {mrd_phase}: epoch={epoch}, mrd_step={mrd_elapsed_steps}/{total_mrd_warmup_steps}, "
                f"mrd_fm_w={mrd_fm_w:.3f}, mrd_adv_w={mrd_adv_w:.3f}"
            )
    else:
        g_fm_weights = None
        g_adv_weights = None
        skip_mrd_for_g = False

    use_amp = device.type == "cuda" and (
        train_dtype == torch.bfloat16 or train_dtype == torch.float16
    )
    amp_device_type = "cuda" if device.type == "cuda" else "cpu"

    # Data caching (per-sample on GPU so DistributedBucketSampler still re-shuffles batches every epoch)
    if device.type == "cuda" and cache_data_in_gpu:
        if not cache:
            unique_indices = sorted(
                {idx for bucket in train_loader.batch_sampler.buckets for idx in bucket}
            )
            for idx in unique_indices:
                sample = train_loader.dataset[idx]
                if sample[0] is None:
                    _, wav, phone, pitch, pitchf, dv = sample
                    wav_gpu, phone_gpu, pitch_gpu, pitchf_gpu, dv_gpu = (
                        tensor.cuda(device_id, non_blocking=True)
                        for tensor in (wav, phone, pitch, pitchf, dv)
                    )
                    with torch.no_grad():
                        spec = spectrogram_torch(
                            wav_gpu,
                            config.data.filter_length,
                            config.data.hop_length,
                            config.data.win_length,
                            center=False,
                        ).squeeze(0)
                    cache[idx] = (
                        spec,
                        wav_gpu,
                        phone_gpu,
                        pitch_gpu,
                        pitchf_gpu,
                        dv_gpu,
                    )
                else:
                    cache[idx] = tuple(
                        tensor.cuda(device_id, non_blocking=True) for tensor in sample
                    )
        data_iterator = (
            (
                batch_idx,
                train_loader.collate_fn([cache[idx] for idx in batch_indices]),
            )
            for batch_idx, batch_indices in enumerate(train_loader.batch_sampler)
        )
    else:
        data_iterator = enumerate(train_loader)

    epoch_recorder = EpochRecorder()
    num_batches = max(1, len(train_loader))
    uses_cudagraphs = compile_mode == "reduce-overhead"
    mark_cudagraph_step_begin = (
        torch.compiler.cudagraph_mark_step_begin
        if (
            uses_cudagraphs
            and device.type == "cuda"
            and hasattr(torch, "compiler")
            and hasattr(torch.compiler, "cudagraph_mark_step_begin")
        )
        else None
    )
    # Keep machine-readable counters in the live bar so both terminal capture
    # and the desktop job stream can track batches without separate log rows.
    with tqdm(
        total=num_batches,
        desc=f"epoch={epoch} | step={global_step}",
        bar_format="{desc} | {percentage:3.0f}%|{bar}| batch={n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
        leave=False,
        mininterval=0.5,
        maxinterval=10.0,
        dynamic_ncols=True,
        disable=rank != 0,
    ) as pbar:
        for batch_idx, info in data_iterator:
            if device.type == "cuda" and not cache_data_in_gpu:
                info = [
                    tensor.cuda(device_id, non_blocking=True)
                    if tensor is not None
                    else None
                    for tensor in info
                ]
            elif device.type != "cuda":
                info = [tensor.to(device) if tensor is not None else None for tensor in info]
            # else iterator is going thru a cached list with a device already assigned

            (
                phone,
                phone_lengths,
                pitch,
                pitchf,
                spec,
                spec_lengths,
                wave,
                wave_lengths,
                sid,
            ) = info

            if spec is None:
                with torch.no_grad():
                    spec = spectrogram_torch(
                        wave.squeeze(1),
                        config.data.filter_length,
                        config.data.hop_length,
                        config.data.win_length,
                        center=False,
                    )

            if mark_cudagraph_step_begin is not None:
                mark_cudagraph_step_begin()

            with torch.amp.autocast(
                device_type="cuda", enabled=use_amp, dtype=train_dtype
            ):
                # Forward pass
                if freeze_g:
                    if (
                        uses_cudagraphs
                        and hasattr(torch, "compiler")
                        and hasattr(torch.compiler, "set_stance")
                    ):
                        stance_context = torch.compiler.set_stance("force_eager")
                    else:
                        stance_context = None
                    if stance_context is not None:
                        with stance_context, torch.no_grad():
                            model_output = net_g(
                                phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid
                            )
                    else:
                        with torch.no_grad():
                            model_output = net_g(
                                phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid
                            )
                elif (
                    (align_enc_q or align_flow)
                    and uses_cudagraphs
                    and hasattr(torch, "compiler")
                    and hasattr(torch.compiler, "set_stance")
                ):
                    with torch.compiler.set_stance("force_eager"):
                        model_output = net_g(
                            phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid
                        )
                else:
                    model_output = net_g(
                        phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid
                    )
                y_hat, ids_slice, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = (
                    model_output
                )
                # slice of the original waveform to match a generate slice
                if randomized:
                    wave = commons.slice_segments(
                        wave,
                        ids_slice * config.data.hop_length,
                        config.train.segment_size,
                        dim=3,
                    )
            for _ in range(d_step_per_g_step):  # default x1
                with torch.amp.autocast(
                    device_type="cuda", enabled=use_amp, dtype=train_dtype
                ):
                    y_d_hat_r, y_d_hat_g, _, _ = net_d(
                        wave, y_hat.detach(), return_fmap=False
                    )
                with torch.amp.autocast(
                    device_type=amp_device_type, enabled=False
                ):
                    loss_disc, _, _ = discriminator_loss(y_d_hat_r, y_d_hat_g)
                # Discriminator backward and update
                optim_d.zero_grad(set_to_none=True)
                if train_dtype == torch.float16:
                    scaler.scale(loss_disc).backward()
                    scaler.unscale_(optim_d)
                    if grad_clip_d > 0:
                        grad_norm_d = torch.nn.utils.clip_grad_norm_(
                            net_d.parameters(), grad_clip_d
                        ).detach()
                    else:
                        grad_norm_d = commons.grad_norm_tensor(net_d.parameters())
                    scaler.step(optim_d)
                else:
                    loss_disc.backward()
                    if grad_clip_d > 0:
                        grad_norm_d = torch.nn.utils.clip_grad_norm_(
                            net_d.parameters(), grad_clip_d
                        ).detach()
                    else:
                        grad_norm_d = commons.grad_norm_tensor(net_d.parameters())
                    optim_d.step()

            if not freeze_g:
                net_d.requires_grad_(False)

            if not freeze_g:
                if align_enc_q or align_flow:
                    raw_g = net_g.module if hasattr(net_g, "module") else net_g
                    with torch.amp.autocast(device_type=amp_device_type, enabled=False):
                        if multiscale_mel_loss:
                            loss_mel = (
                                fn_mel_loss(wave.float(), y_hat.float())
                                * config.train.c_mel
                                / 3.0
                            )
                        else:
                            wave_mel = mel_spectrogram_torch(
                                wave.float().squeeze(1), config.data.filter_length,
                                config.data.n_mel_channels, config.data.sample_rate,
                                config.data.hop_length, config.data.win_length,
                                config.data.mel_fmin, config.data.mel_fmax,
                            )
                            y_hat_mel = mel_spectrogram_torch(
                                y_hat.float().squeeze(1), config.data.filter_length,
                                config.data.n_mel_channels, config.data.sample_rate,
                                config.data.hop_length, config.data.win_length,
                                config.data.mel_fmin, config.data.mel_fmax,
                            )
                            loss_mel = fn_mel_loss(wave_mel, y_hat_mel) * config.train.c_mel
                        loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * config.train.c_kl
                        loss_fm = torch.zeros((), device=device)
                        loss_gen = torch.zeros((), device=device)
                        loss_gen_all = loss_mel + loss_kl
                    grad_params_g = [p for name, p in raw_g.named_parameters() if name.startswith(("enc_q.", "flow."))] if align_flow else raw_g.enc_q.parameters()
                else:
                    with torch.amp.autocast(
                        device_type="cuda", enabled=use_amp, dtype=train_dtype
                    ):
                        # Generator backward and update
                        _, y_d_hat_g, fmap_r, fmap_g = net_d(
                            wave, y_hat, detach_real=True, skip_mrd=skip_mrd_for_g
                        )

                    with torch.amp.autocast(device_type=amp_device_type, enabled=False):
                        if multiscale_mel_loss:
                            loss_mel = (
                                fn_mel_loss(wave.float(), y_hat.float())
                                * config.train.c_mel
                                / 3.0
                            )
                        else:
                            wave_mel = mel_spectrogram_torch(
                                wave.float().squeeze(1),
                                config.data.filter_length,
                                config.data.n_mel_channels,
                                config.data.sample_rate,
                                config.data.hop_length,
                                config.data.win_length,
                                config.data.mel_fmin,
                                config.data.mel_fmax,
                            )
                            y_hat_mel = mel_spectrogram_torch(
                                y_hat.float().squeeze(1),
                                config.data.filter_length,
                                config.data.n_mel_channels,
                                config.data.sample_rate,
                                config.data.hop_length,
                                config.data.win_length,
                                config.data.mel_fmin,
                                config.data.mel_fmax,
                            )
                            loss_mel = fn_mel_loss(wave_mel, y_hat_mel) * config.train.c_mel
                        loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * config.train.c_kl
                        loss_fm = feature_loss(fmap_r, fmap_g, weights=g_fm_weights)
                        loss_gen, _ = generator_loss(y_d_hat_g, weights=g_adv_weights)
                        adv_scale = compute_adv_scale(epoch, align_enc_q_epochs, align_flow_epochs, adv_rampup_epochs)
                        loss_gen_all = adv_scale * (loss_gen + loss_fm) + loss_mel + loss_kl
                    grad_params_g = net_g.parameters()

                optim_g.zero_grad(set_to_none=True)
                g_step_applied = True
                if train_dtype == torch.float16:
                    def _get_optim_step(optim):
                        for group in optim.param_groups:
                            for p in group["params"]:
                                if p.grad is not None:
                                    state = optim.state.get(p)
                                    if state and "step" in state:
                                        step_val = state["step"]
                                        return (
                                            int(step_val.item())
                                            if torch.is_tensor(step_val)
                                            else int(step_val)
                                        )
                                    return 0
                        return 0

                    scaler.scale(loss_gen_all).backward()
                    scaler.unscale_(optim_g)
                    if grad_clip_g > 0:
                        grad_norm_g = torch.nn.utils.clip_grad_norm_(
                            grad_params_g, grad_clip_g
                        ).detach()
                    else:
                        grad_norm_g = commons.grad_norm_tensor(grad_params_g)
                    g_step_before = _get_optim_step(optim_g)
                    scaler.step(optim_g)
                    g_step_after = _get_optim_step(optim_g)
                    scaler.update()
                    g_step_applied = g_step_after > g_step_before
                else:
                    loss_gen_all.backward()
                    if grad_clip_g > 0:
                        grad_norm_g = torch.nn.utils.clip_grad_norm_(
                            grad_params_g, grad_clip_g
                        ).detach()
                    else:
                        grad_norm_g = commons.grad_norm_tensor(grad_params_g)
                    optim_g.step()

                if ema_g is not None and g_step_applied and not (align_enc_q or align_flow):
                    ema_g.update(net_g, step=global_step + 1)

                net_d.requires_grad_(True)
            elif train_dtype == torch.float16:
                scaler.update()

            global_step += 1

            # queue for rolling losses over 50 steps
            avg_losses["grad_d_50"].append(grad_norm_d)
            avg_losses["disc_loss_50"].append(loss_disc.detach())
            if not freeze_g:
                avg_losses["grad_g_50"].append(grad_norm_g)
                avg_losses["adv_loss_50"].append(loss_gen.detach())
                avg_losses["fm_loss_50"].append(loss_fm.detach())
                avg_losses["kl_loss_50"].append(loss_kl.detach())
                avg_losses["mel_loss_50"].append(loss_mel.detach())
                avg_losses["gen_loss_50"].append(loss_gen_all.detach())

            if rank == 0 and global_step % 50 == 0:
                # logging rolling averages
                scalar_dict = {
                    "grad_avg_50/norm_d": torch.mean(
                        torch.stack(list(avg_losses["grad_d_50"]))
                    ).item(),
                    "loss_avg_50/d/adv": torch.mean(
                        torch.stack(list(avg_losses["disc_loss_50"]))
                    ).item(),
                }
                if avg_losses["gen_loss_50"]:
                    scalar_dict.update({
                        "grad_avg_50/norm_g": torch.mean(
                            torch.stack(list(avg_losses["grad_g_50"]))
                        ).item(),
                        "loss_avg_50/g/adv": torch.mean(
                            torch.stack(list(avg_losses["adv_loss_50"]))
                        ).item(),
                        "loss_avg_50/g/fm": torch.mean(
                            torch.stack(list(avg_losses["fm_loss_50"]))
                        ).item(),
                        "loss_avg_50/g/kl": torch.mean(
                            torch.stack(list(avg_losses["kl_loss_50"]))
                        ).item(),
                        "loss_avg_50/g/mel": torch.mean(
                            torch.stack(list(avg_losses["mel_loss_50"]))
                        ).item(),
                        "loss_avg_50/g/total": torch.mean(
                            torch.stack(list(avg_losses["gen_loss_50"]))
                        ).item(),
                    })
                if not freeze_g and len(avg_losses["mel_loss_50"]) >= 50:
                    mel_50 = scalar_dict["loss_avg_50/g/mel"]
                    if mel_50 < lowest_value["value"]:
                        lowest_value = {
                            "step": global_step,
                            "value": mel_50,
                            "epoch": epoch,
                        }
                if async_io is not None:
                    async_io.submit_tb_scalars(
                        writer=writer,
                        global_step=global_step,
                        scalars=scalar_dict,
                    )
                else:
                    summarize(
                        writer=writer,
                        global_step=global_step,
                        scalars=scalar_dict,
                    )

            pbar.set_description_str(
                f"epoch={epoch} | step={global_step}",
                refresh=False,
            )
            pbar.update(1)
        # Show the final batch even when an epoch finishes before mininterval.
        pbar.refresh()
    # end of tqdm

    # Logging and checkpointing
    if rank == 0:
        is_final_epoch = epoch >= custom_total_epoch
        should_log_images = (
            epoch == 1 or epoch % save_every_epoch == 0 or is_final_epoch
        )

        if should_log_images:
            # used for tensorboard chart - all/mel
            mel = spec_to_mel_torch(
                spec,
                config.data.filter_length,
                config.data.n_mel_channels,
                config.data.sample_rate,
                config.data.mel_fmin,
                config.data.mel_fmax,
            )
            # used for tensorboard chart - slice/mel_org
            if randomized:
                y_mel = commons.slice_segments(
                    mel,
                    ids_slice,
                    config.train.segment_size // config.data.hop_length,
                    dim=3,
                )
            else:
                y_mel = mel
            # used for tensorboard chart - slice/mel_gen
            y_hat_mel = mel_spectrogram_torch(
                y_hat.float().squeeze(1),
                config.data.filter_length,
                config.data.n_mel_channels,
                config.data.sample_rate,
                config.data.hop_length,
                config.data.win_length,
                config.data.mel_fmin,
                config.data.mel_fmax,
            )
            image_arrays = {
                "slice/mel_org": y_mel[0].detach().cpu().numpy(),
                "slice/mel_gen": y_hat_mel[0].detach().cpu().numpy(),
                "all/mel": mel[0].detach().cpu().numpy(),
            }
        else:
            image_arrays = {}

        lr = optim_g.param_groups[0]["lr"]
        lr_d = optim_d.param_groups[0]["lr"]

        scalar_dict = {
            "loss/d/adv": float(loss_disc.detach().item()),
            "learning_rate": float(lr),
            "learning_rate_d": float(lr_d),
            "loss/g/adv_scale": float(adv_scale),
            "grad/norm_d": float(grad_norm_d.detach().item()),
        }
        if not freeze_g:
            scalar_dict.update({
                "loss/g/total": float(loss_gen_all.detach().item()),
                "grad/norm_g": float(grad_norm_g.detach().item()),
                "loss/g/adv": float(loss_gen.detach().item()),
                "loss/g/fm": float(loss_fm.detach().item()),
                "loss/g/mel": float(loss_mel.detach().item()),
                "loss/g/kl": float(loss_kl.detach().item()),
            })

        audio_dict = {}
        if epoch % save_every_epoch == 0:
            was_training = net_g.training
            net_g.eval()
            stance_ctx = (
                torch.compiler.set_stance("force_eager")
                if (
                    use_torch_compile
                    and hasattr(torch, "compiler")
                    and hasattr(torch.compiler, "set_stance")
                )
                else contextlib.nullcontext()
            )
            try:
                with stance_ctx:
                    with torch.amp.autocast(
                        device_type="cuda", enabled=use_amp, dtype=train_dtype
                    ):
                        with torch.no_grad():
                            if ema_g is not None:
                                with ema_g.average_parameters(net_g):
                                    if hasattr(net_g, "module"):
                                        o, *_ = net_g.module.infer(*reference)
                                    else:
                                        o, *_ = net_g.infer(*reference)
                            else:
                                if hasattr(net_g, "module"):
                                    o, *_ = net_g.module.infer(*reference)
                                else:
                                    o, *_ = net_g.infer(*reference)
                audio_out = o[0, :, :].detach().cpu()
                del o
            finally:
                if was_training:
                    net_g.train()
            audio_dict = {f"gen/audio_{global_step:07d}": audio_out}

        if async_io is not None:
            async_io.submit_tb(
                writer=writer,
                global_step=global_step,
                scalars=scalar_dict,
                image_arrays=image_arrays,
                audios=audio_dict,
                audio_sample_rate=config.data.sample_rate,
                allow_skip_images=not should_log_images,
            )
        else:
            image_dict = {
                k: plot_spectrogram_to_numpy(arr) for k, arr in image_arrays.items()
            }
            summarize(
                writer=writer,
                global_step=global_step,
                images=image_dict,
                scalars=scalar_dict,
                audios=audio_dict,
                audio_sample_rate=config.data.sample_rate,
            )

    # Save checkpoint
    model_add = []
    model_del = []
    done = False

    if rank == 0:
        # Print training progress
        mel_window = list(avg_losses["mel_loss_50"])
        current_mel_avg = (
            round(torch.mean(torch.stack(mel_window)).item(), 3)
            if mel_window
            else None
        )

        record = f"{model_name} | epoch={epoch} | step={global_step} | {epoch_recorder.record()}"
        if current_mel_avg is not None:
            if len(mel_window) >= 50:
                record += f" | mel_50={current_mel_avg}"
            else:
                record += f" | mel_avg({len(mel_window)})={current_mel_avg}"
        if lowest_value["step"] > 0:
            record += (
                f" | best_mel_50={round(lowest_value['value'], 3)}"
                f" (epoch {lowest_value['epoch']}, step {lowest_value['step']})"
            )
        if freeze_g:
            record += (
                f" | [D-only warmup {epoch}/{freeze_g_epochs}]"
                f" | d_loss={round(loss_disc.detach().item(), 3)}"
            )
        if align_enc_q or align_flow:
            stage_name = "enc_q" if align_enc_q else "enc_q+flow"
            record += f" | [{stage_name} align epoch={epoch}]"
            record += (
                f" | mel_loss={round(loss_mel.detach().item(), 3)}"
                f" | kl_loss={round(loss_kl.detach().item(), 3)}"
            )
        print(record, flush=True)

        # Save weights every N epochs
        if epoch % save_every_epoch == 0 and custom_save_every_weights:
            model_add.append(
                os.path.join(
                    experiment_dir, f"{model_name}_{epoch}e_{global_step}s.pth"
                )
            )

        # Check completion
        if epoch >= custom_total_epoch:
            gen_loss = scalar_dict.get("loss/g/total")
            if gen_loss is None:
                print(
                    f"Training has been successfully completed with {epoch} epoch, {global_step} steps and {round(scalar_dict['loss/d/adv'], 3)} loss disc (G frozen).",
                    flush=True,
                )
            else:
                print(
                    f"Training has been successfully completed with {epoch} epoch, {global_step} steps and {round(gen_loss, 3)} loss gen.",
                    flush=True,
                )
            if lowest_value["step"] > 0:
                print(
                    f"Lowest loss_avg_50/g/mel: {round(lowest_value['value'], 3)} at epoch {lowest_value['epoch']}, step {lowest_value['step']}",
                    flush=True,
                )
            elif current_mel_avg is not None:
                print(
                    f"Final rolling mel loss ({len(mel_window)} steps): {current_mel_avg}",
                    flush=True,
                )
            # Final model
            model_add.append(
                os.path.join(
                    experiment_dir, f"{model_name}_{epoch}e_{global_step}s.pth"
                )
            )
            done = True

        if epoch % save_every_epoch == 0 or model_add or model_del:
            if async_io is not None:
                async_io.wait_saves()

            ckpt_jobs = []
            if epoch % save_every_epoch == 0:
                checkpoint_suffix = (
                    f"{2333333 if save_only_latest else global_step}.pth"
                )
                ckpt_jobs.append(
                    (
                        build_checkpoint_snapshot(
                            net_g,
                            optim_g,
                            config.train.learning_rate,
                            epoch,
                            scaler,
                            ema=ema_g,
                        ),
                        os.path.join(experiment_dir, "G_" + checkpoint_suffix),
                    )
                )
                ckpt_jobs.append(
                    (
                        build_checkpoint_snapshot(
                            net_d,
                            optim_d,
                            config.train.learning_rate,
                            epoch,
                            scaler,
                            mrd_start_epoch=(
                                mrd_start_epoch if disc_version_name == "v2_mrd" else None
                            ),
                        ),
                        os.path.join(experiment_dir, "D_" + checkpoint_suffix),
                    )
                )

            export_ckpt = None
            if model_add:
                raw_export_ckpt = (
                    ema_g.export_state_dict(net_g)
                    if ema_g is not None
                    else (
                        net_g.module.state_dict()
                        if hasattr(net_g, "module")
                        else net_g.state_dict()
                    )
                )
                export_ckpt = snapshot_to_cpu(raw_export_ckpt)

            def _run_save_jobs(
                jobs, del_paths, add_paths, export_state, save_epoch, save_step
            ):
                for snapshot, ckpt_path in jobs:
                    write_checkpoint_snapshot(snapshot, ckpt_path)
                for m in del_paths:
                    os.remove(m)
                if add_paths:
                    for m in add_paths:
                        if not os.path.exists(m):
                            extract_model(
                                ckpt=export_state,
                                sr=config.data.sample_rate,
                                name=model_name,
                                model_path=m,
                                epoch=save_epoch,
                                step=save_step,
                                hps=hps,
                                vocoder=vocoder_name,
                            )

            if async_io is not None:
                async_io.submit_save(
                    _run_save_jobs,
                    ckpt_jobs,
                    list(model_del),
                    list(model_add),
                    export_ckpt,
                    epoch,
                    global_step,
                )
            else:
                _run_save_jobs(
                    ckpt_jobs,
                    list(model_del),
                    list(model_add),
                    export_ckpt,
                    epoch,
                    global_step,
                )

        if done:
            if async_io is not None:
                async_io.shutdown()
            if writer is not None:
                writer.close()
            # Clean-up process IDs from config.json
            pid_file_path = os.path.join(experiment_dir, "config.json")
            with open(pid_file_path, "r", encoding="utf-8") as pid_file:
                pid_data = json.load(pid_file)
            with open(pid_file_path, "w") as pid_file:
                pid_data.pop("process_pids", None)
                json.dump(pid_data, pid_file, indent=4)
            print(f"Model {model_name} trained successfully.")
            os._exit(0)


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn")
    main()
