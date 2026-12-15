import bisect
import json
import os
import shutil
import sys
import tarfile
import zipfile
from multiprocessing import cpu_count

import gradio as gr

from assets.i18n.i18n import I18nAuto
from assets.app_shell import step_card
from core import (
    run_extract_script,
    run_index_script,
    run_preprocess_script,
    run_prerequisites_script,
    run_train_script,
)
from rvc.configs.config import get_gpu_info, get_number_of_gpus, max_vram_gpu
from rvc.lib.utils import format_title
from tabs.settings.sections.restart import stop_train

i18n = I18nAuto()
now_dir = os.getcwd()
sys.path.append(now_dir)


sup_audioext = {
    "wav",
    "mp3",
    "flac",
    "ogg",
    "opus",
    "m4a",
    "mp4",
    "aac",
    "alac",
    "wma",
    "aiff",
    "webm",
    "ac3",
}

# Custom Pretraineds
pretraineds_custom_path = os.path.join(
    now_dir, "rvc", "models", "pretraineds", "custom"
)

pretraineds_custom_path_relative = os.path.relpath(pretraineds_custom_path, now_dir)

custom_embedder_root = os.path.join(
    now_dir, "rvc", "models", "embedders", "embedders_custom"
)
custom_embedder_root_relative = os.path.relpath(custom_embedder_root, now_dir)

os.makedirs(custom_embedder_root, exist_ok=True)
os.makedirs(pretraineds_custom_path_relative, exist_ok=True)


def get_pretrained_list(suffix):
    return [
        os.path.join(dirpath, filename)
        for dirpath, _, filenames in os.walk(pretraineds_custom_path_relative)
        for filename in filenames
        if filename.endswith(".pth") and suffix in filename
    ]


pretraineds_list_d = get_pretrained_list("D")
pretraineds_list_g = get_pretrained_list("G")


def refresh_custom_pretraineds():
    return (
        {
            "choices": path_choices(sorted(get_pretrained_list("G"))),
            "__type__": "update",
        },
        {
            "choices": path_choices(sorted(get_pretrained_list("D"))),
            "__type__": "update",
        },
    )


# Dataset Creator
datasets_path = os.path.join(now_dir, "assets", "datasets")

if not os.path.exists(datasets_path):
    os.makedirs(datasets_path)

datasets_path_relative = os.path.relpath(datasets_path, now_dir)

sup_archiveext = (".tar.gz", ".tgz", ".zip", ".tar")


def _is_supported_archive(filename):
    return filename.lower().endswith(sup_archiveext)


def _archive_stem(filename):
    lower = filename.lower()
    if lower.endswith(".tar.gz"):
        return filename[:-7]
    return os.path.splitext(filename)[0]


def get_datasets_list():
    return [
        dirpath
        for dirpath, _, filenames in os.walk(datasets_path_relative)
        if any(filename.endswith(tuple(sup_audioext)) for filename in filenames)
    ]


def get_dataset_archives_list():
    return sorted(
        os.path.join(dirpath, filename)
        for dirpath, _, filenames in os.walk(datasets_path_relative)
        for filename in filenames
        if _is_supported_archive(filename)
    )


def refresh_datasets():
    return {"choices": path_choices(sorted(get_datasets_list())), "__type__": "update"}


def _decode_zip_filename(info):
    if info.flag_bits & 0x800:
        return info.filename
    raw = info.filename.encode("cp437", errors="replace")
    for encoding in ("utf-8", "gbk"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return info.filename


def _is_ignored_archive_member(parts):
    if not parts:
        return True
    if any(part == "__MACOSX" for part in parts):
        return True
    basename = parts[-1]
    return basename == ".DS_Store" or basename.startswith("._")


def _parse_archive_parts(member_name):
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or os.path.splitdrive(normalized)[0]:
        raise ValueError(f"Unsafe archive entry path: {member_name}")
    parts = tuple(part for part in normalized.split("/") if part and part != ".")
    if any(part == ".." for part in parts):
        raise ValueError(f"Unsafe archive entry path: {member_name}")
    return parts


def _find_extracted_dataset_dir(target_dir):
    audio_exts = tuple(f".{ext}" for ext in sup_audioext)
    if any(
        entry.is_file() and entry.name.lower().endswith(audio_exts)
        for entry in os.scandir(target_dir)
    ):
        return os.path.relpath(target_dir, now_dir)
    for dirpath, dirnames, filenames in os.walk(target_dir):
        dirnames.sort()
        if any(filename.lower().endswith(audio_exts) for filename in filenames):
            return os.path.relpath(dirpath, now_dir)
    return os.path.relpath(target_dir, now_dir)


def _extract_entries(entries, target_dir, open_stream):
    if not entries:
        raise ValueError("The archive does not contain any extractable files.")

    first_parts = {parts[0] for parts, _ in entries}
    strip_root = len(first_parts) == 1 and all(len(parts) >= 2 for parts, _ in entries)

    extracted_count = 0
    for parts, member in entries:
        rel_parts = parts[1:] if strip_root else parts
        if not rel_parts:
            continue
        dest_path = os.path.abspath(os.path.join(target_dir, *rel_parts))
        if os.path.commonpath([target_dir, dest_path]) != target_dir:
            raise ValueError(f"Unsafe archive destination path: {'/'.join(parts)}")
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        with open_stream(member) as src, open(dest_path, "wb") as dst:
            shutil.copyfileobj(src, dst)
        extracted_count += 1

    if extracted_count == 0:
        raise ValueError("The archive does not contain any extractable files.")
    return extracted_count


def _extract_archive_to_dataset(archive_path, target_name=None):
    if not os.path.isfile(archive_path) or not _is_supported_archive(archive_path):
        raise ValueError(f"Unsupported archive file: {archive_path}")

    raw_name = (target_name or "").strip() or _archive_stem(
        os.path.basename(archive_path)
    )
    folder_name = format_title(raw_name)
    if not folder_name or folder_name in (".", ".."):
        folder_name = "dataset"

    datasets_root_abs = os.path.abspath(datasets_path)
    target_dir = os.path.abspath(os.path.join(datasets_root_abs, folder_name))
    if (
        os.path.commonpath([datasets_root_abs, target_dir]) != datasets_root_abs
        or target_dir == datasets_root_abs
    ):
        raise ValueError(f"Invalid dataset folder name: {folder_name}")

    os.makedirs(target_dir, exist_ok=True)

    lower = archive_path.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            entries = []
            for info in zf.infolist():
                if info.is_dir():
                    continue
                parts = _parse_archive_parts(_decode_zip_filename(info))
                if _is_ignored_archive_member(parts):
                    continue
                entries.append((parts, info))
            extracted_count = _extract_entries(entries, target_dir, zf.open)
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            entries = []
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                parts = _parse_archive_parts(member.name)
                if _is_ignored_archive_member(parts):
                    continue
                entries.append((parts, member))

            def _open_tar_member(member):
                stream = tf.extractfile(member)
                if stream is None:
                    raise ValueError(f"Unable to read archive entry: {member.name}")
                return stream

            extracted_count = _extract_entries(entries, target_dir, _open_tar_member)

    return _find_extracted_dataset_dir(target_dir), extracted_count


def extract_dataset_archive(archive_path, delete_archive=False):
    if not archive_path:
        gr.Warning(i18n("Please select a dataset archive to extract."))
        return gr.update(), gr.update()

    datasets_root_abs = os.path.abspath(datasets_path)
    abs_archive = os.path.abspath(os.path.join(now_dir, archive_path))
    if (
        os.path.commonpath([datasets_root_abs, abs_archive]) != datasets_root_abs
        or not os.path.isfile(abs_archive)
    ):
        gr.Warning(i18n("Failed to extract archive."))
        return gr.update(), gr.update(
            choices=path_choices(get_dataset_archives_list()),
            value=None,
        )

    try:
        rel_dir, extracted_count = _extract_archive_to_dataset(abs_archive)
        if delete_archive:
            os.remove(abs_archive)
    except Exception as exc:
        print(f"An error occurred extracting dataset archive: {exc}")
        gr.Warning(f"{i18n('Failed to extract archive.')} {exc}")
        return gr.update(), gr.update()

    datasets = sorted(get_datasets_list())
    archives = get_dataset_archives_list()
    selected_dataset = rel_dir if rel_dir in datasets else None
    gr.Info(f"{i18n('Archive extracted successfully.')} ({extracted_count} -> {rel_dir})")
    return (
        gr.update(choices=path_choices(datasets), value=selected_dataset),
        gr.update(choices=path_choices(archives), value=None),
    )


# Model Names
models_path = os.path.join(now_dir, "logs")


def get_models_list():
    return [
        os.path.basename(dirpath)
        for dirpath in os.listdir(models_path)
        if os.path.isdir(os.path.join(models_path, dirpath))
        and all(excluded not in dirpath for excluded in ["zips", "mute", "reference"])
    ]


def refresh_models():
    return {"choices": sorted(get_models_list()), "__type__": "update"}


# Refresh Models and Datasets
def refresh_models_and_datasets():
    return (
        {"choices": sorted(get_models_list()), "__type__": "update"},
        {"choices": path_choices(sorted(get_datasets_list())), "__type__": "update"},
        {"choices": path_choices(get_dataset_archives_list()), "__type__": "update"},
    )


def display_name(path):
    """Dropdown label for a path: the file or folder name, without extension."""
    return os.path.splitext(os.path.basename(path))[0]


def path_choices(paths):
    """
    Convert a list of paths into (label, value) dropdown choices so only the
    file name is displayed and announced instead of the full relative path.
    The order of `paths` is preserved, and duplicate names are disambiguated
    by appending the parent folder name.
    """
    names = [display_name(path) for path in paths]
    counts = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    choices = []
    for name, path in zip(names, paths):
        if counts[name] > 1:
            name = f"{name} ({os.path.basename(os.path.dirname(path))})"
        choices.append((name, path))
    return choices


# Refresh Custom Embedders
def get_embedder_custom_list():
    return [
        os.path.join(dirpath, dirname)
        for dirpath, dirnames, _ in os.walk(custom_embedder_root_relative)
        for dirname in dirnames
    ]


def refresh_custom_embedder_list():
    return {"choices": sorted(get_embedder_custom_list()), "__type__": "update"}


# Drop Model
def save_drop_model(dropbox):
    if ".pth" not in dropbox:
        gr.Info(
            i18n(
                "The file you dropped is not a valid pretrained file. Please try again."
            )
        )
    else:
        file_name = os.path.basename(dropbox)
        pretrained_path = os.path.join(pretraineds_custom_path_relative, file_name)
        if os.path.exists(pretrained_path):
            os.remove(pretrained_path)
        shutil.copy(dropbox, pretrained_path)
        gr.Info(
            i18n(
                "Click the refresh button to see the pretrained file in the dropdown menu."
            )
        )
    return None


# Drop Dataset
def save_drop_dataset_audio(dropbox, dataset_name):
    if not dropbox:
        return None, gr.update()
    if _is_supported_archive(dropbox):
        try:
            relative_dataset_path, extracted_count = _extract_archive_to_dataset(
                dropbox, target_name=dataset_name or None
            )
            datasets = sorted(get_datasets_list())
            selected_dataset = (
                relative_dataset_path if relative_dataset_path in datasets else None
            )
            gr.Info(
                f"{i18n('Archive extracted successfully.')} ({extracted_count} -> {relative_dataset_path})"
            )
            return None, gr.update(choices=path_choices(datasets), value=selected_dataset)
        except Exception as exc:
            print(f"An error occurred extracting uploaded dataset archive: {exc}")
            gr.Warning(f"{i18n('Failed to extract archive.')} {exc}")
            return None, gr.update()

    if not dataset_name:
        gr.Info(i18n("Please enter a valid dataset name. Please try again."))
        return None, gr.update()
    else:
        file_extension = os.path.splitext(dropbox)[1][1:].lower()
        if file_extension not in sup_audioext:
            gr.Info(
                i18n(
                    "The file you dropped is not a valid audio file. Please try again."
                )
            )
            return None, gr.update()
        else:
            dataset_name = format_title(dataset_name)
            audio_file = format_title(os.path.basename(dropbox))
            dataset_path = os.path.join(now_dir, "assets", "datasets", dataset_name)
            if not os.path.exists(dataset_path):
                os.makedirs(dataset_path)
            destination_path = os.path.join(dataset_path, audio_file)
            if os.path.exists(destination_path):
                os.remove(destination_path)
            shutil.copy(dropbox, destination_path)
            gr.Info(
                i18n(
                    "The audio file has been successfully added to the dataset. Please click the preprocess button."
                )
            )
            dataset_path = os.path.dirname(destination_path)
            relative_dataset_path = os.path.relpath(dataset_path, now_dir)

            return None, gr.update(
                choices=path_choices(sorted(get_datasets_list())),
                value=relative_dataset_path,
            )


# Drop Custom Embedder
def create_folder_and_move_files(folder_name, bin_file, config_file):
    if not folder_name:
        return "Folder name must not be empty."

    folder_name = os.path.basename(folder_name)
    target_folder = os.path.join(custom_embedder_root, folder_name)

    normalized_target_folder = os.path.abspath(target_folder)
    normalized_custom_embedder_root = os.path.abspath(custom_embedder_root)

    if not normalized_target_folder.startswith(normalized_custom_embedder_root):
        return "Invalid folder name. Folder must be within the custom embedder root directory."

    os.makedirs(target_folder, exist_ok=True)

    if bin_file:
        shutil.copy(bin_file, os.path.join(target_folder, os.path.basename(bin_file)))
    if config_file:
        shutil.copy(
            config_file, os.path.join(target_folder, os.path.basename(config_file))
        )

    return f"Files moved to folder {target_folder}"


def refresh_embedders_folders():
    custom_embedders = [
        os.path.join(dirpath, dirname)
        for dirpath, dirnames, _ in os.walk(custom_embedder_root_relative)
        for dirname in dirnames
    ]
    return custom_embedders


# Export
def get_pth_list():
    return [
        os.path.relpath(os.path.join(dirpath, filename), now_dir)
        for dirpath, _, filenames in os.walk(models_path)
        for filename in filenames
        if filename.endswith(".pth")
    ]


def get_index_list():
    return [
        os.path.relpath(os.path.join(dirpath, filename), now_dir)
        for dirpath, _, filenames in os.walk(models_path)
        for filename in filenames
        if filename.endswith(".index") and "trained" not in filename
    ]


def refresh_pth_and_index_list():
    return (
        {"choices": path_choices(sorted(get_pth_list())), "__type__": "update"},
        {"choices": path_choices(sorted(get_index_list())), "__type__": "update"},
    )


# Export Pth and Index Files
def export_pth(pth_path):
    allowed_paths = get_pth_list()
    normalized_allowed_paths = [
        os.path.abspath(os.path.join(now_dir, p)) for p in allowed_paths
    ]
    normalized_pth_path = os.path.abspath(os.path.join(now_dir, pth_path))

    if normalized_pth_path in normalized_allowed_paths:
        return pth_path
    else:
        print(f"Attempted to export invalid pth path: {pth_path}")
        return None


def export_index(index_path):
    allowed_paths = get_index_list()
    normalized_allowed_paths = [
        os.path.abspath(os.path.join(now_dir, p)) for p in allowed_paths
    ]
    normalized_index_path = os.path.abspath(os.path.join(now_dir, index_path))

    if normalized_index_path in normalized_allowed_paths:
        return index_path
    else:
        print(f"Attempted to export invalid index path: {index_path}")
        return None


# Upload to Google Drive
def upload_to_google_drive(pth_path, index_path, model_name):
    if not os.path.exists(os.path.join(models_path, model_name)):
        return gr.Info(i18n("Model folder not found."))
    if not pth_path or not os.path.exists(pth_path):
        return gr.Info(i18n(".pth not found."))
    try:
        zip_path = f"{model_name}.zip"
        gr.Info(i18n("Uploading..."))
        with zipfile.ZipFile(zip_path, "w") as zipf:
            zipf.write(pth_path, os.path.basename(pth_path))
            if index_path and os.path.exists(index_path):
                zipf.write(index_path, os.path.basename(index_path))
        drive_folder = "/content/drive/MyDrive/ApplioExported"
        os.makedirs(drive_folder, exist_ok=True)
        dest = os.path.join(drive_folder, zip_path)
        if os.path.exists(dest):
            os.remove(dest)
        shutil.move(zip_path, dest)
        gr.Info(i18n("Uploaded."))
    except Exception as error:
        print(f"An error occurred uploading to Google Drive: {error}")
        gr.Info(i18n("Upload failed."))


def auto_enable_checkpointing():
    try:
        return max_vram_gpu(0) < 6
    except:
        return False


def _run_training_step(queue_state, stage, operation, args):
    """Block dependent work after a failed step; retrying that step unblocks it.

    Stages: 1 = preprocess, 2 = extract features, 3 = training and index
    generation (both depend only on stages 1-2, not on each other).
    """
    model = str(args[0] or "")
    failed_stage = queue_state.get(model)
    if failed_stage is not None and failed_stage < stage:
        message = i18n("Skipped because a previous step failed.")
        gr.Warning(message)
        return message
    queue_state.pop(model, None)
    try:
        result = operation(*args)
    except Exception:
        queue_state[model] = stage
        raise
    if isinstance(result, str):
        if result.startswith(
            (
                "Preprocessing failed",
                "Feature extraction failed",
                "Training failed",
                "Index generation failed",
            )
        ):
            queue_state[model] = stage
            gr.Warning(result)
        else:
            gr.Info(result)
    return result


def get_default_cpu_cores(total_cores=None):
    """Return all threads when below 8, otherwise 20% clamped to [1, max_cores]."""
    total = cpu_count() if total_cores is None else total_cores
    max_cores = max(1, min(total, 32))
    if total < 8:
        return max(1, total)
    return min(max_cores, max(1, round(total * 0.2)))


_BUCKET_BOUNDARIES = [50, 100, 200, 300, 400, 500, 600, 700, 800, 900]
_DEFAULT_HOP_LENGTHS = {24000: 240, 32000: 320, 40000: 400, 48000: 480}


def _parse_num_gpus(gpu_value):
    """Parse hyphen-separated GPU indices into an active replica count."""
    text = str(gpu_value or "").strip()
    if not text or text == "-":
        return 1
    count = 0
    for token in text.split("-"):
        token = token.strip()
        if not token:
            continue
        try:
            int(token)
            count += 1
        except ValueError:
            continue
    return max(1, count)


def _count_bucket_sampler_steps(lengths, batch_size, n_gpus):
    """Mirror DistributedBucketSampler to return (included_slices, steps_per_epoch)."""
    bucket_counts = [0] * (len(_BUCKET_BOUNDARIES) - 1)
    min_len = _BUCKET_BOUNDARIES[0]
    max_len = _BUCKET_BOUNDARIES[-1]
    included = 0
    for length in lengths:
        if min_len < length <= max_len:
            idx = bisect.bisect_left(_BUCKET_BOUNDARIES, length) - 1
            bucket_counts[idx] += 1
            included += 1

    total_batch_size = n_gpus * batch_size
    total_size = 0
    for len_bucket in bucket_counts:
        if len_bucket == 0:
            continue
        rem = (total_batch_size - (len_bucket % total_batch_size)) % total_batch_size
        total_size += len_bucket + rem

    steps_per_epoch = (total_size // n_gpus) // batch_size
    return included, steps_per_epoch


def _resolve_audio_path(audiopath):
    """Resolve an audio path directly or against Applio root fallbacks."""
    if os.path.exists(audiopath):
        return audiopath
    for root in (
        os.environ.get("APPLIO_CODE_ROOT"),
        os.environ.get("APPLIO_ROOT"),
        now_dir,
    ):
        if root:
            cand = os.path.join(root, audiopath)
            if os.path.exists(cand):
                return cand
    return None


def _read_hop_length(model_dir, sampling_rate):
    """Read hop_length from config.json when present, otherwise infer from sample rate."""
    config_path = os.path.join(model_dir, "config.json")
    if os.path.isfile(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            hop = int(cfg.get("data", {}).get("hop_length", 0))
            if hop > 0:
                return hop
        except (OSError, ValueError, TypeError):
            pass
    try:
        sr = int(sampling_rate or 40000)
    except (ValueError, TypeError):
        sr = 40000
    return _DEFAULT_HOP_LENGTHS.get(sr, 400)


def _estimate_audio_frames(audio_path: str, hop_length: int) -> int:
    """Return exact audio frame count via soundfile header, with float32 WAV fallback."""
    try:
        import soundfile as sf

        return int(sf.info(audio_path).frames) // hop_length
    except Exception:
        return max(0, os.path.getsize(audio_path) - 44) // (4 * hop_length)


def estimate_training_steps(model_name, batch_size, total_epoch, sampling_rate, gpu):
    """Estimate or compute exact total training steps and steps/epoch for the UI."""
    try:
        batch_size = max(1, int(batch_size or 1))
    except (ValueError, TypeError):
        batch_size = 1
    try:
        total_epoch = max(1, int(total_epoch or 1))
    except (ValueError, TypeError):
        total_epoch = 1
    n_gpus = _parse_num_gpus(gpu)

    name = str(model_name or "").strip()
    models_root_abs = os.path.abspath(models_path)
    model_dir = os.path.abspath(os.path.join(models_root_abs, name))
    if (
        not name
        or os.path.commonpath([models_root_abs, model_dir]) != models_root_abs
        or model_dir == models_root_abs
        or not os.path.isdir(model_dir)
    ):
        return i18n("Run Preprocess / Extract Features first to calculate total steps.")

    hop_length = _read_hop_length(model_dir, sampling_rate)

    lengths = []
    is_exact = False
    filelist_path = os.path.join(model_dir, "filelist.txt")
    if os.path.isfile(filelist_path):
        try:
            with open(filelist_path, "r", encoding="utf-8") as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line:
                        continue
                    parts = line.split("|")
                    if len(parts) < 2 or not (1 <= len(parts[1]) <= 5000):
                        continue
                    resolved = _resolve_audio_path(parts[0])
                    if resolved:
                        lengths.append(_estimate_audio_frames(resolved, hop_length))
            is_exact = len(lengths) > 0
        except OSError:
            lengths = []

    if not lengths:
        sliced_dir = os.path.join(model_dir, "sliced_audios")
        if os.path.isdir(sliced_dir):
            try:
                for entry in os.scandir(sliced_dir):
                    if entry.is_file() and entry.name.lower().endswith(".wav"):
                        lengths.append(_estimate_audio_frames(entry.path, hop_length))
            except OSError:
                lengths = []

    if not lengths:
        return i18n("Run Preprocess / Extract Features first to calculate total steps.")

    included_samples, steps_per_epoch = _count_bucket_sampler_steps(
        lengths, batch_size, n_gpus
    )
    total_steps = steps_per_epoch * total_epoch

    prefix = "" if is_exact else "~"
    summary = (
        f"{prefix}{total_steps:,} steps "
        f"({prefix}{steps_per_epoch:,} steps/epoch × {total_epoch:,} epochs | "
        f"{included_samples:,} slices, BS={batch_size}, GPUs={n_gpus})"
    )
    if not is_exact:
        summary += (
            f" · {i18n('Estimated from sliced_audios; run Extract Features for exact count')}"
        )
    if steps_per_epoch < 3:
        summary += (
            f" · ⚠️ {i18n('Steps/epoch < 3: training will fail unless Batch Size is lowered or more audio is added.')}"
        )
    elif steps_per_epoch < 15:
        summary += (
            f" · {i18n('Low steps/epoch; consider lowering Batch Size or increasing Total Epoch.')}"
        )
    return summary


# Train Tab
def train_tab():
    # Each session keeps its failure state; all sessions share one FIFO resource
    # queue so preprocessing, extraction and training never overlap.
    queue_state = gr.State({})
    queue_options = {"concurrency_id": "training-workflow", "concurrency_limit": 1}

    def _preprocess_with_toast(state, *args):
        def preprocess(*params):
            gr.Info(i18n("Preprocessing dataset..."))
            return run_preprocess_script(*params)

        return _run_training_step(state, 1, preprocess, args)

    def _extract_with_toast(state, *args):
        def extract(*params):
            gr.Info(i18n("Extracting features..."))
            return run_extract_script(*params)

        return _run_training_step(state, 2, extract, args)

    def _index_in_queue(state, *args):
        return _run_training_step(state, 3, run_index_script, args)

    # Model settings section
    with step_card(
        1,
        "Model Settings",
        i18n,
        description="Name your model and choose sample rate, architecture and hardware.",
    ):
        with gr.Row():
            with gr.Column():
                model_name = gr.Dropdown(
                    label=i18n("Model Name"),
                    info=i18n("Name of the new model."),
                    choices=get_models_list(),
                    value="my-project",
                    interactive=True,
                    allow_custom_value=True,
                )
                architecture = gr.Dropdown(
                    filterable=False,
                    label=i18n("Architecture"),
                    info=i18n(
                        "Choose the model architecture:\n- **RVC (V2)**: Default option, compatible with all clients.\n- **Applio**: Advanced quality with improved vocoders and higher sample rates, Applio-only."
                    ),
                    choices=["RVC", "Applio"],
                    value="RVC",
                    interactive=True,
                    visible=False,
                )
            with gr.Column():
                sampling_rate = gr.Dropdown(
                    filterable=False,
                    label=i18n("Sampling Rate"),
                    info=i18n("The sampling rate of the audio files."),
                    choices=["32000", "40000", "48000"],
                    value="40000",
                    interactive=True,
                )
                vocoder = gr.Dropdown(
                    filterable=False,
                    label=i18n("Vocoder"),
                    info=i18n(
                        "Choose the vocoder for audio synthesis:\n- **HiFi-GAN**: Default option, compatible with all clients.\n- **MRF HiFi-GAN**: Higher fidelity, Applio-only.\n- **RefineGAN**: Superior audio quality, Applio-only.\n- **RefineGAN (Legacy)**: Compatible with early-2025 RefineGAN pretrains (e.g. KLM50_RFG)."
                    ),
                    choices=["HiFi-GAN", "RefineGAN", "RefineGAN (Legacy)"],  # "MRF HiFi-GAN", ],
                    value="HiFi-GAN",
                    interactive=True,
                    visible=True,
                )
        with gr.Accordion(
            i18n("Advanced Settings"),
            open=False,
        ):
            with gr.Row():
                with gr.Column():
                    cpu_cores = gr.Slider(
                        1,
                        max(1, min(cpu_count(), 32)),  # max 32 parallel processes
                        get_default_cpu_cores(),
                        step=1,
                        label=i18n("CPU Cores"),
                        info=i18n(
                            "The number of CPU cores to use in the extraction process. The default setting are your cpu cores, which is recommended for most cases."
                        ),
                        interactive=True,
                    )

                with gr.Column():
                    gpu = gr.Textbox(
                        label=i18n("GPU Number"),
                        info=i18n(
                            "Specify the number of GPUs you wish to utilize for extracting by entering them separated by hyphens (-)."
                        ),
                        placeholder=i18n("0 to âˆž separated by -"),
                        value=str(get_number_of_gpus()),
                        interactive=True,
                    )
                    gr.Textbox(
                        label=i18n("GPU Information"),
                        info=i18n("The GPU information will be displayed here."),
                        value=get_gpu_info(),
                        interactive=False,
                    )
    # Preprocess section
    with step_card(
        2,
        "Prepare Dataset",
        i18n,
        description="Point to your dataset, clean it and preprocess audio slices.",
    ):
        dataset_path = gr.Dropdown(
            label=i18n("Dataset Path"),
            info=i18n("Path to the dataset folder."),
            # placeholder=i18n("Enter dataset path"),
            choices=path_choices(get_datasets_list()),
            allow_custom_value=True,
            interactive=True,
        )
        with gr.Row():
            dataset_archive = gr.Dropdown(
                label=i18n("Dataset Archive"),
                info=i18n(
                    "Select a compressed dataset archive in assets/datasets to extract."
                ),
                choices=path_choices(get_dataset_archives_list()),
                value=None,
                interactive=True,
                scale=3,
            )
            with gr.Column(scale=1):
                extract_archive_button = gr.Button(
                    i18n("Unzip Dataset"), variant="secondary"
                )
                delete_archive_after_extract = gr.Checkbox(
                    label=i18n("Delete archive after extracting"),
                    value=False,
                    interactive=True,
                )
        dataset_creator = gr.Checkbox(
            label=i18n("Dataset Creator"),
            value=False,
            interactive=True,
            visible=True,
        )
        with gr.Column(visible=False) as dataset_creator_settings:
            with gr.Accordion(i18n("Dataset Creator")):
                dataset_name = gr.Textbox(
                    label=i18n("Dataset Name"),
                    info=i18n("Name of the new dataset."),
                    placeholder=i18n("Enter dataset name"),
                    interactive=True,
                )
                upload_audio_dataset = gr.File(
                    label=i18n("Upload Audio Dataset"),
                    type="filepath",
                    interactive=True,
                )
        refresh = gr.Button(i18n("Refresh models and datasets"))

        with gr.Accordion(i18n("Advanced Settings"), open=False):
            cut_preprocess = gr.Dropdown(
                filterable=False,
                label=i18n("Audio cutting"),
                info=i18n(
                    "Audio file slicing method: Select 'Skip' if the files are already pre-sliced, 'Simple' if excessive silence has already been removed from the files, or 'Automatic' for automatic silence detection and slicing around it."
                ),
                choices=["Skip", "Simple", "Automatic"],
                value="Automatic",
                interactive=True,
            )
            with gr.Row():
                chunk_len = gr.Slider(
                    0.5,
                    5.0,
                    3.0,
                    step=0.1,
                    label=i18n("Chunk length (sec)"),
                    info=i18n("Length of the audio slice for 'Simple' method."),
                    interactive=True,
                )
                overlap_len = gr.Slider(
                    0.0,
                    0.4,
                    0.3,
                    step=0.1,
                    label=i18n("Overlap length (sec)"),
                    info=i18n(
                        "Length of the overlap between slices for 'Simple' method."
                    ),
                    interactive=True,
                )

            with gr.Row():
                process_effects = gr.Checkbox(
                    label=i18n("Noise filter"),
                    info=i18n(
                        "It's recommended to deactivate this option if your dataset has already been processed."
                    ),
                    value=False,
                    interactive=True,
                    visible=True,
                )

                normalization_mode = gr.Dropdown(
                    filterable=False,
                    label=i18n("Normalization mode"),
                    info=i18n(
                        "Audio normalization: Select 'none' if the files are already normalized, 'pre' to normalize the entire input file at once, or 'post' to normalize each slice individually."
                    ),
                    choices=["none", "pre", "post"],
                    value="none",
                    interactive=True,
                    visible=True,
                )

        preprocess_output_info = gr.Textbox(
            label=i18n("Preprocess output"),
            info=i18n("The output information will be displayed here."),
            value="",
            max_lines=8,
            interactive=False,
        )

        with gr.Row():
            preprocess_button = gr.Button(i18n("Preprocess Dataset"), variant="primary")
            preprocess_click = preprocess_button.click(
                fn=_preprocess_with_toast,
                inputs=[
                    queue_state,
                    model_name,
                    dataset_path,
                    sampling_rate,
                    cpu_cores,
                    cut_preprocess,
                    process_effects,
                    chunk_len,
                    overlap_len,
                    normalization_mode,
                ],
                outputs=[preprocess_output_info],
                **queue_options,
            )

    # Extract section
    with step_card(
        3,
        "Extract Features",
        i18n,
        description="Extract pitch and embeddings used for training.",
    ):
        with gr.Row():
            f0_method = gr.Dropdown(
                filterable=False,
                label=i18n("Pitch extraction algorithm"),
                info=i18n(
                    "Pitch extraction algorithm to use for the audio conversion. The default algorithm is rmvpe, which is recommended for most cases."
                ),
                choices=[
                    "crepe",
                    "rmvpe",
                    "hpa-rmvpe",
                    # "fcpe"
                ],
                value="rmvpe",
                interactive=True,
            )

            embedder_model = gr.Dropdown(
                filterable=False,
                label=i18n("Embedder Model"),
                info=i18n("Model used for learning speaker embedding."),
                choices=[
                    "contentvec",
                    # "spin",
                    "spin-v2",
                    # "chinese-hubert-base",
                    # "japanese-hubert-base",
                    # "korean-hubert-base",
                    "custom",
                ],
                value="contentvec",
                interactive=True,
            )
        include_mutes = gr.Slider(
            0,
            10,
            2,
            step=1,
            label=i18n("Silent training files"),
            info=i18n(
                "Adding several silent files to the training set enables the model to handle pure silence in inferred audio files. Select 0 if your dataset is clean and already contains segments of pure silence."
            ),
            value=True,
            interactive=True,
        )
        with gr.Row(visible=False) as embedder_custom:
            with gr.Accordion(i18n("Custom Embedder"), open=True):
                with gr.Row():
                    embedder_model_custom = gr.Dropdown(
                        label=i18n("Select Custom Embedder"),
                        choices=path_choices(refresh_embedders_folders()),
                        interactive=True,
                        allow_custom_value=True,
                    )
                    refresh_embedders_button = gr.Button(i18n("Refresh embedders"))
                folder_name_input = gr.Textbox(
                    label=i18n("Folder Name"), interactive=True
                )
                with gr.Row():
                    bin_file_upload = gr.File(
                        label=i18n("Upload .bin"), type="filepath", interactive=True
                    )
                    config_file_upload = gr.File(
                        label=i18n("Upload .json"), type="filepath", interactive=True
                    )
                move_files_button = gr.Button(
                    i18n("Move files to custom embedder folder")
                )

        extract_output_info = gr.Textbox(
            label=i18n("Feature extraction output"),
            info=i18n("The output information will be displayed here."),
            value="",
            max_lines=8,
            interactive=False,
        )
        extract_button = gr.Button(i18n("Extract Features"), variant="primary")
        extract_click = extract_button.click(
            fn=_extract_with_toast,
            inputs=[
                queue_state,
                model_name,
                f0_method,
                cpu_cores,
                gpu,
                sampling_rate,
                embedder_model,
                embedder_model_custom,
                include_mutes,
            ],
            outputs=[extract_output_info],
            **queue_options,
        )

    # Training section
    with step_card(
        4,
        "Train Model",
        i18n,
        description="Configure epochs and batch size, then start training.",
    ):
        with gr.Row():
            batch_size = gr.Slider(
                1,
                64,
                8,
                step=1,
                label=i18n("Batch Size"),
                info=i18n(
                    "It's advisable to align it with the available VRAM of your GPU. A setting of 4 offers improved accuracy but slower processing, while 8 provides faster and standard results."
                ),
                interactive=True,
            )
            save_every_epoch = gr.Slider(
                1,
                100,
                10,
                step=1,
                label=i18n("Save Every Epoch"),
                info=i18n("Determine at how many epochs the model will saved at."),
                interactive=True,
            )
            total_epoch = gr.Slider(
                1,
                10000,
                200,
                step=1,
                label=i18n("Total Epoch"),
                info=i18n(
                    "Specifies the overall quantity of epochs for the model training process."
                ),
                interactive=True,
            )
        estimated_steps_info = gr.Textbox(
            label=i18n("Estimated Total Steps"),
            info=i18n(
                "Pre-calculated using the exact bucket sampler from filelist.txt (or sliced_audios before feature extraction)."
            ),
            value=estimate_training_steps(
                "my-project", 8, 200, "40000", str(get_number_of_gpus())
            ),
            interactive=False,
        )
        with gr.Accordion(i18n("Advanced Settings"), open=False):
            with gr.Row():
                with gr.Column():
                    save_only_latest = gr.Checkbox(
                        label=i18n("Save Only Latest"),
                        info=i18n(
                            "Enabling this setting will result in the G and D files saving only their most recent versions, effectively conserving storage space."
                        ),
                        value=True,
                        interactive=True,
                    )
                    save_every_weights = gr.Checkbox(
                        label=i18n("Save Every Weights"),
                        info=i18n(
                            "This setting enables you to save the weights of the model at the conclusion of each epoch."
                        ),
                        value=True,
                        interactive=True,
                    )
                    pretrained = gr.Checkbox(
                        label=i18n("Pretrained"),
                        info=i18n(
                            "Utilize pretrained models when training your own. This approach reduces training duration and enhances overall quality."
                        ),
                        value=True,
                        interactive=True,
                    )
                with gr.Column():
                    cleanup = gr.Checkbox(
                        label=i18n("Fresh Training"),
                        info=i18n(
                            "Enable this setting only if you are training a new model from scratch or restarting the training. Deletes all previously generated weights and tensorboard logs."
                        ),
                        value=False,
                        interactive=True,
                    )
                    cache_dataset_in_gpu = gr.Checkbox(
                        label=i18n("Cache Dataset in GPU"),
                        info=i18n(
                            "Cache the dataset in GPU memory to speed up the training process."
                        ),
                        value=True,
                        interactive=True,
                    )
                    checkpointing = gr.Checkbox(
                        label=i18n("Checkpointing"),
                        info=i18n(
                            "Enables memory-efficient training. This reduces VRAM usage at the cost of slower training speed. It is useful for GPUs with limited memory (e.g., <6GB VRAM) or when training with a batch size larger than what your GPU can normally accommodate."
                        ),
                        value=auto_enable_checkpointing(),
                        interactive=True,
                    )
                    shutdown_check = gr.Checkbox(
                        label=i18n("Shutdown after finishing"),
                        info=i18n(
                            "Automatically shut down computer when training is finished."
                        ),
                        value=False,
                        interactive=True,
                    )
            with gr.Row():
                custom_pretrained = gr.Checkbox(
                    label=i18n("Custom Pretrained"),
                    info=i18n(
                        "Utilizing custom pretrained models can lead to superior results, as selecting the most suitable pretrained models tailored to the specific use case can significantly enhance performance."
                    ),
                    value=False,
                    interactive=True,
                )
            with gr.Row():
                with gr.Column(visible=False) as pretrained_custom_settings:
                    with gr.Accordion(i18n("Pretrained Custom Settings")):
                        upload_pretrained = gr.File(
                            label=i18n("Upload Pretrained Model"),
                            type="filepath",
                            interactive=True,
                        )
                        refresh_custom_pretaineds_button = gr.Button(
                            i18n("Refresh Custom Pretraineds")
                        )
                        g_pretrained_path = gr.Dropdown(
                            label=i18n("Custom Pretrained G"),
                            info=i18n(
                                "Select the custom pretrained model for the generator."
                            ),
                            choices=path_choices(sorted(pretraineds_list_g)),
                            interactive=True,
                            allow_custom_value=True,
                        )
                        d_pretrained_path = gr.Dropdown(
                            label=i18n("Custom Pretrained D"),
                            info=i18n(
                                "Select the custom pretrained model for the discriminator."
                            ),
                            choices=path_choices(sorted(pretraineds_list_d)),
                            interactive=True,
                            allow_custom_value=True,
                        )

            index_algorithm = gr.Dropdown(
                filterable=False,
                label=i18n("Index Algorithm"),
                info=i18n(
                    "KMeans is a clustering algorithm that divides the dataset into K clusters. This setting is particularly useful for large datasets."
                ),
                choices=["Auto", "Faiss", "KMeans"],
                value="Auto",
                interactive=True,
            )

            with gr.Accordion(i18n("Optimization Extensions"), open=False):
                with gr.Row():
                    apply_merged_pretrain_preset_btn = gr.Button(
                        i18n("Apply Merged-Pretrain Preset"), variant="secondary"
                    )
                    reset_opt_defaults_btn = gr.Button(
                        i18n("Reset Optimization Defaults"), variant="secondary"
                    )
                with gr.Row():
                    with gr.Column():
                        learning_rate = gr.Number(
                            label=i18n("Base Learning Rate"),
                            info=i18n(
                                "Base learning rate before G/D LR coeffs and batch auto-scaling (default: 1e-4; 5e-5 recommended for merged pretrains)."
                            ),
                            value=1e-4,
                            minimum=1e-7,
                            maximum=1e-2,
                            step=1e-5,
                            interactive=True,
                        )
                        multiscale_mel_loss = gr.Checkbox(
                            label=i18n("Multi-Scale Mel Loss"),
                            info=i18n(
                                "Enable Multi-Scale Mel Spectrogram loss (recommended for RefineGAN)."
                            ),
                            value=False,
                            interactive=True,
                        )
                        use_cosine_lr = gr.Checkbox(
                            label=i18n("Cosine Annealing LR"),
                            info=i18n(
                                "Use Cosine Annealing LR instead of ExponentialLR."
                            ),
                            value=False,
                            interactive=True,
                        )
                        auto_scale_lr = gr.Checkbox(
                            label=i18n("Auto Scale LR by Batch Size"),
                            info=i18n(
                                "Scale learning rate by sqrt(effective_batch_size / 8), clamped to 0.5x-1.5x for AdamW GAN stability."
                            ),
                            value=False,
                            interactive=True,
                        )
                        warmup_epochs = gr.Number(
                            label=i18n("Warmup Epochs"),
                            info=i18n(
                                "Linear warmup epochs when Cosine LR is enabled (1-3 recommended for pretrained fine-tuning)."
                            ),
                            value=2,
                            precision=0,
                            minimum=0,
                            interactive=True,
                        )
                        freeze_g_epochs = gr.Number(
                            label=i18n("Freeze G / D Warmup Epochs"),
                            info=i18n(
                                "Freeze Generator and train Discriminator only for the first N epochs (5-10 recommended for merged G/D pretrains; 0 disables)."
                            ),
                            value=0,
                            precision=0,
                            minimum=0,
                            interactive=True,
                        )
                        align_enc_q_epochs = gr.Number(
                            label=i18n("Align enc_q Warmup Epochs"),
                            info=i18n("Freeze enc_p/flow/dec/emb_g and train only enc_q (mel+kl) + Discriminator for the first N epochs to align posterior latent space before full fine-tuning (8-12 recommended for merged infer pretrains; 0 disables)."),
                            value=0,
                            precision=0,
                            minimum=0,
                            interactive=True,
                        )
                        align_flow_epochs = gr.Number(label=i18n("Align Flow Epochs"), info=i18n("After align_enc_q_epochs, train enc_q + flow using mel + KL only. If align_enc_q_epochs=0, this starts at epoch 1. For merged pretrains, 4–6 is recommended; 0 disables this phase."), value=0, precision=0, minimum=0, interactive=True)
                        g_dec_lr_mult = gr.Number(label=i18n("Decoder LR Multiplier"), info=i18n("Scales decoder LR on top of Generator LR (base_lr * g_lr_coeff * mult). For merged pretrains, 0.3–0.5 is recommended; 1.0 keeps it unchanged and 0 freezes the decoder."), value=1.0, minimum=0.0, interactive=True)
                        g_emb_g_lr_mult = gr.Number(label=i18n("emb_g LR Multiplier"), info=i18n("Scales the emb_g speaker-embedding learning rate. For merged pretrains, 0.5 is recommended; 1.0 keeps it unchanged and 0 freezes emb_g."), value=1.0, minimum=0.0, interactive=True)
                        adv_rampup_epochs = gr.Number(label=i18n("Adversarial Ramp-up Epochs"), info=i18n("During full fine-tuning, linearly ramp up adversarial and feature-matching losses. 4–6 epochs is recommended; 0 disables the ramp-up."), value=0, precision=0, minimum=0, interactive=True)
                        pitch_balance_strength = gr.Slider(
                            0.0, 1.0, value=0.0, step=0.05,
                            label=i18n("F0 Bucket Balance Strength"),
                            info=i18n("Increase sampling probability for underrepresented voiced pitch ranges. 0.3–0.5 is recommended; 0 disables balancing."),
                            interactive=True,
                        )
                        cosine_eta_min = gr.Number(
                            label=i18n("Cosine Min LR (eta_min)"),
                            info=i18n(
                                "Minimum learning rate floor for Cosine Annealing LR."
                            ),
                            value=1e-5,
                            minimum=0.0,
                            interactive=True,
                        )
                        optimizer = gr.Dropdown(
                            filterable=False,
                            label=i18n("Optimizer"),
                            choices=["AdamW", "RAdam", "AnyPrecisionAdamW"],
                            value="AdamW",
                            interactive=True,
                        )
                    with gr.Column():
                        use_ema = gr.Checkbox(
                            label=i18n("Generator EMA"),
                            info=i18n(
                                "Maintain FP32 Exponential Moving Average weights for Generator and export EMA weights."
                            ),
                            value=False,
                            interactive=True,
                        )
                        ema_decay = gr.Slider(
                            0.9,
                            0.9999,
                            value=0.99,
                            step=0.0001,
                            label=i18n("EMA Decay"),
                            interactive=True,
                        )
                        d_lr_coeff = gr.Slider(
                            0.1,
                            2.0,
                            value=1.0,
                            step=0.05,
                            label=i18n("Discriminator LR Coeff (TTUR)"),
                            info=i18n(
                                "Scale Discriminator LR relative to base LR (e.g. 0.5-0.8 for small datasets)."
                            ),
                            interactive=True,
                        )
                        g_lr_coeff = gr.Slider(
                            0.1,
                            2.0,
                            value=1.0,
                            step=0.05,
                            label=i18n("Generator LR Coeff"),
                            interactive=True,
                        )
                        grad_clip_g = gr.Number(
                            label=i18n("Generator Grad Clip Norm"),
                            info=i18n(
                                "Max gradient norm for Generator (0 disables; typical G norm is 300-1000)."
                            ),
                            value=0.0,
                            minimum=0.0,
                            interactive=True,
                        )
                        grad_clip_d = gr.Number(
                            label=i18n("Discriminator Grad Clip Norm"),
                            info=i18n(
                                "Max gradient norm for Discriminator (0 disables; typical D norm is 20-60)."
                            ),
                            value=0.0,
                            minimum=0.0,
                            interactive=True,
                        )
                        use_mrd_hybrid = gr.Checkbox(
                            label=i18n("Hybrid MRD Spectral Discriminator"),
                            info=i18n(
                                "Add MRD spectral heads to v2 discriminator during training (keeps G compatible)."
                            ),
                            value=False,
                            interactive=True,
                        )
                        mrd_warmup_epochs = gr.Number(
                            label=i18n("Hybrid MRD Warmup Epochs"),
                            info=i18n(
                                "First half is pure D-only burn-in; second half ramps MRD generator weights to their capped target."
                            ),
                            value=16,
                            precision=0,
                            minimum=0,
                            interactive=True,
                        )
                        torch_compile = gr.Checkbox(
                            label=i18n("Torch Compile (Decoder & Discriminator)"),
                            info=i18n(
                                "Compile fixed-shape net_g.dec and net_d with torch.compile. The memory-safe default mode uses Triton fusion; reduce-overhead (CUDA Graph Trees) needs extra VRAM headroom."
                            ),
                            value=False,
                            interactive=True,
                        )
                        torch_compile_mode = gr.Dropdown(
                            label=i18n("Torch Compile Mode"),
                            choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"],
                            value="default",
                            visible=False,
                            interactive=True,
                        )
                        torch_compile.change(
                            fn=lambda enabled: gr.update(visible=bool(enabled)),
                            inputs=[torch_compile],
                            outputs=[torch_compile_mode],
                        )

            def apply_merged_pretrain_preset():
                gr.Info(i18n("Merged-pretrain fine-tuning preset applied."))
                return (
                    5e-5,
                    True,
                    False,
                    5,
                    5e-6,
                    "AdamW",
                    True,
                    0.995,
                    1.0,
                    0.8,
                    500.0,
                    50.0,
                    False,
                    0,
                    10,
                    5,
                    0.4,
                    0.5,
                    5,
                    0.35,
                )

            def reset_optimization_defaults():
                gr.Info(i18n("Optimization defaults restored."))
                return (
                    1e-4,
                    False,
                    False,
                    2,
                    1e-5,
                    "AdamW",
                    False,
                    0.99,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    False,
                    0,
                    0,
                    0,
                    1.0,
                    1.0,
                    0,
                    0.0,
                )

            optimization_preset_outputs = [
                learning_rate,
                use_cosine_lr,
                auto_scale_lr,
                warmup_epochs,
                cosine_eta_min,
                optimizer,
                use_ema,
                ema_decay,
                d_lr_coeff,
                g_lr_coeff,
                grad_clip_g,
                grad_clip_d,
                use_mrd_hybrid,
                freeze_g_epochs,
                align_enc_q_epochs,
                align_flow_epochs,
                g_dec_lr_mult,
                g_emb_g_lr_mult,
                adv_rampup_epochs,
                pitch_balance_strength,
            ]
            apply_merged_pretrain_preset_btn.click(
                fn=apply_merged_pretrain_preset,
                inputs=[],
                outputs=optimization_preset_outputs,
            )
            reset_opt_defaults_btn.click(
                fn=reset_optimization_defaults,
                inputs=[],
                outputs=optimization_preset_outputs,
            )

        def enforce_terms(state, terms_accepted, *args):
            reset_buttons = (gr.update(visible=True), gr.update(visible=False))
            if not terms_accepted:
                message = i18n("You must agree to the Terms of Use to proceed.")
                gr.Info(message)
                yield message, *reset_buttons
                return

            def train(*params):
                gr.Info(i18n("Training started..."))
                pitch_balance, compile_mode, align_enc_q, align_flow, dec_mult, emb_g_mult, adv_ramp = params[-7:]
                return run_train_script(
                    *params[:-7],
                    torch_compile_mode=compile_mode,
                    align_enc_q_epochs=align_enc_q,
                    align_flow_epochs=align_flow,
                    g_dec_lr_mult=dec_mult,
                    g_emb_g_lr_mult=emb_g_mult,
                    adv_rampup_epochs=adv_ramp,
                    pitch_balance_strength=pitch_balance,
                )

            # This runs only when the queued training request actually starts.
            # A single callback also snapshots all settings at the original click.
            yield gr.skip(), gr.update(visible=False), gr.update(visible=True)
            try:
                result = _run_training_step(state, 3, train, args)
            except Exception:
                yield gr.skip(), *reset_buttons
                raise
            yield result, *reset_buttons

        terms_checkbox = gr.Checkbox(
            label=i18n("I agree to the terms of use"),
            info=i18n(
                "Please ensure compliance with the terms and conditions detailed in [this document](https://github.com/IAHispano/Applio/blob/main/TERMS_OF_USE.md) before proceeding with your training."
            ),
            value=False,
            interactive=True,
        )
        train_output_info = gr.Textbox(
            label=i18n("Training output"),
            info=i18n("The output information will be displayed here."),
            value="",
            max_lines=8,
            interactive=False,
        )

        with gr.Row():
            train_button = gr.Button(i18n("Start Training"), variant="primary")

            stop_train_button = gr.Button(i18n("Stop Training"), visible=False)
            stop_train_button.click(
                fn=stop_train,
                inputs=[model_name],
                outputs=[],
                queue=False,
            )

            index_button = gr.Button(i18n("Generate Index"))
            index_button.click(
                fn=_index_in_queue,
                inputs=[queue_state, model_name, index_algorithm],
                outputs=[train_output_info],
                **queue_options,
            )

    # Export Model section
    with step_card(
        5, "Export Model", i18n, description="Select trained files to export or upload."
    ):
        if os.getenv("COLAB_RELEASE_TAG"):
            gr.Markdown(
                i18n(
                    "The 'Upload' button packages the model into a .zip file and saves it to the ApplioExported folder in your Google Drive."
                )
            )
        with gr.Row():
            with gr.Column():
                pth_file_export = gr.File(
                    label=i18n("Exported Pth file"),
                    type="filepath",
                    value=None,
                    interactive=False,
                )
                pth_dropdown_export = gr.Dropdown(
                    label=i18n("Pth file"),
                    info=i18n("Select the pth file to be exported"),
                    choices=path_choices(get_pth_list()),
                    value=None,
                    interactive=True,
                    allow_custom_value=True,
                )
            with gr.Column():
                index_file_export = gr.File(
                    label=i18n("Exported Index File"),
                    type="filepath",
                    value=None,
                    interactive=False,
                )
                index_dropdown_export = gr.Dropdown(
                    label=i18n("Index File"),
                    info=i18n("Select the index file to be exported"),
                    choices=path_choices(get_index_list()),
                    value=None,
                    interactive=True,
                    allow_custom_value=True,
                )
        with gr.Row():
            with gr.Column():
                refresh_export = gr.Button(i18n("Refresh trained models and indexes"))
                if os.getenv("COLAB_RELEASE_TAG"):
                    upload_exported = gr.Button(i18n("Upload"))
                    upload_exported.click(
                        fn=upload_to_google_drive,
                        inputs=[pth_dropdown_export, index_dropdown_export, model_name],
                        outputs=[],
                    )

            def toggle_visible(checkbox):
                return gr.update(visible=checkbox)

            def toggle_pretrained(pretrained, custom_pretrained):
                if not custom_pretrained:
                    return gr.update(visible=pretrained), gr.update(visible=False)
                else:
                    return gr.update(visible=pretrained), gr.update(visible=pretrained)

            def download_prerequisites():
                gr.Info(
                    i18n(
                        "Checking for prerequisites with pitch guidance... Missing files will be downloaded. If you already have them, this step will be skipped."
                    )
                )
                run_prerequisites_script(
                    pretraineds_hifigan=True,
                    models=False,
                    exe=False,
                )
                gr.Info(
                    i18n(
                        "Prerequisites check complete. Missing files were downloaded, and you may now start preprocessing."
                    )
                )

            def toggle_visible_embedder_custom(embedder_model):
                if embedder_model == "custom":
                    return {"visible": True, "__type__": "update"}
                return {"visible": False, "__type__": "update"}

            def toggle_architecture(architecture):
                if architecture == "Applio":
                    return {
                        "choices": ["32000", "40000", "48000"],
                        "__type__": "update",
                    }, {
                        "interactive": True,
                        "__type__": "update",
                    }
                else:
                    return {
                        "choices": ["32000", "40000", "48000"],
                        "__type__": "update",
                        "value": "40000",
                    }, {"interactive": False, "__type__": "update", "value": "HiFi-GAN"}

            def toggle_vocoder(vocoder, current_sr):
                if vocoder == "HiFi-GAN":
                    choices = ["32000", "40000", "48000"]
                    value = current_sr if current_sr in choices else "40000"
                    return {
                        "choices": choices,
                        "__type__": "update",
                        "value": value,
                    }
                else:
                    choices = ["24000", "32000", "40000", "48000"]
                    value = current_sr if current_sr in choices else "32000"
                    return {
                        "choices": choices,
                        "__type__": "update",
                        "value": value,
                    }

            architecture.change(
                fn=toggle_architecture,
                inputs=[architecture],
                outputs=[sampling_rate, vocoder],
            )
            vocoder.change(
                fn=toggle_vocoder,
                inputs=[vocoder, sampling_rate],
                outputs=[sampling_rate],
            )
            refresh_click = refresh.click(
                fn=refresh_models_and_datasets,
                inputs=[],
                outputs=[model_name, dataset_path, dataset_archive],
            )
            step_inputs = [model_name, batch_size, total_epoch, sampling_rate, gpu]
            for step_trigger in step_inputs:
                step_trigger.change(
                    fn=estimate_training_steps,
                    inputs=step_inputs,
                    outputs=[estimated_steps_info],
                    queue=False,
                )
            for workflow_event in (preprocess_click, extract_click, refresh_click):
                workflow_event.then(
                    fn=estimate_training_steps,
                    inputs=step_inputs,
                    outputs=[estimated_steps_info],
                    queue=False,
                )
            extract_archive_button.click(
                fn=extract_dataset_archive,
                inputs=[dataset_archive, delete_archive_after_extract],
                outputs=[dataset_path, dataset_archive],
            )
            dataset_creator.change(
                fn=toggle_visible,
                inputs=[dataset_creator],
                outputs=[dataset_creator_settings],
            )
            upload_audio_dataset.upload(
                fn=save_drop_dataset_audio,
                inputs=[upload_audio_dataset, dataset_name],
                outputs=[upload_audio_dataset, dataset_path],
            )
            embedder_model.change(
                fn=toggle_visible_embedder_custom,
                inputs=[embedder_model],
                outputs=[embedder_custom],
            )
            embedder_model.change(
                fn=toggle_visible_embedder_custom,
                inputs=[embedder_model],
                outputs=[embedder_custom],
            )
            move_files_button.click(
                fn=create_folder_and_move_files,
                inputs=[folder_name_input, bin_file_upload, config_file_upload],
                outputs=[],
            )
            refresh_embedders_button.click(
                fn=lambda: gr.update(choices=path_choices(refresh_embedders_folders())),
                inputs=[],
                outputs=[embedder_model_custom],
            )
            pretrained.change(
                fn=toggle_pretrained,
                inputs=[pretrained, custom_pretrained],
                outputs=[custom_pretrained, pretrained_custom_settings],
            )
            custom_pretrained.change(
                fn=toggle_visible,
                inputs=[custom_pretrained],
                outputs=[pretrained_custom_settings],
            )
            refresh_custom_pretaineds_button.click(
                fn=refresh_custom_pretraineds,
                inputs=[],
                outputs=[g_pretrained_path, d_pretrained_path],
            )
            upload_pretrained.upload(
                fn=save_drop_model,
                inputs=[upload_pretrained],
                outputs=[upload_pretrained],
            )
            train_button.click(
                fn=enforce_terms,
                inputs=[
                    queue_state,
                    terms_checkbox,
                    model_name,
                    save_every_epoch,
                    save_only_latest,
                    save_every_weights,
                    total_epoch,
                    sampling_rate,
                    batch_size,
                    gpu,
                    pretrained,
                    cleanup,
                    index_algorithm,
                    cache_dataset_in_gpu,
                    custom_pretrained,
                    g_pretrained_path,
                    d_pretrained_path,
                    vocoder,
                    checkpointing,
                    shutdown_check,
                    multiscale_mel_loss,
                    use_cosine_lr,
                    warmup_epochs,
                    cosine_eta_min,
                    use_ema,
                    ema_decay,
                    d_lr_coeff,
                    g_lr_coeff,
                    optimizer,
                    grad_clip_g,
                    grad_clip_d,
                    use_mrd_hybrid,
                    mrd_warmup_epochs,
                    torch_compile,
                    auto_scale_lr,
                    learning_rate,
                    freeze_g_epochs,
                    pitch_balance_strength,
                    torch_compile_mode,
                    align_enc_q_epochs,
                    align_flow_epochs,
                    g_dec_lr_mult,
                    g_emb_g_lr_mult,
                    adv_rampup_epochs,
                ],
                outputs=[train_output_info, train_button, stop_train_button],
                **queue_options,
            )

            pth_dropdown_export.change(
                fn=export_pth,
                inputs=[pth_dropdown_export],
                outputs=[pth_file_export],
            )
            index_dropdown_export.change(
                fn=export_index,
                inputs=[index_dropdown_export],
                outputs=[index_file_export],
            )
            refresh_export.click(
                fn=refresh_pth_and_index_list,
                inputs=[],
                outputs=[pth_dropdown_export, index_dropdown_export],
            )
