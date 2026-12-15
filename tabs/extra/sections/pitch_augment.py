import os
import sys

import gradio as gr

now_dir = os.getcwd()
sys.path.append(now_dir)

from assets.i18n.i18n import I18nAuto
from assets.app_shell import step_card
from tools.augment_pitch_dataset import augment_pitch_dataset

i18n = I18nAuto()


def _clean_path(value):
    return str(value or "").strip().strip('"').strip("'")


def pitch_augment_tab():
    with step_card(1, "Dataset Folders", i18n, description="Choose the source audio folder and where augmented WAV files will be written."):
        input_dir = gr.Textbox(label=i18n("Input audio directory"), value="", placeholder=i18n("Enter input directory"))
        output_dir = gr.Textbox(label=i18n("Output audio directory"), value=os.path.join("logs", "pitch_augmented"), placeholder=i18n("Enter output directory"))

    with step_card(2, "Augmentation Options", i18n, description="Set pitch shifts, processing backend, and output audio options."):
        semitones = gr.Textbox(label=i18n("Pitch shifts in semitones"), value="-2, 2", info=i18n("Enter comma-separated semitone shifts, for example: -2, 2."))
        backend = gr.Dropdown(label=i18n("Pitch-shift backend"), choices=["auto", "stftpitchshift", "parselmouth", "pyworld", "librosa"], value="auto")
        with gr.Row():
            copy_originals = gr.Checkbox(label=i18n("Copy original files"), value=True)
            target_sr = gr.Number(label=i18n("Target sample rate (0 = keep original)"), value=0, precision=0, minimum=0)
            max_peak = gr.Slider(0.5, 1.0, value=0.98, step=0.01, label=i18n("Maximum output peak"))
        allow_extreme = gr.Checkbox(label=i18n("Allow extreme pitch shifts"), value=False, info=i18n("Allow pitch shifts beyond ±4 semitones."))

    with step_card(3, "Run Augmentation", i18n, description="Generate pitch-shifted audio and review the run statistics."):
        run_button = gr.Button(i18n("Augment Pitch Dataset"), variant="primary")
        status = gr.Textbox(label=i18n("Augmentation status and statistics"), value="", lines=8, interactive=False)

    def run_augmentation(source, destination, shifts_text, selected_backend, copy_source, sample_rate, peak, extreme):
        try:
            shifts = tuple(float(item.strip()) for item in str(shifts_text).split(",") if item.strip())
            if not shifts:
                raise ValueError(i18n("Enter at least one pitch shift."))
            stats = augment_pitch_dataset(_clean_path(source), _clean_path(destination), semitones=shifts,
                                          backend=selected_backend, copy_originals=bool(copy_source),
                                          target_sr=int(sample_rate) if sample_rate and sample_rate > 0 else None,
                                          max_peak=float(peak), allow_extreme=bool(extreme))
            gr.Info(i18n("Pitch augmentation completed."))
            return "\n".join(f"{key}: {value}" for key, value in stats.items())
        except Exception as exc:
            gr.Warning(i18n("Pitch augmentation failed."))
            return f"{i18n('Error')}: {type(exc).__name__}: {exc}"

    run_button.click(fn=run_augmentation, inputs=[input_dir, output_dir, semitones, backend, copy_originals, target_sr, max_peak, allow_extreme], outputs=status)
