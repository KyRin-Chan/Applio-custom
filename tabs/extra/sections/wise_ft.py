import os
import sys
from pathlib import Path

import gradio as gr

now_dir = os.getcwd()
sys.path.append(now_dir)

from assets.i18n.i18n import I18nAuto
from assets.app_shell import step_card
from tools.wise_ft_merge import wise_ft_merge

i18n = I18nAuto()


def _clean_path(value):
    return str(value or "").strip().strip('"').strip("'")


def wise_ft_tab():
    with step_card(1, "Source Checkpoints", i18n, description="Select the original checkpoint and its fine-tuned version."):
        orig_path = gr.Textbox(label=i18n("Original checkpoint path"), value="", placeholder=i18n("Enter checkpoint path"))
        ft_path = gr.Textbox(label=i18n("Fine-tuned checkpoint path"), value="", placeholder=i18n("Enter checkpoint path"))
        output_path = gr.Textbox(label=i18n("Output checkpoint path"), value=os.path.join("logs", "wise_ft_merged.pth"))

    with step_card(2, "Merge Options", i18n, description="Set the global blend and checkpoint validation options."):
        beta = gr.Slider(0, 1, value=0.5, step=0.05, label=i18n("Global beta"), info=i18n("0.0 = original weights; 1.0 = fine-tuned weights."))
        with gr.Row():
            protect_emb_pitch_uv = gr.Checkbox(label=i18n("Protect emb_pitch unvoiced row"), value=True)
            strict_metadata = gr.Checkbox(label=i18n("Strict metadata validation"), value=True)
        with gr.Accordion(i18n("Advanced Per-Module Beta Overrides"), open=False):
            use_module_overrides = gr.Checkbox(label=i18n("Use per-module beta overrides"), value=False)
            modules = [
                ("beta_enc_p", "Beta enc_p"), ("beta_emb_pitch", "Beta emb_pitch"),
                ("beta_flow", "Beta flow"), ("beta_dec", "Beta dec"),
                ("beta_m_source", "Beta dec.m_source"), ("beta_emb_g", "Beta emb_g"),
            ]
            override_sliders = [gr.Slider(0, 1, value=0.5, step=0.05, label=i18n(label), interactive=False) for _, label in modules]
            use_module_overrides.change(fn=lambda enabled: [gr.update(interactive=enabled)] * len(override_sliders), inputs=use_module_overrides, outputs=override_sliders)

    with step_card(3, "Merge and Download", i18n, description="Create the merged checkpoint and review the merge record."):
        merge_button = gr.Button(i18n("Run WiSE-FT Merge"), variant="primary")
        with gr.Row(equal_height=True, elem_classes="applio-output-row"):
            status = gr.Textbox(label=i18n("Merge status and report"), value="", lines=8, interactive=False)
            output_file = gr.File(label=i18n("Download merged checkpoint"), type="filepath", interactive=False)

    def merge(orig, fine_tuned, destination, global_beta, protect_uv, strict, use_overrides, *values):
        try:
            orig, fine_tuned = _clean_path(orig), _clean_path(fine_tuned)
            destination = _clean_path(destination)
            if not orig or not fine_tuned or not destination:
                raise ValueError(i18n("Provide original, fine-tuned, and output checkpoint paths."))
            override_values = [float(value) if use_overrides else None for value in values]
            result = wise_ft_merge(orig, fine_tuned, destination, beta=float(global_beta),
                                   beta_enc_p=override_values[0], beta_emb_pitch=override_values[1],
                                   beta_flow=override_values[2], beta_dec=override_values[3],
                                   beta_m_source=override_values[4], beta_emb_g=override_values[5],
                                   protect_emb_pitch_uv=bool(protect_uv), strict_metadata=bool(strict))
            report = result.get("info", "") if isinstance(result, dict) else str(result)
            gr.Info(i18n("WiSE-FT merge completed."))
            return report, str(Path(destination))
        except Exception as exc:
            gr.Warning(i18n("WiSE-FT merge failed."))
            return f"{i18n('Error')}: {type(exc).__name__}: {exc}", None

    merge_button.click(fn=merge, inputs=[orig_path, ft_path, output_path, beta, protect_emb_pitch_uv, strict_metadata, use_module_overrides, *override_sliders], outputs=[status, output_file])
