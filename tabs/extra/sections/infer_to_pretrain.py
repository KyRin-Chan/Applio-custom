import os
import sys
from pathlib import Path

import gradio as gr

now_dir = os.getcwd()
sys.path.append(now_dir)

from assets.i18n.i18n import I18nAuto
from assets.app_shell import step_card
from tools.merge_infer_to_pretrain import inspect_compatibility, merge_and_verify

i18n = I18nAuto()


def _clean_path(value):
    return str(value or "").strip().strip('"').strip("'")


def _upload_to_path(value):
    if value:
        gr.Info(i18n("Checkpoint added. Its path is now filled in."))
        return str(value), None
    return gr.update(), None


def infer_to_pretrain_tab():
    with step_card(1, "Source Checkpoints", i18n, description="Select the inference checkpoint and matching pretrained generator, with an optional discriminator."):
        with gr.Row():
            with gr.Column():
                infer_dropbox = gr.File(label=i18n("Drop infer checkpoint here or browse"), file_types=[".pth"], type="filepath")
                infer_path = gr.Textbox(label=i18n("Infer checkpoint path"), value="", interactive=True, placeholder=i18n("Enter checkpoint path"))
            with gr.Column():
                base_g_dropbox = gr.File(label=i18n("Drop base G checkpoint here or browse"), file_types=[".pth"], type="filepath")
                base_g_path = gr.Textbox(label=i18n("Base G checkpoint path"), value="", interactive=True, placeholder=i18n("Enter checkpoint path"))
                base_d_dropbox = gr.File(label=i18n("Drop base D checkpoint here or browse (optional)"), file_types=[".pth"], type="filepath")
                base_d_path = gr.Textbox(label=i18n("Base D checkpoint path (optional)"), value="", interactive=True, placeholder=i18n("Enter checkpoint path"))
    with step_card(2, "Merge Options", i18n, description="Choose output names and options for single speaker models, discriminator copying and verification."):
        output_name = gr.Textbox(label=i18n("Output name"), value="", interactive=True)
        output_dir = gr.Textbox(label=i18n("Output directory"), value=os.path.join("rvc", "models", "pretraineds", "custom"), interactive=True)
        with gr.Row():
            single_speaker_mode = gr.Checkbox(label=i18n("Single speaker mode"), value=True, info=i18n("For single speaker fine-tuning, keep only one embedding row to avoid averaging 109 rows."))
            speaker_id = gr.Number(label=i18n("Speaker ID"), value=0, precision=0, minimum=0, interactive=True)
            copy_base_d = gr.Checkbox(label=i18n("Copy base D checkpoint"), value=True)
            run_verify = gr.Checkbox(label=i18n("Run V1–V4 verification"), value=True)
        single_speaker_mode.change(fn=lambda enabled: gr.update(interactive=enabled), inputs=single_speaker_mode, outputs=speaker_id)
        with gr.Accordion(i18n("Advanced Module & Pitch-Range Blend"), open=False):
            with gr.Row():
                alpha_enc_p = gr.Slider(0, 1, value=1.0, step=0.05, label=i18n("Alpha enc_p"), info=i18n("1.0 = 100% inference-model weights; 0.0 = 100% base-model weights."))
                alpha_flow = gr.Slider(0, 1, value=1.0, step=0.05, label=i18n("Alpha flow"), info=i18n("1.0 = 100% inference-model weights; 0.0 = 100% base-model weights."))
                alpha_dec = gr.Slider(0, 1, value=1.0, step=0.05, label=i18n("Alpha dec"), info=i18n("1.0 = 100% inference-model weights; 0.0 = 100% base-model weights."))
            with gr.Row():
                alpha_m_source = gr.Slider(0, 1, value=1.0, step=0.05, label=i18n("Alpha dec.m_source"), info=i18n("1.0 = 100% inference-model weights; 0.0 = 100% base-model weights."))
                alpha_emb_pitch = gr.Slider(0, 1, value=1.0, step=0.05, label=i18n("Alpha emb_pitch"), info=i18n("1.0 = 100% inference-model weights; 0.0 = 100% base-model weights."))
            with gr.Row():
                emb_pitch_range_blend = gr.Checkbox(label=i18n("Blend emb_pitch by pitch range"), value=False, info=i18n("Keep inference-model emb_pitch in the core Hz range, then smoothly transition to the edge coefficient outside it (12-bin transition by default)."))
            with gr.Row():
                emb_pitch_edge_alpha = gr.Slider(0, 1, value=0.0, step=0.05, label=i18n("emb_pitch edge alpha"), info=i18n("Blend weight outside the core range: 0.0 = base model; 1.0 = inference model."), interactive=False)
                emb_pitch_core_min_hz = gr.Number(label=i18n("emb_pitch core minimum Hz"), value=110.0, minimum=1, info=i18n("Lower Hz limit of the core voiced pitch range."), interactive=False)
                emb_pitch_core_max_hz = gr.Number(label=i18n("emb_pitch core maximum Hz"), value=440.0, minimum=1, info=i18n("Upper Hz limit of the core voiced pitch range."), interactive=False)
            with gr.Row():
                allow_cross_lineage_blend = gr.Checkbox(label=i18n("Allow cross-lineage blending"), value=False, info=i18n("Cross-lineage model blending is blocked by default to prevent distortion. Enable to force it."))
            emb_pitch_range_blend.change(fn=lambda enabled: [gr.update(interactive=enabled)] * 3, inputs=emb_pitch_range_blend, outputs=[emb_pitch_edge_alpha, emb_pitch_core_min_hz, emb_pitch_core_max_hz])
    with step_card(3, "Merge & Verify", i18n, description="Check checkpoint compatibility, then merge and validate the pretrained generator."):
        with gr.Row():
            check_button = gr.Button(i18n("Check Compatibility"))
            merge_button = gr.Button(i18n("Merge to Pretrain"), variant="primary")
        with gr.Row(equal_height=True, elem_classes="applio-output-row"):
            output_info = gr.Textbox(label=i18n("Merge and verification report"), value="", lines=12, interactive=False)
            output_file = gr.File(label=i18n("Download Merged G"), type="filepath", interactive=False)

    def _paths(infer, base_g, base_d):
        paths = tuple(_clean_path(v) for v in (infer, base_g, base_d))
        if not paths[0] or not paths[1]:
            raise ValueError(i18n("Provide both an infer checkpoint and a base G checkpoint."))
        return paths

    def check(infer, base_g, base_d):
        try:
            infer, base_g, base_d = _paths(infer, base_g, base_d)
            ok, report = inspect_compatibility(infer, base_g, base_d or None)
            (gr.Info if ok else gr.Warning)(i18n("Compatibility check passed.") if ok else i18n("Compatibility check failed."))
            return report, None
        except Exception as exc:
            gr.Warning(i18n("Compatibility check failed."))
            return f"{i18n('Error')}: {type(exc).__name__}: {exc}", None

    def merge(infer, base_g, base_d, name, directory, single, sid, copy_d, verify, a_enc_p, a_flow, a_dec, a_m_source, a_emb_pitch, range_blend, core_min, core_max, edge_alpha, allow_cross):
        try:
            infer, base_g, base_d = _paths(infer, base_g, base_d)
            clean_name = _clean_path(name)
            while clean_name.startswith(("G_", "D_")):
                clean_name = clean_name[2:]
            if clean_name.lower().endswith(".pth"):
                clean_name = clean_name[:-4]
            if not clean_name:
                clean_name = Path(infer).stem
            out_dir = Path(_clean_path(directory) or os.path.join("rvc", "models", "pretraineds", "custom"))
            out_g = out_dir / f"G_{clean_name}.pth"
            out_d = out_dir / f"D_{clean_name}.pth"
            selected_speaker = int(sid or 0) if single else None
            ok, report, saved = merge_and_verify(infer, base_g, str(out_g), base_d or None, selected_speaker, bool(verify), bool(copy_d), str(out_d), alpha_enc_p=float(a_enc_p), alpha_flow=float(a_flow), alpha_dec=float(a_dec), alpha_m_source=float(a_m_source), alpha_emb_pitch=float(a_emb_pitch), emb_pitch_range_blend=bool(range_blend), emb_pitch_core_min_hz=float(core_min), emb_pitch_core_max_hz=float(core_max), emb_pitch_edge_alpha=float(edge_alpha), allow_cross_lineage_blend=bool(allow_cross))
            if ok:
                gr.Info(i18n("Pretrained generator merged successfully."))
            else:
                gr.Warning(i18n("Merge or verification failed."))
            return report, saved
        except Exception as exc:
            gr.Warning(i18n("Merge or verification failed."))
            return f"{i18n('Error')}: {type(exc).__name__}: {exc}", None

    check_button.click(fn=check, inputs=[infer_path, base_g_path, base_d_path], outputs=[output_info, output_file])
    merge_button.click(fn=merge, inputs=[infer_path, base_g_path, base_d_path, output_name, output_dir, single_speaker_mode, speaker_id, copy_base_d, run_verify, alpha_enc_p, alpha_flow, alpha_dec, alpha_m_source, alpha_emb_pitch, emb_pitch_range_blend, emb_pitch_core_min_hz, emb_pitch_core_max_hz, emb_pitch_edge_alpha, allow_cross_lineage_blend], outputs=[output_info, output_file])
    for dropbox, textbox in ((infer_dropbox, infer_path), (base_g_dropbox, base_g_path), (base_d_dropbox, base_d_path)):
        dropbox.upload(fn=_upload_to_path, inputs=dropbox, outputs=[textbox, dropbox])
