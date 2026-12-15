import sys
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import merge_infer_to_pretrain as merge


def weights(value):
    value = float(value)
    return {
        "enc_p.proj.weight": torch.full((2, 2), value),
        "enc_p.emb_pitch.weight": torch.full((256, 2), value),
        "flow.flow.weight": torch.full((2, 2), value),
        "dec.m_source.l_linear.weight": torch.full((2, 2), value),
        "dec.conv_pre.weight": torch.full((2, 2), value),
        "emb_g.weight": torch.full((1, 2), value),
    }


def save_pair(folder, infer_value=0.0, base_value=0.0):
    ic = {"weight": weights(infer_value), "sr": 40000, "f0": 1, "version": "v2", "vocoder": "HiFi-GAN"}
    gc = {"model": weights(base_value), "sr": 40000, "f0": 1, "version": "v2", "vocoder": "HiFi-GAN"}
    ip, gp = folder / "infer.pth", folder / "base.pth"
    torch.save(ic, ip)
    torch.save(gc, gp)
    return ic, ip, gp


class MergeInferToPretrainTests(unittest.TestCase):
    def setUp(self):
        self.folder = ROOT / "tests"

    def tearDown(self):
        for name in ("infer.pth", "base.pth", "refused.pth", "allowed.pth", "out.pth", "saved.pth"):
            path = self.folder / name
            if path.exists():
                path.unlink()

    def test_lineage_assessment_and_cross_lineage_refusal_or_override(self):
        with nullcontext(self.folder) as tmp:
            folder = Path(tmp)
            _, ip, gp = save_pair(folder)
            report = merge._assess_lineage(weights(0), weights(0))
            self.assertEqual(report["lineage"], "SAME_LINEAGE")
            _, ip, gp = save_pair(folder, infer_value=1.0, base_value=0.0)
            self.assertEqual(merge._assess_lineage(weights(1), weights(0))["lineage"], "CROSS_LINEAGE")
            ok, message, saved = merge.merge_and_verify(str(ip), str(gp), str(folder / "refused.pth"), verify=False, alpha_dec=0.5)
            self.assertFalse(ok)
            self.assertIsNone(saved)
            self.assertIn("CROSS_LINEAGE blend refused", message)
            ok, message, saved = merge.merge_and_verify(str(ip), str(gp), str(folder / "allowed.pth"), verify=False, alpha_dec=0.5, allow_cross_lineage_blend=True)
            self.assertTrue(ok, message)
            self.assertIsNotNone(saved)

    def test_dec_m_source_and_dec_blend_independently(self):
        merged = merge._blend_weights(weights(1), weights(0), alpha_enc_p=1, alpha_flow=1, alpha_dec=.25, alpha_m_source=.75, alpha_emb_pitch=1, emb_pitch_range_blend=False, emb_pitch_core_min_hz=110, emb_pitch_core_max_hz=440, emb_pitch_edge_alpha=0, emb_pitch_transition_bins=12, lines=[])
        self.assertTrue(torch.allclose(merged["dec.conv_pre.weight"], torch.full((2, 2), .25)))
        self.assertTrue(torch.allclose(merged["dec.m_source.l_linear.weight"], torch.full((2, 2), .75)))

    def test_pitch_row_zero_protection_and_range_edge_decay(self):
        blended = merge._blend_weights(weights(1), weights(0), alpha_enc_p=1, alpha_flow=1, alpha_dec=1, alpha_m_source=1, alpha_emb_pitch=.8, emb_pitch_range_blend=True, emb_pitch_core_min_hz=110, emb_pitch_core_max_hz=440, emb_pitch_edge_alpha=0, emb_pitch_transition_bins=12, lines=[])
        pitch = blended["enc_p.emb_pitch.weight"][:, 0]
        self.assertAlmostEqual(float(pitch[0]), .8, places=6)
        self.assertAlmostEqual(float(pitch[100]), .8, places=6)
        self.assertLess(float(pitch[1]), .8)
        self.assertLess(float(pitch[255]), .8)

    def test_defaults_are_hard_overwrite(self):
        with nullcontext(self.folder) as tmp:
            folder = Path(tmp)
            _, ip, gp = save_pair(folder, infer_value=1, base_value=0)
            ok, report, saved = merge.merge_and_verify(str(ip), str(gp), str(folder / "out.pth"), verify=False)
            self.assertTrue(ok, report)
            output = torch.load(saved, map_location="cpu", weights_only=True)["model"]
            for key, value in weights(1).items():
                self.assertTrue(torch.equal(output[key], value.float()), key)
            self.assertIn("enc_p=1", report)

    def test_v4_reports_four_pitch_sweeps_including_pitch_zero(self):
        with nullcontext(self.folder) as tmp:
            folder = Path(tmp)
            checkpoint, _, _ = save_pair(folder)
            output = folder / "saved.pth"
            torch.save({"model": weights(0)}, output)
            calls = []

            class FakeSynth:
                segment_size = 32
                spec_channels = 1025
                def __init__(self, *args, **kwargs): pass
                def load_state_dict(self, state, strict=True): pass
                def train(self): return self
                def zero_grad(self, **kwargs): pass
                def __call__(self, phone, lengths, pitch=None, pitchf=None, y=None, y_lengths=None, ds=None):
                    calls.append((pitch.detach().clone(), pitchf.detach().clone()))
                    out = torch.ones((1, 1, 16)) * (1 + float(pitchf.float().mean()) / 1000)
                    return out, None, None, None, (None, None, None)

            fake_module = types.ModuleType("rvc.lib.algorithm.synthesizers")
            fake_module.Synthesizer = FakeSynth
            lines = []
            with patch.dict(sys.modules, {"rvc.lib.algorithm.synthesizers": fake_module}):
                ok = merge._verify(checkpoint, output, None, lines)
            self.assertTrue(ok, "\n".join(lines))
            self.assertEqual(len(calls), 5)  # Existing V4 pass plus four deterministic sweeps.
            self.assertTrue(torch.equal(calls[1][0], torch.zeros_like(calls[1][0])))
            for band in ("unvoiced", "low", "mid", "high"):
                self.assertTrue(any(f"V4 sweep {band}: rms=" in line and "peak=" in line for line in lines), band)


if __name__ == "__main__":
    unittest.main()
