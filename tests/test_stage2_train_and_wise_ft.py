import importlib.util
import os
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rvc.train.optim_utils import build_optimizers, build_schedulers, compute_adv_scale, get_alignment_stage
spec = importlib.util.spec_from_file_location("wise_ft_merge", ROOT / "tools" / "wise_ft_merge.py")
wise = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wise)


class TrainStage2Tests(unittest.TestCase):
    def test_optimizer_groups_and_scheduler_multi_lr(self):
        class Generator(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.enc_q = torch.nn.Linear(2, 2)
                self.dec = torch.nn.Linear(2, 2)
                self.emb_g = torch.nn.Embedding(3, 2)
        g, d = build_optimizers(Generator(), torch.nn.Linear(2, 2), learning_rate=0.01,
                                g_dec_lr_mult=0.4, g_emb_g_lr_mult=0.5)
        by_lr = {round(group["lr"], 5): sum(p.numel() for p in group["params"]) for group in g.param_groups}
        self.assertEqual(set(by_lr), {0.004, 0.005, 0.01})
        self.assertEqual(len(g.param_groups), 3)
        sg, sd = build_schedulers(g, d, total_epoch=10, epoch_str=1, lr_decay=0.99,
                                  use_cosine_lr=True, base_lr_g=[x["lr"] for x in g.param_groups],
                                  base_lr_d=[x["lr"] for x in d.param_groups])
        self.assertEqual(len(sg.optimizer.param_groups), 3)
        self.assertEqual(len(sd.optimizer.param_groups), 1)

    def test_alignment_stages_and_adv_scale(self):
        self.assertEqual([get_alignment_stage(i, 2, 3) for i in range(1, 7)],
                         ["enc_q", "enc_q", "flow", "flow", "flow", "full"])
        self.assertEqual(compute_adv_scale(3, 2, 3, 4), 0.25)
        self.assertEqual(compute_adv_scale(9, 2, 3, 4), 1.0)
        self.assertEqual(compute_adv_scale(1, 0, 0, 0), 1.0)

    def _exercise_merge(self, schema):
        temp = ROOT / "tests" / ".stage2_wise_test"
        temp.mkdir(exist_ok=True)
        try:
            orig_state = {"enc_p.emb_pitch.weight": torch.tensor([[1., 1.], [2., 2.]]),
                          "flow.x": torch.tensor([1.]), "dec.x": torch.tensor([1.]),
                          "dec.m_source.x": torch.tensor([1.]), "emb_g.x": torch.tensor([1.])}
            ft_state = {key: value + 2 for key, value in orig_state.items()}
            base = {"config": [1], "sr": "40k", "f0": 1, "version": "v2", "vocoder": "HiFi-GAN", "info": "source"}
            orig = dict(base); ft = dict(base)
            orig[schema] = orig_state; ft[schema] = ft_state
            op, fp, out = (os.path.join(temp, x) for x in ("orig.pth", "ft.pth", "out.pth"))
            with open(op, "wb") as f: torch.save(orig, f)
            with open(fp, "wb") as f: torch.save(ft, f)
            result = wise.wise_ft_merge(op, fp, out, beta=0.5, beta_flow=0.25,
                                        beta_m_source=0.0, protect_emb_pitch_uv=True)
            state = result[schema]
            self.assertTrue(torch.equal(state["enc_p.emb_pitch.weight"][0], orig_state["enc_p.emb_pitch.weight"][0]))
            self.assertTrue(torch.equal(state["enc_p.emb_pitch.weight"][1], torch.tensor([3., 3.])))
            self.assertEqual(state["flow.x"].item(), 1.5)
            self.assertEqual(state["dec.x"].item(), 2.0)
            self.assertEqual(state["dec.m_source.x"].item(), 1.0)
            self.assertEqual(state["emb_g.x"].item(), 2.0)
            for key in ("config", "sr", "f0", "version", "vocoder"):
                self.assertEqual(result[key], base[key])
            self.assertIn("beta_uv=0.0", result["info"])
            self.assertTrue(os.path.isfile(out))
        finally:
            for name in ("orig.pth", "ft.pth", "out.pth"):
                (temp / name).unlink(missing_ok=True)

    def test_wise_merge_inference_schema(self):
        self._exercise_merge("weight")

    def test_wise_merge_base_schema(self):
        self._exercise_merge("model")


if __name__ == "__main__":
    unittest.main()

