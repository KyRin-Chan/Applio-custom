#!/usr/bin/env python3
"""Merge an RVC inference checkpoint into a matching pretrained generator."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

import torch


def _load_checkpoint(path: Path, *, weights_only: bool = False) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=weights_only)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint must contain a dictionary: {path}")
    return checkpoint


def _row_norms(weight: torch.Tensor) -> tuple[float, float | None]:
    values = weight.detach().float()
    row_zero = float(torch.linalg.vector_norm(values[0]).item())
    remainder = None
    if values.shape[0] > 1:
        remainder = float(torch.linalg.vector_norm(values[1:], dim=1).mean().item())
    return row_zero, remainder


def _embedding_report(infer_weights: dict, base_weights: dict, lines: list[str]) -> None:
    infer_embedding = infer_weights.get("emb_g.weight")
    base_embedding = base_weights.get("emb_g.weight")
    for label, weight in (("infer", infer_embedding), ("base-g", base_embedding)):
        if weight is None:
            lines.append(f"emb_g.weight {label}: absent")
        elif weight.ndim != 2 or weight.shape[0] == 0:
            lines.append(f"emb_g.weight {label}: shape={tuple(weight.shape)}; norms unavailable")
        else:
            row0, remainder = _row_norms(weight)
            lines.append(f"emb_g.weight {label}: shape={tuple(weight.shape)}, row0_l2={row0:.8g}, rows1..N_mean_l2={'n/a' if remainder is None else f'{remainder:.8g}'}")
    if infer_embedding is None or base_embedding is None:
        return
    if infer_embedding.ndim != 2 or base_embedding.ndim != 2 or infer_embedding.shape[1] != base_embedding.shape[1]:
        lines.append("emb_g.weight max_abs_diff: unavailable (embedding shapes differ)")
        return
    rows = min(infer_embedding.shape[0], base_embedding.shape[0])
    diff = (infer_embedding[:rows].float() - base_embedding[:rows].float()).abs()
    lines.append(f"emb_g.weight max_abs_diff: {float(diff.max().item()):.8g} (compared_rows={rows})" if diff.numel() else "emb_g.weight max_abs_diff: n/a")


def _check(infer_checkpoint: dict, base_g_checkpoint: dict) -> tuple[dict, dict]:
    infer_weights = infer_checkpoint["weight"]
    base_weights = base_g_checkpoint["model"]
    if not isinstance(infer_weights, dict) or not isinstance(base_weights, dict):
        raise TypeError("infer['weight'] and base_g['model'] must be dictionaries")
    only_in_infer = sorted(set(infer_weights) - set(base_weights))
    only_in_base_g = sorted(set(base_weights) - set(infer_weights))
    if only_in_infer:
        raise ValueError(f"Keys only in infer: {only_in_infer}")
    unexpected = [key for key in only_in_base_g if not key.startswith("enc_q.")]
    if unexpected:
        raise ValueError(f"Keys only in base G outside enc_q.*: {unexpected}")
    for key in set(infer_weights).intersection(base_weights):
        iv, bv = infer_weights[key], base_weights[key]
        if not isinstance(iv, torch.Tensor) or not isinstance(bv, torch.Tensor):
            raise TypeError(f"Checkpoint value for {key!r} is not a tensor")
        if iv.shape != bv.shape:
            raise ValueError(f"Shape mismatch for {key}: infer={tuple(iv.shape)}, base-g={tuple(bv.shape)}")
    return infer_weights, base_weights


def inspect_compatibility(infer_path: str, base_g_path: str, base_d_path: str | None = None) -> tuple[bool, str]:
    lines: list[str] = []
    try:
        infer_file, base_file = Path(infer_path), Path(base_g_path)
        if not infer_file.is_file():
            raise FileNotFoundError(f"Infer checkpoint not found: {infer_file}")
        if not base_file.is_file():
            raise FileNotFoundError(f"Base G checkpoint not found: {base_file}")
        ic = _load_checkpoint(infer_file)
        gc = _load_checkpoint(base_file)
        iw, gw = _check(ic, gc)
        lines.extend(["Compatibility: PASS", f"only_in_infer: []", f"only_in_base_g (enc_q.*): {sorted(set(gw) - set(iw))}"])
        for key in ("sr", "f0", "version", "vocoder"):
            value = ic.get(key, ic.get("config", [None])[-1] if key == "sr" and isinstance(ic.get("config"), (list, tuple)) and ic.get("config") else "n/a")
            lines.append(f"{key}: {value}")
        lines.append(f"Tensor counts: infer={len(iw)}, base_g={len(gw)}")
        lines.append(f"Dtypes: infer={sorted({str(v.dtype) for v in iw.values() if isinstance(v, torch.Tensor)})}, base_g={sorted({str(v.dtype) for v in gw.values() if isinstance(v, torch.Tensor)})}")
        _embedding_report(iw, gw, lines)
        if base_d_path:
            dp = Path(base_d_path)
            if not dp.is_file():
                raise FileNotFoundError(f"Base D checkpoint not found: {dp}")
            dc = _load_checkpoint(dp)
            dm = dc["model"]
            if not isinstance(dm, dict):
                raise TypeError("base_d['model'] must be a dictionary")
            ids = sorted({int(key.split(".")[1]) for key in dm if key.startswith("discriminators.") and len(key.split(".")) > 1 and key.split(".")[1].isdigit()})
            lines.append(f"D discriminators: count={len(ids)}, indices={ids}")
        return True, "\n".join(lines)
    except Exception as exc:
        lines.append(f"Error: {type(exc).__name__}: {exc}")
        return False, "\n".join(lines)


def _resolve_sample_rate(checkpoint: dict[str, Any]) -> int:
    config = checkpoint.get("config")
    value = config[-1] if isinstance(config, (list, tuple)) and config else checkpoint.get("sr")
    if value is None:
        raise ValueError("Infer checkpoint has neither config[-1] nor sr")
    try:
        rate = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Cannot parse sample rate from {value!r}") from exc
    if rate <= 0:
        raise ValueError(f"Sample rate must be positive, got {rate}")
    return rate


def _verify(infer_checkpoint: dict, output_path: Path, base_d_path: str | None, lines: list[str]) -> bool:
    results: list[tuple[str, str]] = []
    net_g = net_d = None
    reloaded_g = None
    def record(name, fn):
        try:
            fn()
            results.append((name, "PASS"))
        except Exception as exc:
            results.append((name, f"FAIL: {type(exc).__name__}: {exc}"))
            lines.append(f"{name} FAIL: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
    def v1():
        nonlocal reloaded_g
        saved = torch.load(output_path, map_location="cpu", weights_only=True)
        reloaded_g = saved["model"]
        if not isinstance(reloaded_g, dict) or not all(isinstance(v, torch.Tensor) for v in reloaded_g.values()):
            raise TypeError("Saved model is not a tensor-only state dictionary")
    record("V1", v1)
    v1_ok = results[-1][1] == "PASS"
    def v2():
        nonlocal net_g
        if not v1_ok or reloaded_g is None: raise RuntimeError("V1 did not produce reloaded generator weights")
        root = Path(__file__).resolve().parents[1]
        if str(root) not in sys.path: sys.path.insert(0, str(root))
        from rvc.lib.algorithm.synthesizers import Synthesizer
        rate = _resolve_sample_rate(infer_checkpoint)
        with (root / "rvc" / "configs" / f"{rate}.json").open(encoding="utf-8") as f: config = json.load(f)
        cfg = {k: v for k, v in config["model"].items() if k not in {"spec_channels", "segment_size", "spk_embed_dim", "sr", "use_f0", "vocoder", "checkpointing", "randomized", "fp32_precision_guard"}}
        net_g = Synthesizer(config["data"]["filter_length"] // 2 + 1, config["train"]["segment_size"] // config["data"]["hop_length"], **cfg, spk_embed_dim=reloaded_g["emb_g.weight"].shape[0], use_f0=bool(infer_checkpoint.get("f0", 1)), sr=rate, vocoder=infer_checkpoint.get("vocoder", "HiFi-GAN"), checkpointing=False, randomized=True, fp32_precision_guard=False)
        net_g.load_state_dict(reloaded_g, strict=True); net_g.train()
    record("V2", v2)
    v2_ok = results[-1][1] == "PASS"
    def v3():
        nonlocal net_d
        if not base_d_path: return
        root = Path(__file__).resolve().parents[1]
        if str(root) not in sys.path: sys.path.insert(0, str(root))
        from rvc.lib.algorithm.discriminators import MultiPeriodDiscriminator
        dc = _load_checkpoint(Path(base_d_path), weights_only=True)
        net_d = MultiPeriodDiscriminator(use_spectral_norm=False, checkpointing=False, version="v2", fp32_precision_guard=False)
        net_d.load_state_dict(dc["model"], strict=True); net_d.train()
    record("V3", v3)
    v3_ok = results[-1][1] == "PASS"
    def v4():
        if not v1_ok or not v2_ok or net_g is None: raise RuntimeError("V1/V2 must pass before V4")
        if base_d_path and (not v3_ok or net_d is None): raise RuntimeError("V3 must pass before discriminator V4 checks")
        seq_len = max(int(getattr(net_g, "segment_size", 32)) + 8, 40)
        channels = int(getattr(net_g, "spec_channels", 1025))
        phone = torch.randn(1, seq_len, 768); lengths = torch.tensor([seq_len]); pitch = torch.randint(1, 255, (1, seq_len)); pitchf = torch.rand(1, seq_len) * 200 + 100; spec = torch.rand(1, channels, seq_len); sid = torch.zeros(1, dtype=torch.long)
        net_g.zero_grad(set_to_none=True)
        if net_d is not None: net_d.zero_grad(set_to_none=True)
        yhat, _, _, _, latent = net_g(phone, lengths, pitch=pitch, pitchf=pitchf, y=spec, y_lengths=lengths, ds=sid)
        if not isinstance(yhat, torch.Tensor) or not torch.isfinite(yhat).all(): raise RuntimeError("Synthesizer output y_hat is not finite")
        if net_d is None: return
        real_out, fake_out, _, _ = net_d(torch.rand_like(yhat), yhat)
        z_p = latent[1]
        if not isinstance(z_p, torch.Tensor): raise TypeError("Synthesizer forward did not return a tensor z_p")
        outs = real_out + fake_out
        if not outs: raise RuntimeError("Discriminator returned no outputs")
        (yhat.float().mean() + z_p.float().square().mean() + sum(x.float().mean() for x in outs)).backward()
        def valid(module):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            return bool(grads) and all(torch.isfinite(g).all() for g in grads) and any(torch.count_nonzero(g).item() for g in grads)
        for name, module in (("enc_q", net_g.enc_q), ("dec", net_g.dec), ("flow", net_g.flow), ("net_d", net_d)):
            if not valid(module): raise RuntimeError(f"{name} lacks finite, nonzero gradients")
    record("V4", v4)
    for name, status in results: lines.append(f"{name}: {status}")
    lines.append("Verification summary: " + ", ".join(f"{name} {status}" for name, status in results))
    return all(status == "PASS" for _, status in results)


def merge_and_verify(infer_path: str, base_g_path: str, out_path: str, base_d_path: str | None = None, speaker_id: int | None = None, verify: bool = True, copy_base_d: bool = False, out_d_path: str | None = None) -> tuple[bool, str, str | None]:
    lines: list[str] = []
    saved_path = None
    try:
        ok, report = inspect_compatibility(infer_path, base_g_path, base_d_path)
        lines.append(report)
        if not ok: return False, "\n".join(lines), None
        ic = _load_checkpoint(Path(infer_path)); gc = _load_checkpoint(Path(base_g_path))
        iw, gw = _check(ic, gc)
        merged = {key: (iw[key] if key in iw else value).float().contiguous() for key, value in gw.items()}
        if speaker_id is not None:
            emb = merged.get("emb_g.weight")
            if emb is None: raise ValueError("emb_g.weight is missing; cannot select speaker")
            if speaker_id < 0 or speaker_id >= emb.shape[0]: raise ValueError(f"speaker-id {speaker_id} is outside embedding rows 0..{emb.shape[0]-1}")
            merged["emb_g.weight"] = emb[speaker_id:speaker_id + 1].contiguous()
        out = Path(out_path); out.parent.mkdir(parents=True, exist_ok=True); torch.save({"model": merged}, out); saved_path = str(out)
        lines.append(f"Saved merged checkpoint: {out}")
        if copy_base_d and base_d_path and out_d_path and Path(base_d_path).resolve() != Path(out_d_path).resolve():
            dest = Path(out_d_path); dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(base_d_path, dest); lines.append(f"Copied base D checkpoint: {dest}")
        verified = _verify(ic, out, base_d_path, lines) if verify else True
        return verified, "\n".join(lines), saved_path
    except Exception as exc:
        lines.append(f"Error: {type(exc).__name__}: {exc}")
        return False, "\n".join(lines), saved_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge an RVC inference checkpoint with a matching pretrained G checkpoint.")
    parser.add_argument("--infer", required=True, type=Path, help="RVC inference .pth")
    parser.add_argument("--base-g", required=True, type=Path, help="Matching pretrained G_*.pth")
    parser.add_argument("--base-d", type=Path, help="Pretrained D_*.pth for verification")
    parser.add_argument("--out", required=True, type=Path, help="Merged G checkpoint output")
    parser.add_argument("--speaker-id", type=int, default=None)
    parser.add_argument("--verify", action="store_true", help="Load and run model verification")
    args = parser.parse_args()
    ok, report, _ = merge_and_verify(str(args.infer), str(args.base_g), str(args.out), str(args.base_d) if args.base_d else None, args.speaker_id, args.verify)
    print(report)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
