#!/usr/bin/env python3
"""Merge an RVC inference checkpoint into a matching pretrained generator."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import traceback
import math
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


_METADATA = ("sr", "f0", "version", "vocoder")


def _metadata_value(checkpoint: dict, key: str):
    if key == "sr":
        config = checkpoint.get("config")
        return config[-1] if isinstance(config, (list, tuple)) and config else checkpoint.get("sr")
    return checkpoint.get(key)


def _validate_metadata(infer_checkpoint: dict, base_checkpoint: dict, strict: bool = True) -> list[str]:
    lines = [f"Strict metadata: {'enabled' if strict else 'disabled'}"]
    errors = []
    for key in _METADATA:
        iv, bv = _metadata_value(infer_checkpoint, key), _metadata_value(base_checkpoint, key)
        lines.append(f"Metadata {key}: infer={iv!r}, base={bv!r}")
        if iv is None:
            continue
        if key == "sr":
            try:
                valid = int(iv) > 0
            except (TypeError, ValueError):
                valid = False
        elif key == "f0":
            valid = isinstance(iv, (bool, int, float)) and iv in (0, 1, False, True)
        elif key == "version":
            valid = isinstance(iv, str) and bool(iv.strip())
        else:
            valid = isinstance(iv, str) and bool(iv.strip())
        if not valid:
            errors.append(f"Infer metadata {key}={iv!r} is invalid")
        if strict and iv is not None and bv is not None and str(iv).lower() != str(bv).lower():
            errors.append(f"Metadata conflict for {key}: infer={iv!r}, base={bv!r}")
    if errors:
        raise ValueError("; ".join(errors))
    return lines


def _weight_group(key: str) -> str:
    if key == "enc_p.emb_pitch.weight": return "emb_pitch"
    if key.startswith("enc_p."): return "enc_p"
    if key.startswith("flow."): return "flow"
    if key.startswith("dec.m_source."): return "dec_m_source"
    if key.startswith("dec."): return "dec"
    if key.startswith("emb_g."): return "emb_g"
    return "other"


def _assess_lineage(infer_weights: dict, base_weights: dict) -> dict[str, Any]:
    groups = {name: [] for name in ("enc_p", "flow", "dec")}
    for key in set(infer_weights).intersection(base_weights):
        group = _weight_group(key)
        a, b = infer_weights[key], base_weights[key]
        if group not in groups or not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
            continue
        if not (a.is_floating_point() and b.is_floating_point()):
            continue
        groups[group].append((a.detach().float().reshape(-1), b.detach().float().reshape(-1)))
    metrics = {}
    cosines, distances = [], []
    for name, pairs in groups.items():
        if not pairs:
            metrics[name] = {"cosine": None, "relative_l2": None, "tensors": 0}
            continue
        a = torch.cat([p[0] for p in pairs]); b = torch.cat([p[1] for p in pairs])
        if torch.linalg.vector_norm(a).item() == 0 and torch.linalg.vector_norm(b).item() == 0:
            cosine = 1.0
        else:
            cosine = float(torch.nn.functional.cosine_similarity(a, b, dim=0, eps=1e-8).item())
        rel = float((torch.linalg.vector_norm(a - b) / (torch.linalg.vector_norm(b) + 1e-8)).item())
        metrics[name] = {"cosine": cosine, "relative_l2": rel, "tensors": len(pairs)}
        cosines.append(cosine); distances.append(rel)
    mean_cos = sum(cosines) / len(cosines) if cosines else float("nan")
    mean_rel = sum(distances) / len(distances) if distances else float("inf")
    lineage = "SAME_LINEAGE" if cosines and mean_cos >= .75 and mean_rel <= .85 else "CROSS_LINEAGE"
    return {"lineage": lineage, "modules": metrics, "mean_cosine": mean_cos, "mean_relative_l2": mean_rel}


def _lineage_report(assessment: dict, lines: list[str]) -> None:
    lines.append(f"Lineage: {assessment['lineage']} (core mean cosine={assessment['mean_cosine']:.6g}, relative L2={assessment['mean_relative_l2']:.6g})")
    for name, metric in assessment["modules"].items():
        cosine = "n/a" if metric["cosine"] is None else f"{metric['cosine']:.6g}"
        relative = "n/a" if metric["relative_l2"] is None else f"{metric['relative_l2']:.6g}"
        lines.append(f"Lineage {name}: cosine={cosine}, relative_l2={relative}, tensors={metric['tensors']}")


def inspect_compatibility(infer_path: str, base_g_path: str, base_d_path: str | None = None, strict_metadata: bool = True) -> tuple[bool, str]:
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
        lines.extend(_validate_metadata(ic, gc, strict_metadata))
        _lineage_report(_assess_lineage(iw, gw), lines)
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


def _pitch_core_bins(core_min_hz: float, core_max_hz: float) -> tuple[int, int]:
    if core_min_hz <= 0 or core_max_hz < core_min_hz:
        raise ValueError("Pitch core range must satisfy 0 < min_hz <= max_hz")
    mel_min = 1127.0 * math.log1p(50.0 / 700.0)
    mel_max = 1127.0 * math.log1p(1100.0 / 700.0)
    core_low = max(1, min(255, int(round(1 + (1127.0 * math.log1p(core_min_hz / 700.0) - mel_min) / (mel_max - mel_min) * 254))))
    core_high = max(core_low, min(255, int(round(1 + (1127.0 * math.log1p(core_max_hz / 700.0) - mel_min) / (mel_max - mel_min) * 254))))
    return core_low, core_high


def _pitch_blend_weights(alpha: float, core_min_hz: float, core_max_hz: float, edge_alpha: float, transition_bins: int) -> torch.Tensor:
    if not (0.0 <= alpha <= 1.0 and 0.0 <= edge_alpha <= 1.0):
        raise ValueError("Pitch blend alpha values must be between 0 and 1")
    if transition_bins < 0:
        raise ValueError("emb_pitch_transition_bins must be nonnegative")
    core_low, core_high = _pitch_core_bins(core_min_hz, core_max_hz)
    rows = torch.arange(1, 256)
    if transition_bins == 0:
        weights = torch.where((rows >= core_low) & (rows <= core_high), alpha, edge_alpha)
    else:
        dist = torch.maximum((core_low - rows).clamp_min(0), (rows - core_high).clamp_min(0)).float()
        t = (dist / transition_bins).clamp(0, 1)
        smooth = edge_alpha + (alpha - edge_alpha) * (0.5 + 0.5 * torch.cos(math.pi * t))
        weights = torch.where(dist == 0, torch.full_like(smooth, alpha), smooth)
    result = torch.empty(256, dtype=torch.float32)
    result[0] = alpha
    result[1:] = weights
    return result


def _blend_weights(infer_weights: dict, base_weights: dict, *, alpha_enc_p: float, alpha_flow: float, alpha_dec: float, alpha_m_source: float, alpha_emb_pitch: float, emb_pitch_range_blend: bool, emb_pitch_core_min_hz: float, emb_pitch_core_max_hz: float, emb_pitch_edge_alpha: float, emb_pitch_transition_bins: int, lines: list[str]) -> dict:
    alphas = {"enc_p": alpha_enc_p, "flow": alpha_flow, "dec": alpha_dec, "dec_m_source": alpha_m_source, "emb_pitch": alpha_emb_pitch}
    if any(not 0 <= value <= 1 for value in alphas.values()):
        raise ValueError("All module alpha values must be between 0 and 1")
    pitch_weights = _pitch_blend_weights(alpha_emb_pitch, emb_pitch_core_min_hz, emb_pitch_core_max_hz, emb_pitch_edge_alpha, emb_pitch_transition_bins) if emb_pitch_range_blend else None
    merged = {}
    for key, base in base_weights.items():
        if key not in infer_weights:
            merged[key] = base.float().contiguous()
            continue
        infer = infer_weights[key]
        if not (base.is_floating_point() and infer.is_floating_point()):
            merged[key] = infer.contiguous()
            continue
        group = _weight_group(key)
        alpha = alphas.get(group, 1.0)
        if key == "enc_p.emb_pitch.weight" and pitch_weights is not None:
            if base.ndim != 2 or base.shape[0] != 256:
                raise ValueError(f"emb_pitch range blending requires shape [256, C], got {tuple(base.shape)}")
            weights = pitch_weights.to(device=base.device).unsqueeze(1)
            result = weights * infer.float() + (1.0 - weights) * base.float()
        else:
            result = alpha * infer.float() + (1.0 - alpha) * base.float()
        merged[key] = result.contiguous()
    if emb_pitch_range_blend:
        core_low, core_high = _pitch_core_bins(emb_pitch_core_min_hz, emb_pitch_core_max_hz)
        lines.append(f"emb_pitch range blend: core bins=[{core_low}, {core_high}], row-0 protected=True (alpha_emb_pitch={alpha_emb_pitch})")
    else:
        lines.append("emb_pitch range blend: disabled; row-0 protected=True (uses alpha_emb_pitch)")
    return merged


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
        sweep_bands = {
            "unvoiced": (0.0, 0.0),
            "low": (80.0, 130.0),
            "mid": (150.0, 300.0),
            "high": (350.0, 700.0),
        }
        mel_min = 1127.0 * math.log1p(50.0 / 700.0)
        mel_max = 1127.0 * math.log1p(1100.0 / 700.0)
        old_randomized = getattr(net_g, "randomized", None)
        if old_randomized is not None:
            net_g.randomized = False
        with torch.no_grad():
            sweep_phone = torch.linspace(-1.0, 1.0, seq_len * 768).reshape(1, seq_len, 768)
            sweep_spec = torch.linspace(0.0, 1.0, channels * seq_len).reshape(1, channels, seq_len)
            try:
                for band, (lo, hi) in sweep_bands.items():
                    if band == "unvoiced":
                        band_pitch = torch.zeros((1, seq_len), dtype=torch.long)
                        band_pitchf = torch.zeros((1, seq_len), dtype=torch.float32)
                    else:
                        hz = torch.linspace(lo, hi, seq_len).unsqueeze(0)
                        mel = 1127.0 * torch.log1p(hz / 700.0)
                        band_pitch = (1 + torch.round((mel - mel_min) / (mel_max - mel_min) * 254)).clamp(1, 255).long()
                        band_pitchf = hz
                    sweep_y, *_ = net_g(sweep_phone, lengths, pitch=band_pitch, pitchf=band_pitchf, y=sweep_spec, y_lengths=lengths, ds=sid)
                    if not isinstance(sweep_y, torch.Tensor) or not torch.isfinite(sweep_y).all():
                        raise RuntimeError(f"V4 {band} sweep y_hat is not finite")
                    peak = float(sweep_y.detach().float().abs().max().item())
                    rms = float(sweep_y.detach().float().square().mean().sqrt().item())
                    if peak > 10.0:
                        raise RuntimeError(f"V4 {band} sweep is degenerate: peak={peak:.6g} > 10.0")
                    lines.append(f"V4 sweep {band}: rms={rms:.8g}, peak={peak:.8g}")
            finally:
                if old_randomized is not None:
                    net_g.randomized = old_randomized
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


def merge_and_verify(infer_path: str, base_g_path: str, out_path: str, base_d_path: str | None = None, speaker_id: int | None = None, verify: bool = True, copy_base_d: bool = False, out_d_path: str | None = None, alpha_enc_p: float = 1.0, alpha_flow: float = 1.0, alpha_dec: float = 1.0, alpha_m_source: float = 1.0, alpha_emb_pitch: float = 1.0, emb_pitch_range_blend: bool = False, emb_pitch_core_min_hz: float = 110.0, emb_pitch_core_max_hz: float = 440.0, emb_pitch_edge_alpha: float = 0.0, emb_pitch_transition_bins: int = 12, allow_cross_lineage_blend: bool = False, strict_metadata: bool = True) -> tuple[bool, str, str | None]:
    lines: list[str] = []
    saved_path = None
    try:
        ok, report = inspect_compatibility(infer_path, base_g_path, base_d_path, strict_metadata=strict_metadata)
        lines.append(report)
        if not ok: return False, "\n".join(lines), None
        ic = _load_checkpoint(Path(infer_path)); gc = _load_checkpoint(Path(base_g_path))
        iw, gw = _check(ic, gc)
        assessment = _assess_lineage(iw, gw)
        alphas = (alpha_enc_p, alpha_flow, alpha_dec, alpha_m_source, alpha_emb_pitch)
        if (any(alpha < 1.0 for alpha in alphas) or emb_pitch_range_blend) and assessment["lineage"] == "CROSS_LINEAGE" and not allow_cross_lineage_blend:
            raise ValueError("CROSS_LINEAGE blend refused: linear interpolation between unrelated checkpoints can damage model quality. Use hard overwrite (all alpha=1.0 and range blend off), or explicitly enable allow_cross_lineage_blend.")
        lines.append("Blend alphas: " + ", ".join(f"{name}={value:g}" for name, value in (("enc_p", alpha_enc_p), ("flow", alpha_flow), ("dec", alpha_dec), ("m_source", alpha_m_source), ("emb_pitch", alpha_emb_pitch))))
        merged = _blend_weights(iw, gw, alpha_enc_p=alpha_enc_p, alpha_flow=alpha_flow, alpha_dec=alpha_dec, alpha_m_source=alpha_m_source, alpha_emb_pitch=alpha_emb_pitch, emb_pitch_range_blend=emb_pitch_range_blend, emb_pitch_core_min_hz=emb_pitch_core_min_hz, emb_pitch_core_max_hz=emb_pitch_core_max_hz, emb_pitch_edge_alpha=emb_pitch_edge_alpha, emb_pitch_transition_bins=emb_pitch_transition_bins, lines=lines)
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
    for name in ("enc-p", "flow", "dec", "m-source", "emb-pitch"):
        parser.add_argument(f"--alpha-{name}", type=float, default=1.0)
    parser.add_argument("--emb-pitch-range-blend", action="store_true")
    parser.add_argument("--emb-pitch-core-min-hz", type=float, default=110.0)
    parser.add_argument("--emb-pitch-core-max-hz", type=float, default=440.0)
    parser.add_argument("--emb-pitch-edge-alpha", type=float, default=0.0)
    parser.add_argument("--emb-pitch-transition-bins", type=int, default=12)
    parser.add_argument("--allow-cross-lineage-blend", action="store_true")
    parser.add_argument("--no-strict-metadata", dest="strict_metadata", action="store_false", default=True)
    args = parser.parse_args()
    ok, report, _ = merge_and_verify(str(args.infer), str(args.base_g), str(args.out), str(args.base_d) if args.base_d else None, args.speaker_id, args.verify, alpha_enc_p=args.alpha_enc_p, alpha_flow=args.alpha_flow, alpha_dec=args.alpha_dec, alpha_m_source=args.alpha_m_source, alpha_emb_pitch=args.alpha_emb_pitch, emb_pitch_range_blend=args.emb_pitch_range_blend, emb_pitch_core_min_hz=args.emb_pitch_core_min_hz, emb_pitch_core_max_hz=args.emb_pitch_core_max_hz, emb_pitch_edge_alpha=args.emb_pitch_edge_alpha, emb_pitch_transition_bins=args.emb_pitch_transition_bins, allow_cross_lineage_blend=args.allow_cross_lineage_blend, strict_metadata=args.strict_metadata)
    print(report)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
