"""Module-aware WiSE-FT checkpoint fusion for RVC weights."""
import argparse
import copy
import os
import torch


def _state_key(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("weight", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return key, value
        if all(torch.is_tensor(v) for v in checkpoint.values()):
            return None, checkpoint
    raise ValueError("Checkpoint must contain a tensor state dict under 'weight' or 'model'.")


def _module_beta(name, beta, overrides):
    if name.startswith("dec.m_source."):
        return beta if overrides["beta_m_source"] is None else overrides["beta_m_source"]
    if name.startswith("dec."):
        return beta if overrides["beta_dec"] is None else overrides["beta_dec"]
    if name.startswith("enc_p.emb_pitch."):
        return beta if overrides["beta_emb_pitch"] is None else overrides["beta_emb_pitch"]
    if name.startswith("flow."):
        return beta if overrides["beta_flow"] is None else overrides["beta_flow"]
    if name.startswith("emb_g."):
        return beta if overrides["beta_emb_g"] is None else overrides["beta_emb_g"]
    return beta


def wise_ft_merge(orig_path, ft_path, out_path, beta=0.5, beta_enc_p=None,
                  beta_emb_pitch=None, beta_flow=None, beta_dec=None,
                  beta_m_source=None, beta_emb_g=None, protect_emb_pitch_uv=True,
                  strict_metadata=True):
    """Interpolate module weights from orig checkpoint toward fine-tuned checkpoint."""
    orig = torch.load(orig_path, map_location="cpu", weights_only=False)
    ft = torch.load(ft_path, map_location="cpu", weights_only=False)
    orig_key, orig_state = _state_key(orig)
    ft_key, ft_state = _state_key(ft)
    if strict_metadata:
        for key in orig_state.keys() & ft_state.keys():
            if torch.is_tensor(orig_state[key]) and torch.is_tensor(ft_state[key]) and orig_state[key].shape != ft_state[key].shape:
                raise ValueError(f"Tensor shape mismatch for {key}: {orig_state[key].shape} != {ft_state[key].shape}")
    merged = {key: value.clone() if torch.is_tensor(value) else copy.deepcopy(value) for key, value in ft_state.items()}
    overrides = {"beta_enc_p": beta_enc_p, "beta_emb_pitch": beta_emb_pitch,
                 "beta_flow": beta_flow, "beta_dec": beta_dec,
                 "beta_m_source": beta_m_source, "beta_emb_g": beta_emb_g}
    for name, ft_value in ft_state.items():
        orig_value = orig_state.get(name)
        if not torch.is_tensor(ft_value) or not torch.is_tensor(orig_value) or orig_value.shape != ft_value.shape:
            if strict_metadata and torch.is_tensor(ft_value) and torch.is_tensor(orig_value):
                raise ValueError(f"Tensor shape mismatch for {name}")
            continue
        module_beta = (beta_emb_pitch if name.startswith("enc_p.emb_pitch.") and beta_emb_pitch is not None else
                       beta_enc_p if name.startswith("enc_p.") and beta_enc_p is not None else
                       _module_beta(name, beta, overrides))
        if not (torch.is_floating_point(ft_value) and torch.is_floating_point(orig_value)):
            merged[name] = ft_value.clone()
            continue
        value = orig_value.to(dtype=ft_value.dtype) * (1.0 - float(module_beta)) + ft_value * float(module_beta)
        if protect_emb_pitch_uv and name == "enc_p.emb_pitch.weight" and value.ndim >= 1:
            value[0].copy_(orig_value[0].to(dtype=value.dtype))
        merged[name] = value
    if ft_key is None:
        result = merged
    else:
        result = copy.deepcopy(ft)
        result[ft_key] = merged
    history = result.get("info", "") if isinstance(result, dict) else ""
    record = (f"WiSE-FT merge: beta={beta}; beta_enc_p={beta_enc_p}; beta_emb_pitch={beta_emb_pitch}; "
              f"beta_flow={beta_flow}; beta_dec={beta_dec}; beta_m_source={beta_m_source}; "
              f"beta_emb_g={beta_emb_g}; beta_uv={0.0 if protect_emb_pitch_uv else beta}; "
              f"protected_emb_pitch_uv={bool(protect_emb_pitch_uv)}")
    result["info"] = f"{history}\n{record}".strip()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as output_file:
        torch.save(result, output_file)
    print(record)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orig_path")
    parser.add_argument("ft_path")
    parser.add_argument("out_path")
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--beta-enc-p", type=float)
    parser.add_argument("--beta-emb-pitch", type=float)
    parser.add_argument("--beta-flow", type=float)
    parser.add_argument("--beta-dec", type=float)
    parser.add_argument("--beta-m-source", type=float)
    parser.add_argument("--beta-emb-g", type=float)
    parser.add_argument("--no-protect-emb-pitch-uv", action="store_true")
    parser.add_argument("--no-strict-metadata", action="store_true")
    args = parser.parse_args(argv)
    wise_ft_merge(args.orig_path, args.ft_path, args.out_path, beta=args.beta,
                  beta_enc_p=args.beta_enc_p, beta_emb_pitch=args.beta_emb_pitch,
                  beta_flow=args.beta_flow, beta_dec=args.beta_dec,
                  beta_m_source=args.beta_m_source, beta_emb_g=args.beta_emb_g,
                  protect_emb_pitch_uv=not args.no_protect_emb_pitch_uv,
                  strict_metadata=not args.no_strict_metadata)


if __name__ == "__main__":
    main()
