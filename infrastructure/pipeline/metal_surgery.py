"""Zero-initialised weight surgery: widen seq_dim without changing day-0 behaviour.

The released checkpoint fixes seq_dim = 147, from
    seq_feat = [ t_emb(64) | extra_feat(80) | entity_type(2) | fixed_mask(1) ]
Three matrices consume it:
    model.feature_embedder.linear_seq_z_i.weight   (128, 147)
    model.feature_embedder.linear_seq_z_j.weight   (128, 147)
    model.feature_embedder.linear_seq_s.weight     (256, 147)

The metal block is appended at the END of seq_feat, which makes this a pure append of zero
columns. That ordering matters: inserting in the middle (say straight after extra_feat)
would shift entity_type and fixed_mask into different columns and silently change every
prediction. The concatenation order in the embedder and the column order here must agree.

With the new columns zero, W_new @ [x ; m] == W @ x mathematically, for any m. The checks
below are split accordingly:

  * STRUCTURAL (exact, and what actually guarantees correctness)
      - the original 147 columns are preserved bitwise,  torch.equal(new[:, :147], old)
      - the appended columns are exactly zero
    If both hold, the extra columns contribute exactly 0.0 to every dot product and the
    model is the released model.

  * NUMERICAL (tolerance, informational)
      A matmul over 165 terms and a matmul over 147 terms are not required to give the
      same float32 bits even when 18 of the terms are exactly zero: cuBLAS/MKL choose
      blocking and summation order from the reduction length, so the rounding sequence
      differs. The residual is reduction-order noise (~1e-6 at these magnitudes), not a
      behaviour change, so parity is judged on `within_tolerance`, not on bitwise equality.
"""
SEQ_MATRICES = [
    "model.feature_embedder.linear_seq_z_i.weight",
    "model.feature_embedder.linear_seq_z_j.weight",
    "model.feature_embedder.linear_seq_s.weight",
]
BASE_SEQ_DIM = 147


def widen(state_dict, extra_dims, matrices=None, base_dim=BASE_SEQ_DIM):
    """Append `extra_dims` zero columns to each seq matrix. Returns (new_sd, report)."""
    import torch
    matrices = matrices or SEQ_MATRICES
    out, report = dict(state_dict), {"widened": [], "extra_dims": extra_dims}
    for key in matrices:
        if key not in out:
            raise KeyError(f"{key} not in checkpoint")
        W = out[key]
        if W.shape[1] == base_dim + extra_dims:
            report["widened"].append({"key": key, "already": True,
                                      "shape": tuple(W.shape)})
            continue
        if W.shape[1] != base_dim:
            raise ValueError(f"{key} input dim {W.shape[1]}, expected {base_dim}")
        pad = torch.zeros(W.shape[0], extra_dims, dtype=W.dtype, device=W.device)
        out[key] = torch.cat([W, pad], dim=1)
        report["widened"].append({"key": key, "from": base_dim,
                                  "to": base_dim + extra_dims,
                                  "new_params": int(W.shape[0] * extra_dims)})
    report["total_new_params"] = sum(w.get("new_params", 0) for w in report["widened"])
    return out, report


def assert_parity(state_dict, new_sd, extra_dims, n_tokens=7, seed=0,
                  matrices=None, base_dim=BASE_SEQ_DIM, tol=1e-5):
    """Check the widened matrices are the originals plus zero columns.

    Returns per-matrix structural flags (exact) and the numerical residual of
    W_new @ [x ; m] vs W @ x (tolerance-judged; see module docstring).
    """
    import torch
    matrices = matrices or SEQ_MATRICES
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n_tokens, base_dim, generator=g, dtype=torch.float32)
    m = torch.randn(n_tokens, extra_dims, generator=g, dtype=torch.float32)
    xm = torch.cat([x, m], dim=1)
    res = {"tolerance": tol}
    for key in matrices:
        old, new = state_dict[key], new_sd[key]
        a = x @ old.float().T
        b = xm @ new.float().T
        d = float((a - b).abs().max())
        res[key] = {
            "original_columns_preserved": bool(torch.equal(new[:, :base_dim], old)),
            "appended_columns_zero": bool(torch.count_nonzero(new[:, base_dim:]) == 0),
            "max_abs_diff": d,
            "within_tolerance": bool(d <= tol),
            "bitwise_identical": bool(torch.equal(a, b)),
        }
    per = [v for v in res.values() if isinstance(v, dict)]
    res["structural_ok"] = all(v["original_columns_preserved"] and
                               v["appended_columns_zero"] for v in per)
    res["within_tolerance"] = all(v["within_tolerance"] for v in per)
    res["max_abs_diff"] = max(v["max_abs_diff"] for v in per)
    res["all_identical"] = all(v["bitwise_identical"] for v in per)
    return res


def widen_checkpoint(in_path, out_path, extra_dims, verify=True, tol=1e-5):
    """Load, widen, verify parity, save. Returns the combined report."""
    import torch, os
    sd = torch.load(in_path, map_location="cpu")
    new_sd, report = widen(sd, extra_dims)
    if verify:
        p = report["parity"] = assert_parity(sd, new_sd, extra_dims, tol=tol)
        if not p["structural_ok"]:
            raise AssertionError(
                "parity failed: widened matrices are not the originals plus zero columns")
        if not p["within_tolerance"]:
            raise AssertionError(
                f"parity failed: residual {p['max_abs_diff']:.3g} exceeds tol {tol:.3g}")
    changed = [k for k in sd if k not in SEQ_MATRICES
               and not torch.equal(sd[k], new_sd[k])]
    if changed:
        raise AssertionError(f"surgery altered unrelated tensors: {changed[:5]}")
    report["unexpected_changes"] = changed
    report["n_tensors"] = len(new_sd)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(new_sd, out_path)
    report["out_path"] = os.path.abspath(out_path)
    return report

