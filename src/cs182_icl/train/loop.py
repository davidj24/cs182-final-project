"""Training loop: AdamW, linear warmup, cosine over the actual budget, best/last checkpoints."""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import torch

from cs182_icl.model.gpt2 import ModelConfig, PushGPT, count_params
from cs182_icl.model.tokens import encode, standardize_target, y_to_d
from cs182_icl.train.data import RowSampler


def lr_at(step: int, steps: int, warmup: int, lr: float) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, steps - warmup)
    return 0.5 * lr * (1 + math.cos(math.pi * min(1.0, prog)))


def warmup_steps(steps: int) -> int:
    return min(2000, max(1, round(0.05 * steps)))


def git_info(repo: Path) -> dict:
    def run(*a):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()
    return {"sha": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def new_run_dir(root: Path, run_id: str) -> tuple[Path, str]:
    root.mkdir(parents=True, exist_ok=True)
    cand, i = run_id, 0
    while True:
        try:
            (root / cand).mkdir()
            return root / cand, cand
        except FileExistsError:
            i += 1
            cand = f"{run_id}_{i}"


def batch_sq_err(model, norm, sampler_out) -> torch.Tensor:
    """(B, 11) squared errors of standardized d; column j is the prediction made with j context pushes.

    y_output models predict standardized y; their d = F T^2 y is scored on the same scale, so the
    error is ((d_hat - d) / std_d)^2 = (F T^2)^2 (y_hat - y)^2 / std_d^2, exactly the base loss of d."""
    F, T, d_obs, d_clean, *params = sampler_out
    params = tuple(p.float() for p in params) if params else None  # known-parameter control only
    cfg = model.cfg
    tok = encode(norm, F.float(), T.float(), d_obs.float(), params, y_input=cfg.y_input)
    pred = model.push_predictions(tok)
    if cfg.y_output:
        d_hat = y_to_d(norm, pred, F.float(), T.float())
        return ((d_hat - d_clean.float()) / norm["d_obs"]["std"]) ** 2
    y = standardize_target(norm, d_clean).float()
    return (pred - y) ** 2


def batch_loss(model, norm, sampler_out, first_pos: int = 0) -> torch.Tensor:
    """Mean squared error over positions first_pos..10 (0 = all positions, the pilot's loss)."""
    return batch_sq_err(model, norm, sampler_out)[:, first_pos:].mean()


@torch.no_grad()
def eval_val(model, norm, val_sampler: RowSampler, row_cube, row_idx, bs: int = 500,
             per_position: bool = False):
    model.eval()
    tot, n = 0.0, 0
    pos = 0.0
    dev = val_sampler.device
    rc = torch.as_tensor(row_cube, device=dev)
    ri = torch.as_tensor(row_idx, device=dev)
    for s in range(0, len(rc), bs):
        se = batch_sq_err(model, norm, val_sampler.gather(rc[s : s + bs], ri[s : s + bs]))
        tot += se.mean().item() * len(rc[s : s + bs])
        pos = pos + se.double().sum(dim=0)
        n += len(rc[s : s + bs])
    model.train()
    if per_position:
        return tot / n, (pos / n).tolist()
    return tot / n


def train(model, norm, train_s: RowSampler, val_s: RowSampler | None, val_rows, *, steps, lr=1e-4,
          wd=0.01, batch=256, warmup=None, eval_every=250, log_every=50, max_seconds=None,
          run_dir: Path | None = None, config: dict | None = None, seed_torch: int = 0,
          loss_first_pos: int = 0):
    """Returns the list of metric records. Writes metrics.jsonl / best.pt / best_ctx.pt / last.pt if run_dir.

    best.pt is the lowest validation loss over all positions, best_ctx.pt over positions 1..10."""
    dev = train_s.device
    warmup = warmup_steps(steps) if warmup is None else warmup
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    use_cuda = dev.type == "cuda"
    records, best, best_ctx = [], float("inf"), float("inf")
    mf = open(run_dir / "metrics.jsonl", "a") if run_dir else None

    def emit(rec):
        records.append(rec)
        if mf:
            mf.write(json.dumps(rec) + "\n")
            mf.flush()

    def ckpt(name, step):
        if run_dir:
            torch.save({"model": model.state_dict(), "model_cfg": model.cfg.to_dict(), "norm": norm,
                        "step": step, "config": config}, run_dir / name)

    t0 = time.time()
    gpu_s, win_loss, win_n, win_t, win_tok = 0.0, 0.0, 0, time.time(), 0
    ev_s = torch.cuda.Event(enable_timing=True) if use_cuda else None
    ev_e = torch.cuda.Event(enable_timing=True) if use_cuda else None
    last_step = 0
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, warmup, lr)
        if use_cuda and win_n == 0:
            ev_s.record()
        loss = batch_loss(model, norm, train_s.sample(batch), loss_first_pos)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_step = step + 1
        win_loss += loss.detach(); win_n += 1; win_tok += batch * 22
        if last_step % log_every == 0 or last_step == steps:
            if use_cuda:
                ev_e.record()
                torch.cuda.synchronize()
                gpu_s += ev_s.elapsed_time(ev_e) / 1000  # GPU-timeline seconds of training windows
            wl = float(win_loss) / win_n
            if not math.isfinite(wl):
                raise FloatingPointError(f"non-finite train loss at step {last_step}")
            now = time.time()
            emit({"type": "train", "step": last_step, "train_loss": wl, "lr": opt.param_groups[0]["lr"],
                  "grad_norm": float(gn), "tokens_per_s": win_tok / (now - win_t),
                  "wall_s": now - t0, "gpu_s": gpu_s})
            win_loss, win_n, win_t, win_tok = 0.0, 0, now, 0
        stop = max_seconds is not None and time.time() - t0 > max_seconds
        if val_s is not None and (last_step % eval_every == 0 or last_step == steps or stop):
            v, vp = eval_val(model, norm, val_s, *val_rows, per_position=True)
            v_ctx = sum(vp[1:]) / len(vp[1:])
            emit({"type": "val", "step": last_step, "val_loss": v, "val_loss_ctx": v_ctx,
                  "val_loss_per_pos": vp, "wall_s": time.time() - t0})
            if v < best:
                best = v
                ckpt("best.pt", last_step)
            if v_ctx < best_ctx:
                best_ctx = v_ctx
                ckpt("best_ctx.pt", last_step)
        if stop:
            emit({"type": "stopped_early", "step": last_step, "reason": f"max_seconds={max_seconds}",
                  "wall_s": time.time() - t0})
            break
    if use_cuda:
        torch.cuda.synchronize()
    ckpt("last.pt", last_step)
    emit({"type": "final", "step": last_step, "wall_s": time.time() - t0, "gpu_s": gpu_s, "best_val": best,
          "best_val_ctx": best_ctx,
          "params": count_params(model)})
    if mf:
        mf.close()
    return records
