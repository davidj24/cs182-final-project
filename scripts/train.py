"""Train the pilot transformer on ONE GPU (honours CUDA_VISIBLE_DEVICES).

python scripts/train.py --dataset $CS282A_DATA/datasets/vN --steps N --seed 0 [--max-seconds S]
Writes $CS282A_DATA/runs/<run_id>/ (never overwrites; a new id is used if it exists).
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cs182_icl.model.gpt2 import ModelConfig, PushGPT, count_params  # noqa: E402
from cs182_icl.model.tokens import compute_param_norm, compute_y_norm  # noqa: E402
from cs182_icl.train.data import RowSampler, load_dataset, make_synthetic  # noqa: E402
from cs182_icl.train.loop import git_info, new_run_dir, train, warmup_steps  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--noise", type=float, default=None,
                    help="sigma_d in metres; default and only accepted value: the dataset's noise_sigma_d")
    ap.add_argument("--matmul", choices=("tf32", "float32"), default="tf32",
                    help="CUDA matmul precision: tf32 = pilot setting")
    ap.add_argument("--loss-first-pos", type=int, default=0,
                    help="first position in the training loss: 0 = pilot; 1 = drop the no-context position")
    ap.add_argument("--known-params", action="store_true",
                    help="control run: every push token also carries the cube's true log m and mu (token dim 7)")
    ap.add_argument("--y-input", action="store_true",
                    help="y variant: outcome tokens also carry y = d_obs / (F T^2) (token dim + 1)")
    ap.add_argument("--y-output", action="store_true",
                    help="y variant: the model predicts y; d = F T^2 y outside the net, loss still on d")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--runs-root", default=None)
    args = ap.parse_args()
    ds = load_dataset(args.dataset)
    ds_noise = float(ds["meta"].get("noise_sigma_d", 0.0))
    if args.noise is None:
        args.noise = ds_noise
    if abs(ds_noise - args.noise) > 1e-6:
        sys.exit(f"--noise {args.noise} does not match the dataset's noise_sigma_d {ds_noise}")
    args.noise = ds_noise
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = args.matmul == "tf32"
    if args.known_params:
        ds["norm"] = {**ds["norm"], **compute_param_norm(ds["train"]["m"], ds["train"]["mu"])}
    if args.y_input or args.y_output:
        ds["norm"] = {**ds["norm"], **compute_y_norm(ds["train"]["F"], ds["train"]["k"], ds["train"]["d_obs"])}
    model = PushGPT(ModelConfig(token_dim=(7 if args.known_params else 5) + int(args.y_input),
                                y_input=args.y_input, y_output=args.y_output)).to(dev)
    n_params = count_params(model)
    print(f"parameters: {n_params:,}  device: {dev}  CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")

    git = git_info(REPO)
    wu = warmup_steps(args.steps)
    config = {"dataset": str(Path(args.dataset).resolve()), "dataset_version": Path(args.dataset).name,
              "dataset_files_sha256": ds["files"], "dataset_meta": ds["meta"].get("version"),
              "steps": args.steps, "seed": args.seed, "noise": args.noise, "batch": args.batch,
              "lr": args.lr, "weight_decay": args.wd, "warmup_steps": wu, "schedule": "linear warmup + cosine to 0",
              "matmul": args.matmul,
              "loss_first_pos": args.loss_first_pos, "known_params": args.known_params, "y_input": args.y_input, "y_output": args.y_output, "eval_every": args.eval_every, "max_seconds": args.max_seconds, "model": model.cfg.to_dict(),
              "params": n_params, "source_git": git, "argv": sys.argv,
              "cmd_config_sha256": None}
    config["cmd_config_sha256"] = hashlib.sha256(json.dumps(
        {k: v for k, v in config.items() if k not in ("argv", "cmd_config_sha256")}, sort_keys=True,
        default=str).encode()).hexdigest()
    root = Path(args.runs_root or os.path.join(os.environ["CS282A_DATA"], "runs"))
    rid = args.run_id or f"{Path(args.dataset).name}_n{args.noise:g}_s{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir, rid = new_run_dir(root, rid)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
    (run_dir / "meta.json").write_text(json.dumps({"normalization": ds["norm"], "run_id": rid,
                                                   "normalization_source": "train.npz only"}, indent=2))
    print("run dir:", run_dir)

    train_s = RowSampler(ds["train"], dev, seed=args.seed, noise_sigma=args.noise, with_params=args.known_params)
    val_s = RowSampler(ds["val"], dev, seed=0, with_params=args.known_params)
    recs = train(model, ds["norm"], train_s, val_s, ds["val_rows"], steps=args.steps, lr=args.lr, wd=args.wd,
                 batch=args.batch, warmup=wu, eval_every=args.eval_every, max_seconds=args.max_seconds,
                 run_dir=run_dir, config=config, loss_first_pos=args.loss_first_pos)
    print(json.dumps(recs[-1]))


if __name__ == "__main__":
    main()
