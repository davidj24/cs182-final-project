# Report V2: reproducing every result

Three levels, from cheapest to most expensive. Each starts from a clean clone:

```bash
git clone -b v2-prep https://github.com/davidj24/cs182-final-project.git cs182
cd cs182
uv sync                                  # Python 3.12, PyTorch 2.14 (CUDA 13.0 wheels on Linux/Windows)
```

## 1. Figures and tables from the committed CSVs (CPU, under a minute)

```bash
uv run python scripts/make_v2_report.py
```

Reads `results/v2/agg/`, `results/v2/paired/` and `results/v2/curves.csv`; writes `report/v2/figures/` and
`report/v2/tables/`, and prints every number quoted in the text.

| In the report | Source |
|---|---|
| Training and validation curves | `results/v2/curves.csv` |
| E1 figure and table, seed means and SE | `results/v2/agg/seed_metrics.csv` |
| Configuration comparisons (ctx, cubes10, fp32, noise against base) | `results/v2/paired/config_vs_config.csv` |
| E2 same- vs distinct-force, E3/E3N copies vs new measurements | `results/v2/paired/within_config.csv` |
| Transformer minus Bayes / physics fit | `results/v2/paired/model_vs_reference.csv` |
| Ratio configuration rows and numbers | `results/v2/ytarget/agg.csv`, `paired.csv` |
| Probe numbers | `results/v2/probe/summary.csv` |
| Error by displacement, seed correlation, clipping counts | `results/v2/diagnostics/` |
| Reference estimators alone on the noisy sets | `results/v2/refs_noise_v1/`, `results/v2/refs_noise_e2big_v1/` |
| V1 pilot and ablation numbers | `results/pilot_v1/`, `results/ablation/` (see `report/v1/README.md`) |

## 2. Evaluation from the released checkpoints (CPU is enough; about 30 minutes)

Download the checkpoint archive from the release [`v2-artifacts`](https://github.com/davidj24/cs182-final-project/releases/tag/v2-artifacts) and check it. The SHA-256 of the archive is in `results/v2/archives_sha256.txt`
and that of each file inside it in `results/v2/checkpoints_sha256.txt`:

```bash
# from the repo root, with the archive downloaded into it
curl -LO https://github.com/davidj24/cs182-final-project/releases/download/v2-artifacts/cs182_v2_checkpoints.tar.gz
sha256sum -c --ignore-missing results/v2/archives_sha256.txt
export CS282A_DATA=$HOME/cs182-data
mkdir -p $CS282A_DATA
tar -xzf cs182_v2_checkpoints.tar.gz -C $CS282A_DATA          # creates runs/v2_150000/<config>_s<seed>/
(cd $CS282A_DATA && sha256sum -c $OLDPWD/results/v2/checkpoints_sha256.txt)
```

Rebuild the test data (CPU, a few minutes; every dataset is checked against its recorded hash):

```bash
uv run python scripts/make_v2_datasets.py --data $CS282A_DATA
uv run python scripts/make_e2_large.py --source $CS282A_DATA/datasets/noise_v1 --version noise_e2big_v1 \
    --exclude $CS282A_DATA/datasets/pilot_v1 $CS282A_DATA/datasets/cubes10_v1
```

The last command must print `dataset_hash = cac82353139c06b304ed6659799877b74d72fdc23c23a48dabed67cdf90276e7`.

Evaluate every checkpoint and rebuild the CSVs (`run_v2.py` skips training when a finished run is present):

```bash
uv run python scripts/run_v2.py --data $CS282A_DATA --priority 3
uv run python scripts/eval_e2big_v2.py --data $CS282A_DATA
uv run python scripts/aggregate_seeds.py --results $CS282A_DATA/results/v2_150000 \
    --runs $CS282A_DATA/runs/v2_150000 --out results/v2/agg
PYTHONPATH=src:scripts uv run python scripts/paired_v2.py --data $CS282A_DATA --out results/v2/paired
uv run python scripts/make_v2_report.py --export-curves --runs $CS282A_DATA/runs/v2_150000
```

`git diff results/v2` should then show no numeric change beyond floating-point noise in the transformer columns
(GPU and CPU arithmetic differ slightly; `scripts/compare_results.py` reports relative differences).

### Floor checks (final report)

The known-parameter control is a separate release asset. Extract it next to the other runs, then run the floor checks (CPU, a few minutes):

```bash
curl -LO https://github.com/davidj24/cs182-final-project/releases/download/v2-artifacts/cs182_final_known_params_checkpoints.tar.gz
sha256sum -c --ignore-missing results/v2/archives_sha256.txt
mkdir -p $CS282A_DATA/runs
tar -xzf cs182_final_known_params_checkpoints.tar.gz -C $CS282A_DATA/runs   # creates runs/final_known/known_s<seed>/
(cd $CS282A_DATA/runs && sha256sum -c $OLDPWD/results/v2/known_params_checkpoints_sha256.txt)
PYTHONPATH=src uv run python scripts/floor_checks.py --data $CS282A_DATA --out results/v2/floor
```

To retrain them (GPU, about 80 minutes each on one RTX 5090), for seed in 0, 1, 2:

```bash
uv run python scripts/train.py --dataset $CS282A_DATA/datasets/pilot_v1 --steps 150000 --seed 0 \
    --eval-every 1000 --known-params --runs-root $CS282A_DATA/runs/final_known --run-id known_s0
```

### Plateau follow-ups (final report): probe, ratio configuration, diagnostics

The probe needs the checkpoints above (both archives). It writes its tables to `results/v2/probe/` and the
per-case predictions, which the diagnostics read, under `$CS282A_DATA`:

```bash
PYTHONPATH=src uv run python scripts/probe_cube.py --data $CS282A_DATA --out results/v2/probe \
    --cases-out $CS282A_DATA/results/probe_v1                      # about 17 min on one RTX 4090
PYTHONPATH=src uv run python scripts/stall_diagnostics.py --data $CS282A_DATA --out results/v2/diagnostics
```

`stall_diagnostics.py` gives the error by displacement quartile, the correlation of errors between seeds
(`error_anatomy.csv`) and how often gradient clipping was active in the base runs (`grad_clip.csv`).

The ratio configuration (`y = d / (F T^2)` as an outcome feature and as the network's output; called `y` in
the CSVs and "ratio" in the report) is three runs of about 34 minutes each on one RTX 4090. Its checkpoints
are not in the release archives yet, so this step needs the training:

```bash
for s in 0 1 2; do
  PYTHONPATH=src uv run python scripts/train.py --dataset $CS282A_DATA/datasets/pilot_v1 --steps 150000 --seed $s \
      --eval-every 1000 --y-input --y-output --runs-root $CS282A_DATA/runs/ytarget_150000 --run-id y_s$s
done
PYTHONPATH=src uv run python scripts/eval_y_run.py --data $CS282A_DATA --out results/v2/ytarget
```

The hyperparameter sensitivity check (Appendix A) is five 50,000-step runs of 10 to 11 minutes each:

```bash
for spec in "ref_s0" "lr3e-5_s0 --lr 3e-5" "lr3e-4_s0 --lr 3e-4" "b64_s0 --batch 64" "wd0_s0 --wd 0"; do
  set -- $spec; id=$1; shift
  PYTHONPATH=src uv run python scripts/train.py --dataset $CS282A_DATA/datasets/pilot_v1 --steps 50000 --seed 0 \
      --eval-every 1000 --runs-root $CS282A_DATA/runs/hsens_50000 --run-id $id "$@"
done
PYTHONPATH=src uv run python scripts/eval_hsens.py --data $CS282A_DATA --out results/v2/hsens
```

`make_v2_report.py` reads `results/v2/ytarget/`, `results/v2/probe/summary.csv`, `results/v2/diagnostics/` and
`results/v2/hsens/` when they are present and writes the ratio rows of the two E1 tables and the number keys the text quotes.

## 3. Full retraining (GPU; about 7 to 9 hours on one RTX 5090)

Same commands as section 2 without the checkpoint archive; `report/v2/RUN_5090.md` has the step-by-step
version with checks. Retrained models are not expected to match the released checkpoints bit for bit.

| Configuration | Training data | Change against base | Seeds |
|---|---|---|---|
| base | `pilot_v1` (1,000 cubes) | none: loss on positions 0-10, TF32 matmul, no noise | 0, 1, 2 |
| ctx | `pilot_v1` | loss on positions 1-10 (`--loss-first-pos 1`) | 0, 1, 2 |
| noise | `noise_v1` | observation noise sigma_d = 0.0478 m | 0, 1, 2 |
| cubes10 | `cubes10_v1` (10,000 cubes) | 10x training cubes | 0, 1, 2 |
| fp32 | `pilot_v1` | float32 matmul (`--matmul float32`) | 0 |

Every run: 150,000 steps, batch 256, AdamW lr 1e-4, weight decay 0.01, 2,000 warm-up steps, cosine decay,
validation every 1,000 steps. Headline checkpoint: `best_ctx.pt`, the lowest validation loss over positions 1-10
(fixed before the runs). `last.pt` and `best.pt` (all positions) are sensitivity rows.

## Test sets

| Dataset | Contents | Hash (first 16) |
|---|---|---|
| `pilot_v1` | V1 data: E1 100 cubes, E2 50, E3 50, E4 heavy 50 | `f722c512bae19c38` |
| `noise_v1` | same cubes and actions, fixed observation noise; adds E3N | `f2183d8e42e91eb9` |
| `cubes10_v1` | 10,000 training cubes; test cases equal to `pilot_v1` apart from ID numbers | `caeef8fc2d923b44` |
| `noise_e2big_v1` | 500 new noisy E2 cubes, evaluation only (added after the 50-cube set showed little power) | `cac82353139c06b3` |

Standardized MSE in the V2 tables divides every configuration's MSE by the `pilot_v1` training variance of d
(2.3334 m^2). The per-run CSVs divide by their own dataset's training variance, which differs for `cubes10_v1`
(2.2526 m^2).

## Compiling

```bash
cd report/v2 && latexmk -pdf main.tex
```

`main.tex` uses `nips15submit_e.sty` (in this folder) and the V1 figures under `report/v1/figures/`.
