# Probe Budgets for Forward-Only Credit Assignment in Transformers

Code and result files for *Probe Budgets for Forward-Only Credit Assignment in
Transformers: Low-Rank Gradient Structure, Cost, and Depth Limits* (Antonio Jimeno Yepes).
The paper is not in this repository. A reference will be added here once it is on arXiv.

Every number in the paper comes from a result file in `experiments/`. `make audit` recomputes
the headline numbers from those files and prints them. Given the paper's LaTeX source,
`python src/audit.py path/to/main.tex` also checks that the paper states each one. Neither
needs a GPU or a model.

## Layout

    src/            the probe construction, the decoders and one script per experiment
    experiments/    the result files the paper reports (JSON Lines, one row per measurement)
    paper/fig/      the paper's figures, redrawn by `make figures`
    scripts/        downloads of the checkpoint (fetch_assets.py) and the public datasets
                    (fetch_data.py); make_release.sh and release_notes.md publish the checkpoint
    data/prose/     the prose and code text each run read (see "Prose and code text" below)
    data/indices/   row order of the two classification samples used in E34

## Setup

The results were produced on one RTX 3070 Ti Laptop GPU (8 GB) with Python 3.10, CUDA 12.4,
PyTorch 2.6.0 and Transformers 5.15.0.

    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    make audit                      # recompute the headline numbers from experiments/, CPU only

The main model is a 441M-parameter Qwen3-architecture model fine-tuned to convergence on grid
puzzles. The checkpoint and the two grid-task files the experiments read are attached to the
release `assets-v1` of this repository as `assets.tar` (880 MB):

    python scripts/fetch_assets.py               # -> assets/ckpt_B_s0, assets/bundle, sha256 check

Set `PB_CTX_DIR` to keep them elsewhere.

The other models are downloaded from the Hugging Face Hub when first used: `gpt2`,
`EleutherAI/pythia-160m`, `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B` and
`HuggingFaceTB/SmolLM2-1.7B`. E34 and E36 also need three public datasets:

    python scripts/fetch_data.py                 # -> data/sst2.jsonl, data/ag_news.jsonl,
                                                 #    data/sql_create_context_v4.json

## Prose and code text

The prose of the prose experiments is the author's research notes for this project, split into
paragraphs of at least 400 characters, and the code corpus of E20 is the project's own Python
split at function definitions. The notes changed while the experiments ran, so `data/prose/`
holds one snapshot per commit a run used: for each note file, the paragraphs the scripts read,
and for E20 the code blocks. `PB_PROSE` selects the snapshot (default `8cf5ebc`, the last one).
The table below gives the snapshot for each result. For every run, the passages the shipped
scripts read from its snapshot are identical to those the run read, and the pooled row counts
recorded in the result files are recomputed exactly from them.

Some scripts gained a data shuffle by seed after their first runs. `--no-shuffle` restores the
earlier order for those runs (E5's single run, E7, E15 and the first E20 run).

## Running the experiments

Run every command from the repository root. Each experiment script appends to the result file
named below, so move the shipped file aside before re-running if you want to compare. The
scripts' `--help` lists their options, and each result row or `params.json` records the
settings of its run. The scripts are the final versions. Options added after a run keep its
behaviour by default, so a re-run reproduces it up to floating-point differences in the last
digits.

## From the paper to the code

| Paper | Experiment | Command | Result file(s) |
|---|---|---|---|
| Setup and parameter counts, Section `setup` | E0 | `python src/e0_setup.py` | `e0_setup.json` |
| Table `bias` | E1 | `python src/e1_bias.py --out experiments/e1_bias.jsonl` | `e1_bias.jsonl` |
| Table `precision` | E3 | `python src/e3_precision.py` | `e3_precision.jsonl` |
| Table `interior` | E27 | `python src/e27_interior_cycle.py` | `e27_interior_cycle.jsonl`, `e27_interior_fp32.jsonl` |
| Table `probebudget` | E7b | `python src/hadamard_rank_depth.py --out experiments/e7b_budget_depth.jsonl` | `e7b_budget_depth.jsonl` |
| Table `width` | E8 | `PB_PROSE=data/prose/e53a0f7.json python src/e8_width.py` | `e8_width.jsonl` |
| Table `entropy` | E8b | `PB_PROSE=data/prose/e53a0f7.json python src/e8b_entropy.py` | `e8b_entropy.jsonl` |
| Task families, Section `residuals` | E20 | `PB_PROSE=data/prose/3aec85b.json python src/e20_task_family.py --no-shuffle`; then `PB_PROSE=data/prose/dd87102.json` with `--seed {0,1,2}` | `e20_task_family.jsonl` |
| Readout before and after the final normalisation, Section `positions` | E41 | `python src/e41_readout_norm.py` | `e41_readout_norm.jsonl` |
| Residual rank, Section `residuals` | E32 | `python src/e32_residual_rank.py` and `--model Qwen/Qwen3-1.7B` | `e32_residual_rank*.jsonl` |
| Classification, Section `residuals` | E34 | `python src/e34_classification_budget.py` | `e34_classification_budget.jsonl` |
| Table `sql` | E36 | `bash experiments/e36/run.sh` (runs `e36a_sql_finetune.py`, `e36b_sql_budget.py`) | `e36/finetune_eval.json`, `e36/e36b_budget.jsonl` |
| Section `track`, Figure `drift` | E2 | `python src/e2_drift.py` | `e2_drift.jsonl` |
| Free subspace by depth | E11 | `python src/e11_free_subspace.py` | `e11_free_subspace.jsonl` |
| Table `descent` | E4 | `python src/e4b_descent.py` (`--per-record` for E30) | `e4b_seeds.jsonl`, `e4c_gaussian.jsonl`, `e30_perrecord_s*.jsonl` |
| Allocation, Section `allocresult` | E5 | `python src/e5_allocate.py --steps 10` at five seeds (`--seed`); `python src/e5_allocate.py --no-shuffle` for the single 12-step run, which the paper no longer tabulates | `e5_seeds.jsonl`, `e5_allocate.jsonl` |
| Table `tracked` | E25 | `python src/e25_tracked_allocate.py` | `e25_tracked.jsonl` |
| Table `depthdescent` | E13 | `python src/e13_multisite_descent.py`; the block-27 rows are from `--sites 27 --steps 10 --seed {0,1,2}` | `e13_multisite.jsonl` |
| Table `optarch` | E9, E10, E12, E24 | `python src/e9_subspace_adam.py`; `python src/e10_trajectory.py --seed {0,1,2}` with `PB_PROSE=data/prose/b664059.json` (GPT-2), `1462ea4` (`--model Qwen/Qwen3-0.6B --seed 0`) and `dc701b8` (seeds 1 and 2), `cf1c43a` (`--model EleutherAI/pythia-160m`) | `e9_subspace_adam.jsonl`, `e10_seeds.jsonl`, `e10_lr_sweep.jsonl`, `e12_qwen_sweep.jsonl`, `e10_pythia.jsonl` |
| Section `breadth` | E7, E15, E22 | `python src/e7_breadth.py --model gpt2 --fp32 --no-shuffle` with `PB_PROSE=data/prose/c1d39e6.json` (`e53a0f7`, without `--fp32`, for `e7_breadth.jsonl`); E15: `--model EleutherAI/pythia-160m --fp32 --no-shuffle` with `51cc48e`; E22: `--fp32 --seed {0,1,2}` with `574a42b` | `e7_breadth*.jsonl`, `e22_breadth_seeds.jsonl`, `e15_pythia.jsonl` |
| Section `e2e`, first runs | E19 | `python src/e19_budget_train.py` | `e19_budget_train.jsonl`, `e19_budget_params.json` |
| Section `foursites`, Appendix `costmodel` | E21, E23 | `python src/e19_budget_train.py --blocks 4 --r 32 --refresh 24 --seed {0,1,2}`; `python src/e23_costmodel.py` | `e21_top4_train.jsonl`, `e23_top*_train.jsonl` |
| Table `heldout` | E28, E29 | `python src/e19_budget_train.py --heldout assets/bundle/eval_h125.json [--reset] [--gaussian K] [--lr 0]` | `e28_*.jsonl`, `e29_*.jsonl` |
| Table `numerics` | E31 | `python src/e19_budget_train.py --heldout assets/bundle/eval_h125.json --reset [--vscale] [--sigma 0.1]` | `e31_*.jsonl` |
| Pooled refit | E35 gate | `bash experiments/e35/pool_test.sh` | `e35/pool_test_*`, `e35_pool_gate.jsonl` |
| Table `longrun` | E35 | `bash src/e35_longrun.sh` | `e35/{backprop,tracked,gaussian}_s*` |
| Table `sqltrain` | E36c | `python src/e36c_prepare.py`, then `bash experiments/e36/run_c.sh` | `e36/c/*` |
| Table `pareto` | E6, E26 | `python src/e6_pareto.py`; `python src/e26_memory_fair.py` | `e6_pareto.jsonl`, `e26_memory_fair.jsonl` |
| Table `nondiff` | E14, E16, E17, E18 | `python src/e14_nondifferentiable.py`, `e16_sdelta_sweep.py`, `e17_binarise.py`, `e18_levels_sweep.py` | `e14_nondiff.jsonl`, `e16_sdelta.jsonl`, `e17_binarise.jsonl`, `e18_levels.jsonl` |
| Table `metric` | E33 | `bash experiments/e33/run_overnight.sh`; `python src/e33a_metric_headroom.py`; `python src/e33_summary.py` | `e33/*`, `e33_*.jsonl`, `e33a_headroom.jsonl`, `e33b_response.jsonl` |
| Readout timing, Section `why` | E38 | `python src/e38_readout_shortcut.py` | `e38_readout_shortcut.json*` |

Table, figure and section names are the LaTeX labels of the paper's source (`tab:`, `fig:`, `sec:` and `app:`).
`src/make_figures.py` (`make figures`) redraws every figure from the result files.

### The top site

In Transformers 5.15.0 the last entry of `output_hidden_states` is the stream after the final
normalisation, not the output of the last block. The loss-decrease comparisons on the main
model (E4, E5, E13, E25 and the per-record runs of E30) take the top site before the
normalisation, through `grid_format.forward_sites`, so that the site gradient gives the weight
gradient of the top block. Their first runs took it after the normalisation. Those result
files are kept as `experiments/*_postnorm.jsonl`, and `PB_SITE_POSTNORM=1` reproduces them.
E41 measures the difference between the two sites. The training runs and the depth sweep
always perturbed the block output. The readout cycles and the measurements on other models
and data take the top site after the normalisation, as the paper states.

The `hadamard_*.py` modules are the first measurements of the construction:
`hadamard_fwd.py` (forward-only gradient estimation by Hadamard central differences),
`hadamard_site.py` (a full cycle at a mid-network site), `hadamard_spectrum.py` and
`hadamard_subspace.py` (the rank of the site gradient and whether its row space is shared
across records), `hadamard_rank_depth.py` (the budget by site) and `hadamard_train.py`
(forward-only training of the top blocks). The later experiment scripts import from them.

## Run times

A full cycle at every site of the main model takes 20.5 minutes for one 872-token sequence on
the GPU above. The paper gives the wall-clock time of each training comparison next to its
result. The budget measurements take minutes.

## Licence

Code: MIT (see `LICENSE`).
