# Checkpoint and grid-task files

The main model of *Probe Budgets for Forward-Only Credit Assignment in Transformers: Low-Rank
Gradient Structure, Cost, and Depth Limits* (Antonio Jimeno Yepes), with the two task files its
experiments read, packed in `assets.tar`.

- `ckpt_B_s0/`: a 441M-parameter model started from Qwen3-0.6B with the vocabulary replaced by
  264 tokens (eight special tokens and the 256 bytes), so it shares the width (1024) and depth
  (28 blocks) of Qwen3-0.6B but is a different model. It was fully fine-tuned on synthetic
  grid tasks in the style of the Abstraction and Reasoning Corpus, generated from a
  domain-specific language, and then given one more supervised stage to convergence.
  `fam398_sft.json` records that stage (41,535 records, 649 steps, 51.3M tokens). Each grid is
  one digit per cell with newline row separators; the prompt format is in
  `src/grid_format.py`.
- `bundle/train_S.jsonl.gz`: the training records the experiments draw from.
- `bundle/eval_h125.json`: the held-out records of the training comparisons.

`scripts/fetch_assets.py` downloads and unpacks `assets.tar` into `assets/` and checks every
file against `assets.sha256`. Qwen3-0.6B, the starting point of the checkpoint, is released
under the Apache License 2.0.
