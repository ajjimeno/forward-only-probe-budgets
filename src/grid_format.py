"""Prompt format of the grid-task checkpoint, and three loading and forward-pass helpers.

The checkpoint was fine-tuned on prompts in exactly this format, so the experiments that
evaluate it must build the same strings.
"""
import gzip
import json
import os

EOS_TXT = "<|endoftext|>"


def grid_to_str(grid):
    return "\n".join("".join(str(c) for c in row) for row in grid)


def make_prompt(context_pairs, query_input):
    parts = [f"instance\ninput\n{grid_to_str(p['input'])}\noutput\n{grid_to_str(p['output'])}"
             for p in context_pairs]
    parts.append(f"instance\ninput\n{grid_to_str(query_input)}")
    return "<|im_start|>user\n" + "\n".join(parts) + "\n<|im_end|><|im_start|>assistant"


def attn_impl(dev):
    if dev == "cuda":
        try:
            import flash_attn  # noqa: F401
            return "flash_attention_2"
        except Exception:
            pass
    return "sdpa"


def patch_gqa():
    """transformers passes enable_gqa=True to SDPA when there is no mask; torch 2.6 has no CPU
    flash kernel for that, so it falls back to the math kernel and materialises the full score
    matrix. Forcing repeat_kv keeps the flash path. Versions without `use_gqa_in_sdpa` never take
    that path, so there the patch is a no-op. Returns whether the patch was applied."""
    import transformers.integrations.sdpa_attention as sa
    if not hasattr(sa, "use_gqa_in_sdpa"):
        return False
    sa.use_gqa_in_sdpa = lambda *a, **k: False
    return True


def build_records(tok, path, max_length, drop_demos):
    """Tokenised (prompt, answer) pairs of a task file, dropping demonstrations until a record
    fits in max_length when drop_demos is set."""
    recs, skipped, dropped = [], 0, 0
    for line in gzip.open(path, "rt"):
        r = json.loads(line)
        out = tok.encode(grid_to_str(r["test"]["output"]) + EOS_TXT, add_special_tokens=False)
        demos = list(r["train"])
        ok = None
        while len(demos) >= 2:
            inp = tok.encode(make_prompt(demos, r["test"]["input"]), add_special_tokens=False)
            if len(inp) + len(out) <= max_length:
                ok = inp
                break
            if not drop_demos:
                break
            demos.pop()
            dropped += 1
        if ok is None:
            skipped += 1
            continue
        recs.append((ok, out))
    return recs, skipped, dropped


def forward_sites(model, ids):
    """Forward pass that returns (output, sites), where sites[b + 1] is the output of block b.

    `output_hidden_states` returns the last entry AFTER the final normalisation (Transformers
    5.15), so a top-site gradient taken from it omits the Jacobian of the normalisation and
    G^T X is not the weight gradient of the top block (E41: cosine 0.946 to 0.995). The last
    entry is replaced here by the output of the last block, which is the tensor the
    normalisation reads, so its gradient is the one the trained matrix sees.
    Set PB_SITE_POSTNORM=1 to take the top site after the normalisation, as the runs kept in
    experiments/*_postnorm.jsonl did."""
    if not hasattr(model, "_pb_top"):
        model._pb_top = {}
        model.model.layers[-1].register_forward_hook(
            lambda m, i, out: model._pb_top.__setitem__(0, out[0] if isinstance(out, tuple) else out))
    o = model(input_ids=ids, output_hidden_states=True)
    sites = list(o.hidden_states)
    if not os.environ.get("PB_SITE_POSTNORM"):
        sites[-1] = model._pb_top[0]
    return o, sites
