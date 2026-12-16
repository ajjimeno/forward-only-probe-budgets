#!/usr/bin/env python3
"""Tabulate the E33 arms: experiments/e33/<arm>_s<seed>/heldout.json -> one row per arm."""
import glob, json, os, sys
from collections import defaultdict
root = sys.argv[1] if len(sys.argv) > 1 else "experiments/e33"
rows = defaultdict(list)
for f in sorted(glob.glob(root + "/*/heldout.json")):
    r = json.load(open(f)); arm = os.path.basename(os.path.dirname(f)).rsplit("_s", 1)[0]
    log = [json.loads(l) for l in open(os.path.dirname(f) + "/train_log.jsonl")]
    rows[arm].append((r["seed"], r["before"], r["after"], log[-1]["sec"] / 60 if log else None, r["probes_total"]))
print(f"{'arm':34s} {'seeds':>5s} {'min':>6s} {'CE after':>22s} {'acc after %':>22s} {'wrong tok':>16s} {'grids ok':>12s}")
for arm, lst in rows.items():
    lst.sort()
    b = lst[0][1]
    ce = ", ".join(f"{x[2]['loss']:.4f}" for x in lst)
    acc = ", ".join(f"{100*x[2]['acc']:.2f}" for x in lst)
    wt = ", ".join(str(x[2]['wrong_tokens']) for x in lst)
    gk = ", ".join(str(x[2]['grids_tf_ok']) for x in lst)
    mins = sum(x[3] for x in lst if x[3]) / len(lst)
    print(f"{arm:34s} {len(lst):5d} {mins:6.1f} {ce:>22s} {acc:>22s} {wt:>16s} {gk:>12s}")
print(f"\nbefore (reset checkpoint): CE {b['loss']:.4f}  acc {100*b['acc']:.2f}%  wrong {b['wrong_tokens']}  grids ok {b['grids_tf_ok']} of {b['tasks']}")
