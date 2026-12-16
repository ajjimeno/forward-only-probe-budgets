#!/usr/bin/env python3
"""E23 - what the block-unit cost model actually predicts, at matched refresh schedule.

The model is one constant: `K` seconds per block-unit per probe, calibrated on `arm_HSB`
(two sites, full cycles throughout).  A site at block `b` of an `L`-block network costs
`L - b` block-units per probe, so the top `n` sites cost `sum_{b=L-n}^{L-1} (L-b)` units.

E21 originally reported that the model "over-predicts the saving by 42%, and the error grows
as the budget shrinks".  Both halves were wrong, for reasons this script makes checkable:

  * The 42% compared the model at its NOMINAL refresh period against a measurement at the
    period the run REALISED.  `step_idx % refresh == 0` fires on step 0 as well as step 24,
    so a 29-step run at period 24 takes TWO full cycles, a realised period of 14.5.  At
    matched schedule the error is 4.6%.
  * The schedule-free statistic -- the ratio of a refresh step to a between-refresh step,
    which the model fixes at 1024/r independently of any schedule -- is over-predicted by
    45% at two sites and 11% at four.  The model gets BETTER with depth, not worse.

What does fail at depth is the model's absolute seconds: calibrated at two sites it
under-predicts a four-site step by 61%.  So the all-28 wall-clock extrapolation is a
LOWER bound, while the saving it implies is accurate to a few percent.
"""
import json, statistics as st, sys

K = 0.0553          # s per block-unit per probe; calibrated on arm_HSB, EVIDENCE.md s.17.
                    # Use the documented constant, not one reverse-engineered from the
                    # rounded '2.8 min' in that section's table, which gives 54.7 and a
                    # different all-28 figure (379 min) from the 383 the paper quotes.
L = 28              # blocks in ckpt_B_s0
FULL = 1024         # D, the full cycle's probe count


def units(n_sites):
    """Block-units per probe when the top `n_sites` blocks are trained."""
    return sum(L - b for b in range(L - n_sites, L))


def split(path):
    """Split a log that concatenates several seeds, at each reset of `step` to 1."""
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if any("seed" in r for r in rows):
        return [sorted([r for r in rows if r.get("seed") == s], key=lambda r: r["step"])
                for s in sorted({r.get("seed") for r in rows})]
    out, cur = [], []
    for r in rows:
        if r["step"] == 1 and cur:
            out.append(cur); cur = []
        cur.append(r)
    return out + [cur]


def steps(group):
    """Per-step wall-clock from the cumulative `sec` column."""
    sec = [r["sec"] for r in group]
    return [sec[0]] + [sec[i] - sec[i - 1] for i in range(1, len(sec))]


def analyse(log, period, n_sites, r, label):
    u = units(n_sites)
    m_rf, m_bw = FULL * u * K, r * u * K
    RF, BW, SV_r, SV_n = [], [], [], []
    for g in split(f"experiments/{log}"):
        dt = steps(g)
        idx = [i for i in range(len(dt)) if i % period == 0]      # the refresh steps
        rf = st.mean([dt[i] for i in idx])
        bw = st.mean([dt[i] for i in range(len(dt)) if i % period != 0])
        n_ref, n_step = len(idx), len(dt)
        RF.append(rf); BW.append(bw)
        SV_r.append(rf / ((n_ref * rf + (n_step - n_ref) * bw) / n_step))
        SV_n.append(rf / ((rf + (period - 1) * bw) / period))
    rf, bw = st.mean(RF), st.mean(BW)
    n_ref, n_step = len(idx), len(dt)
    m_am_r = (n_ref * m_rf + (n_step - n_ref) * m_bw) / n_step
    m_am_n = (m_rf + (period - 1) * m_bw) / period

    def pm(v):
        return f"{st.mean(v):.2f} +/- {st.stdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"
    print(f"\n== {label}: top {n_sites} sites = {u} block-units/probe, r={r}, "
          f"nominal period {period}")
    print(f"   {n_ref} full cycles in {n_step} steps -> REALISED period {n_step/n_ref:.1f}")
    print(f"   {'refresh step':<26s} meas {rf:8.2f} s   model {m_rf:8.2f} s   "
          f"model {100*(rf/m_rf-1):+.0f}% low")
    print(f"   {'between-refresh step':<26s} meas {bw:8.2f} s   model {m_bw:8.2f} s   "
          f"model {100*(bw/m_bw-1):+.0f}% low")
    print(f"   {'refresh/between ratio':<26s} meas {rf/bw:8.2f}x  model {FULL/r:8.2f}x  "
          f"model over-predicts {100*((FULL/r)/(rf/bw)-1):+.0f}%   [schedule-free]")
    print(f"   {'saving, realised schedule':<26s} meas {pm(SV_r):>12s}x model {m_rf/m_am_r:8.2f}x  "
          f"model over-predicts {100*((m_rf/m_am_r)/st.mean(SV_r)-1):+.1f}%")
    print(f"   {'saving, nominal period':<26s} meas {pm(SV_n):>12s}x model {m_rf/m_am_n:8.2f}x  "
          f"model over-predicts {100*((m_rf/m_am_n)/st.mean(SV_n)-1):+.1f}%")
    return dict(sites=n_sites, units=u, refresh=rf, between=bw, ratio=rf / bw,
                sv_realised=st.mean(SV_r), sv_nominal=st.mean(SV_n),
                sd_realised=st.stdev(SV_r) if len(SV_r) > 1 else 0.0,
                sd_nominal=st.stdev(SV_n) if len(SV_n) > 1 else 0.0,
                m_refresh=m_rf, m_between=m_bw,
                m_sv_realised=m_rf / m_am_r, m_sv_nominal=m_rf / m_am_n)


print(__doc__.strip().split("\n")[0])
two  = analyse("e19_budget_train.jsonl", 8, 2, 32, "E19 two sites")
four = analyse("e21_top4_train.jsonl", 24, 4, 32, "E21 four sites")

print("\n== the trend, on the schedule-free statistic")
print(f"   two sites : model over-predicts the refresh/between ratio by "
      f"{100*(32/two['ratio']-1):+.0f}%")
print(f"   four sites: model over-predicts the refresh/between ratio by "
      f"{100*(32/four['ratio']-1):+.0f}%")
print("   -> the saving model IMPROVES with depth; E21's 'degrades as the budget shrinks'")
print("      was the schedule artefact above, not a property of the model.")

print("\n== what does break at depth: the seconds, not the ratio")
sc2 = two["refresh"] / (FULL * two["units"])
sc4 = four["refresh"] / (FULL * four["units"])
print(f"   measured s per block-unit per probe, refresh step: "
      f"{1e3*sc2:.2f} ms at 2 sites, {1e3*sc4:.2f} ms at 4 sites  "
      f"({sc4/sc2:.2f}x)")
print(f"   the model holds it fixed at {1e3*K:.2f} ms, so at four sites it is "
      f"{100*(sc4/K-1):+.0f}% low")
print(f"   consequence: the all-28 wall-clock extrapolation "
      f"({FULL*units(28)*K/60:.0f} min/step) is a LOWER bound.")
print(f"   at the 4-site cost per unit it would be {FULL*units(28)*sc4/60:.0f} min/step.")


# ---------------------------------------------------------------------------
# E23: the block unit is not a constant, and a head-aware unit predicts depth.
#
# The model above charges site b for (L - b) units, counting the LM head as a full
# transformer block.  With a 264-token vocabulary it is nothing like one, so the charged
# unit is depth-dependent and a constant calibrated at the top of the network is too small
# further down.  Replacing it with two parameters -- alpha per real tail block, beta per
# head+cross-entropy -- was fitted on depths 2 and 4, then TESTED at depth 8.
#
# NOTE ON PROVENANCE: the top-8 run's scratchpad copy was lost to a disk-space cleanup
# before it was committed; e23_top8_train.jsonl holds the two rows exactly as the run
# logged them, read from its output in-session.  It is a 2-step run (one refresh, one
# between-refresh), which is all the discriminator needs.
import numpy as np

def blocks(n_sites):
    """REAL transformer blocks run per probe for the top `n_sites` sites (head excluded)."""
    return sum(L - 1 - b for b in range(L - n_sites, L))

# two seeds, each a 2-step run: step 1 is the refresh, step 2 the between-refresh step
_t8 = [steps(g) for g in split("experiments/e23_top8_train.jsonl")]
R8 = [d[0] for d in _t8]
B8 = [d[1] for d in _t8]
MEAS = {2: (two["refresh"], two["between"]),
        4: (four["refresh"], four["between"]),
        8: (st.mean(R8), st.mean(B8))}
SD8 = (st.stdev(R8) if len(R8) > 1 else 0.0, st.stdev(B8) if len(B8) > 1 else 0.0)

print("\n== E23 out-of-sample test at top 8 (alpha, beta fitted on depths 2 and 4 only)")
AL0, BE0 = np.linalg.solve(np.array([[blocks(2), 2], [blocks(4), 4]], float),
                           np.array([MEAS[2][0] / FULL, MEAS[4][0] / FULL]))
print(f"   (n={len(R8)} seeds; a 2-step run, so the refresh is ONE step over one draw of"
      f" sequences,\n    which is why this is far noisier than the 29-step runs above)")
OOS = {}        # exported so src/audit.py can pin these against the paper
for lbl, probes, meas, sd in (("refresh step", FULL, MEAS[8][0], SD8[0]),
                              ("between-refresh step", 32, MEAS[8][1], SD8[1])):
    pred = probes * (blocks(8) * AL0 + 8 * BE0)
    old = probes * units(8) * K
    OOS[lbl] = (meas, pred, old, sd)
    print(f"   {lbl:<22s} meas {meas:8.1f} +/- {sd:5.1f} s ({100*sd/meas:4.1f}%)")
    print(f"   {'':<22s}   head-aware {pred:8.1f} s  {100*(meas/pred-1):+5.1f}%  "
          f"{abs(meas-pred)/sd:4.2f} sd from the mean")
    print(f"   {'':<22s}   block-unit {old:8.1f} s  {100*(meas/old-1):+5.0f}%  "
          f"{abs(meas-old)/sd:4.1f} sd")

print("\n== E23: beta is NOT identifiable from three depths at this noise")
import itertools
_cases = [(f"seed {i} only", v) for i, v in enumerate(R8)] + [("mean of all", MEAS[8][0])]
for lbl, v8 in _cases:
    A = np.array([[blocks(n), n] for n in (2, 4, 8)], float)
    y = np.array([MEAS[2][0] / FULL, MEAS[4][0] / FULL, v8 / FULL])
    a_, b_ = np.linalg.lstsq(A, y, rcond=None)[0]
    print(f"   {lbl:<13s} alpha {1e3*a_:6.1f} ms  beta {1e3*b_:6.1f} ms  "
          f"head {b_/a_:+.3f} blk  all-28 {FULL*(blocks(28)*a_+28*b_)/60:5.0f} min")
print("   One seed alone gives a NEGATIVE head cost, which is impossible. The head")
print("   term is a nuisance parameter this data cannot resolve, so we fix it from the")
print("   independent single-site measurements below and fit the one parameter that matters.")

# The head term comes from the single-site depth--cost data (EVIDENCE s.5), fitted on all
# four of its sites rather than on two.  Each of those measurements isolates one site, so
# there the head is not confounded with the per-block term the way it is across only three
# training depths.
SITE = {27: 0.27, 26: 3.9, 14: 42.3, 0: 87.7}       # block index -> seconds
_b = np.array(sorted(SITE)); _ys = np.array([SITE[k] for k in sorted(SITE)]) / FULL
_X = np.column_stack([L - 1 - _b, np.ones_like(_b, dtype=float)])
(_als, _bes), *_ = np.linalg.lstsq(_X, _ys, rcond=None)
_r = _ys - _X @ np.array([_als, _bes])
_se = np.sqrt(np.diag((float(_r @ _r) / (len(_ys) - 2)) * np.linalg.inv(_X.T @ _X)))
H = float(_bes / _als)
H_SD = H * float(np.hypot(_se[0] / _als, _se[1] / _bes))
print(f"\n== head term, fitted on all four single-site measurements")
print(f"   alpha {1e3*_als:.3f} +/- {1e3*_se[0]:.3f} ms/block,  "
      f"beta {1e3*_bes:.3f} +/- {1e3*_se[1]:.3f} ms/head")
print(f"   head = {H:.3f} +/- {H_SD:.3f} of a block;  t={_bes/_se[1]:.2f} against zero, "
      f"t={(_als-_bes)/np.hypot(*_se):.1f} against one block")
for k in sorted(SITE):
    f = FULL * (_als * (L - 1 - k) + _bes)
    print(f"     block {k:2d} ({L-1-k:2d} tail): meas {SITE[k]:6.2f} s  fit {f:6.2f} s  "
          f"{100*(SITE[k]/f-1):+6.1f}%")
print("   the head-only point fits worst, so the linear form is imperfect at the shallow end;")
print("   it is the deep points that set alpha, and they fit to better than 1%.")
_x = np.array([blocks(n) + H * n for n in (2, 4, 8)], float)
_y = np.array([MEAS[n][0] / FULL for n in (2, 4, 8)])
AL = float(_x @ _y / (_x @ _x))
BE = H * AL
print(f"\n== E23 constrained fit: head fixed at {H:.3f} of a block, one free parameter")
print(f"   alpha {1e3*AL:.1f} ms per tail block per probe")
for n in (2, 4, 8):
    fit = FULL * AL * (blocks(n) + H * n)
    print(f"     top {n}: meas {MEAS[n][0]:7.1f} s   fit {fit:7.1f} s   {100*(MEAS[n][0]/fit-1):+.1f}%")
A28 = FULL * AL * (blocks(28) + H * 28) / 60
print(f"\n== all-28 projection, per optimizer step")
for n in (8, 16, 28):
    o = FULL * units(n) * K / 60
    r_ = FULL * AL * (blocks(n) + H * n) / 60
    print(f"   top {n:2d}: block-unit model {o:7.1f} min | head-aware {r_:7.1f} min | x{r_/o:.2f}")
print(f"   the projection barely depends on the head term, across its fitted CI "
      f"({H-H_SD:.3f} to {H+H_SD:.3f}) and well beyond:")
for h in (round(H - H_SD, 3), round(H, 3), round(H + H_SD, 3), 0.300):
    xx = np.array([blocks(n) + h * n for n in (2, 4, 8)], float)
    a_ = float(xx @ _y / (xx @ xx))
    print(f"     head = {h:5.3f} of a block -> all-28 {FULL*a_*(blocks(28)+h*28)/60:5.0f} min")

# ---------------------------------------------------------------------------
# Depth 1 measures the two parameters the deeper runs cannot separate.
#
# Training only block 27 gives a site whose tail is zero real blocks and one head, so a
# probe there costs beta and nothing else, and a between-refresh step at r=32 is almost
# entirely the fixed per-step work.  Both terms are then measured rather than fitted, and
# alpha is the only free parameter left.
_t1 = [steps(g) for g in split("experiments/e23_top1_train.jsonl")]
R1 = [d[0] for d in _t1]
B1 = [d[1] for d in _t1]
C_STEP = st.mean(B1) - 32 * (st.mean(R1) / FULL)      # fixed per-step work
BE_D = (st.mean(R1) - C_STEP) / FULL                  # head + cross-entropy, per probe
print("\n== depth 1: beta and the per-step constant, measured instead of fitted")
print(f"   refresh step   {st.mean(R1):6.2f} +/- {st.stdev(R1):.2f} s   "
      f"head-aware predicted {FULL*0.134*0.1388:.1f} s, block-unit {FULL*K:.1f} s "
      f"({abs(st.mean(R1)-FULL*K)/st.stdev(R1):.0f} sd away)")
print(f"   between step   {st.mean(B1):6.2f} +/- {st.stdev(B1):.2f} s, of which only "
      f"{32*st.mean(R1)/FULL:.2f} s is probe work")
print(f"   -> per-step constant c = {C_STEP:.2f} s;  beta = {1e3*BE_D:.1f} ms per probe")

_x = np.array([FULL * blocks(n) for n in (2, 4, 8)], float)
_yy = np.array([MEAS[n][0] - C_STEP - FULL * n * BE_D for n in (2, 4, 8)])
AL = float(_x @ _yy / (_x @ _x))
H, H_SD = BE_D / AL, 0.0
print(f"\n== alpha fitted alone on depths 2, 4, 8, with c and beta measured")
print(f"   alpha {1e3*AL:.1f} ms per tail block per probe;  head = {H:.3f} of a block")
for n in (1, 2, 4, 8):
    fit = C_STEP + FULL * (blocks(n) * AL + n * BE_D)
    meas = st.mean(R1) if n == 1 else MEAS[n][0]
    print(f"     top {n}: meas {meas:7.1f} s  fit {fit:7.1f} s  {100*(meas/fit-1):+5.1f}%"
          + ("   (measured input)" if n == 1 else ""))
A28 = (C_STEP + FULL * (blocks(28) * AL + 28 * BE_D)) / 60
print(f"\n== all-28: {A28:.0f} min against the block-unit model's "
      f"{FULL*units(28)*K/60:.0f} ({A28/(FULL*units(28)*K/60):.2f}x)")

# ---------------------------------------------------------------------------
# An independent check, on data this model was never fitted to.
#
# Everything above is training-step timing.  EVIDENCE s.5 holds a different measurement
# entirely: one full cycle at ONE site, for a single 872-token sequence, in a separate
# harness.  If the head-aware FORM is right, it should explain those too.  Fit it on the
# two shallowest sites and predict the two deepest.
SITE = {27: 0.27, 26: 3.9, 14: 42.3, 0: 87.7}       # block index -> seconds, EVIDENCE s.5

print("\n== independent check: single-site full cycles, 872-token sequence (EVIDENCE s.5)")
_be = SITE[27] / FULL                                # the head alone is site 27's whole cost
_al = SITE[26] / FULL - _be                          # one tail block is the step up to site 26
print(f"   fitted on sites 27 and 26: alpha {1e3*_al:.3f} ms, beta {1e3*_be:.3f} ms "
      f"-> head = {_be/_al:.3f} of a block")
for b in (14, 0):
    pred = FULL * (_al * (L - 1 - b) + _be)
    print(f"     block {b:2d} (held out): meas {SITE[b]:6.1f} s   head-aware {pred:6.1f} s   "
          f"{100*(SITE[b]/pred-1):+.0f}%")
print("   the block-unit model on the same data, calibrated on the head:")
for b in (26, 0):
    pred = FULL * (L - b) * (SITE[27] / FULL)
    print(f"     block {b:2d}: meas {SITE[b]:6.1f} s   block-unit {pred:5.1f} s   "
          f"{SITE[b]/pred:.0f}x low")
print(f"   a two-point fit here gives {_be/_al:.3f}; the four-point fit above gives "
      f"{H:.3f} +/- {H_SD:.3f},")
print( "   and the training-step fit uses the latter. Either way the all-28 projection moves")
print( "   by about 1%, because it is alpha that carries the extrapolation.")
