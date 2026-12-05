#!/usr/bin/env python3
"""KSR-46: non-stationary compounding — does adaptation speed improve across shifts?

The target operator changes every block.  No single composition stays optimal.
The chain inherits a transition model over observed targets and a prior over
operators.  RESET re-learns from scratch every block.  FIXED never adapts.
The compounding metric is REGRET PER BLOCK (lower is better) across successive
shifts.  A declining chain regret with flat RESET/FIXED regret is adaptation
compounding; a flat chain regret reproduces the ladder result.
"""
from __future__ import annotations
import json, math, random, statistics, time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cain.decidability.stats import paired

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "ksr46"
OPS = ("breadth", "depth", "two_stage", "restart", "ensemble", "allocation")
CYCLE = ("restart", "ensemble", "allocation", "two_stage", "breadth", "depth")
TARGETS = [CYCLE[i % len(CYCLE)] for i in range(24)]
B = 12
GOOD, BAD = 0.85, 0.25
NOISE = 0.02


def reward(op, target, r):
    return (GOOD if op == target else BAD) + r.gauss(0, NOISE)


def ucb(counts, sums, total, c=0.5):
    untried = [o for o in OPS if counts[o] == 0]
    if untried:
        return untried[0]
    return max(OPS, key=lambda o: (sums[o] / counts[o]
                                   + c * math.sqrt(math.log(total + 1) / counts[o]), o))


def run_agent(kind, seed):
    """Return per-block regret and (for CHAIN) prediction accuracy."""
    r = random.Random(seed)
    regret = []
    fixed_op = OPS[0]
    trans = {a: {b: 0 for b in OPS} for a in OPS}
    prev_target = None
    global_counts = {o: 0 for o in OPS}
    global_sums = {o: 0.0 for o in OPS}
    pred_ok = []
    for target in TARGETS:
        counts = {o: 0 for o in OPS}
        sums = {o: 0.0 for o in OPS}
        block_regret = 0.0
        pred = None
        if kind == "CHAIN" and prev_target is not None:
            row = trans[prev_target]
            pred = max(OPS, key=lambda o: (row[o],
                                           global_sums[o] / max(1, global_counts[o]), o))
        if kind == "CHAIN":
            pred_ok.append(1 if pred == target else 0)
        exploit_op = None
        identified = None
        for t in range(B):
            if kind == "FIXED":
                op = fixed_op
            elif kind == "RESET":
                op = ucb(counts, sums, t)
            else:  # CHAIN
                if exploit_op is not None:
                    op = exploit_op
                elif t == 0 and pred is not None:
                    op = pred
                elif t == 0:
                    op = ucb(global_counts, global_sums, sum(global_counts.values()))
                else:
                    op = ucb(counts, sums, t)
            v = reward(op, target, r)
            counts[op] += 1; sums[op] += v
            global_counts[op] += 1; global_sums[op] += v
            block_regret += GOOD - v
            if op == target and identified is None:
                identified = op
            if kind == "CHAIN" and t == 0 and pred is not None and op == pred and v > 0.5:
                exploit_op = pred
        if kind == "CHAIN" and identified is not None:
            if prev_target is not None:
                trans[prev_target][identified] += 1
            prev_target = identified
        regret.append(round(block_regret, 6))
    return {"regret": regret, "pred_accuracy": pred_ok if kind == "CHAIN" else None}

def slope(ys):
    n = len(ys); mx = (n - 1) / 2; my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    return sum((x - mx) * (y - my) for x, y in enumerate(ys)) / den if den else 0.0


def main():
    t0 = time.time()
    seeds = [f"ksr46-s{i}" for i in range(6)]
    out = {}
    for kind in ("CHAIN", "RESET", "FIXED"):
        per_seed = [run_agent(kind, s) for s in seeds]
        curves = [round(statistics.mean(p["regret"][b] for p in per_seed), 6)
                  for b in range(len(TARGETS))]
        out[kind] = {"regret_by_block": curves,
                     "mean_regret": round(statistics.mean(curves), 6),
                     "regret_slope": round(slope(curves), 6),
                     "first_cycle_mean": round(statistics.mean(curves[:6]), 6),
                     "last_cycle_mean": round(statistics.mean(curves[-6:]), 6)}
        if kind == "CHAIN":
            acc = [statistics.mean(p["pred_accuracy"][b] for p in per_seed) for b in range(len(TARGETS))]
            out[kind]["prediction_accuracy_by_block"] = [round(a, 4) for a in acc]
    # paired per-shift: CHAIN vs RESET and CHAIN vs FIXED over the last cycle
    chain = [run_agent("CHAIN", s)["regret"] for s in seeds]
    reset = [run_agent("RESET", s)["regret"] for s in seeds]
    fixed = [run_agent("FIXED", s)["regret"] for s in seeds]
    contrasts = {}
    for name, ctrl in (("RESET", reset), ("FIXED", fixed)):
        a = [x for row in chain for x in row[-6:]]
        c = [x for row in ctrl for x in row[-6:]]
        st = paired(a, c); st.update({"control": name, "n": len(a), "sesoi": 0.05})
        st["status"] = ("CONFIRMED" if st["mean_diff"] <= -0.05 and st["p"] < 0.05
                        and st["mde80"] <= 0.05 else "INCONCLUSIVE")
        contrasts[name] = st
    doc = {"schema": "cain42.ksr46.nonstationary.v1",
           "status_line": "AGI: NOT ESTABLISHED · RSI: EXPERIMENTAL · LEVEL E: NOT ESTABLISHED",
           "targets": TARGETS, "block_size": B, "seeds": seeds,
           "agents": out, "last_cycle_contrasts": contrasts,
           "wall_clock_s": round(time.time() - t0, 2), "model_calls": 0,
           "reading": ("CHAIN regret should fall across shifts as the transition model learns the "
                       "cycle; RESET and FIXED should stay flat. A flat CHAIN curve is a ladder result.")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "KSR46_NONSTATIONARY.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({"agents": out, "contrasts": {k: {kk: v[kk] for kk in
                                                     ("n", "mean_diff", "ci95", "mde80", "status")}
                                                 for k, v in contrasts.items()}}, indent=1))


if __name__ == "__main__":
    main()
