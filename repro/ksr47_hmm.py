#!/usr/bin/env python3
"""KSR-47: stochastic non-stationarity (hidden Markov) + sample efficiency.

The target operator follows a hidden Markov chain: with probability p it follows
the cycle, otherwise it jumps uniformly.  No fixed composition stays optimal.
The chain learns the transition matrix from observed targets and predicts the
most likely next operator.  RESET re-learns from scratch; FIXED never adapts;
ORACLE_HMM knows the true transition matrix (upper bound).

Metrics:
  * regret per block (adaptation speed)
  * trials to first correct operator per block (sample efficiency)
  * prediction accuracy
"""
from __future__ import annotations
import json, math, random, statistics, time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cain.decidability.stats import paired

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "ksr47"
OPS = ("breadth", "depth", "two_stage", "restart", "ensemble", "allocation")
CYCLE = ("restart", "ensemble", "allocation", "two_stage", "breadth", "depth")
PERSIST = 0.85
BLOCKS = 40
B = 10
GOOD, BAD = 0.85, 0.25
NOISE = 0.02


def next_target(cur, r):
    if r.random() < PERSIST:
        return CYCLE[(CYCLE.index(cur) + 1) % len(CYCLE)]
    return r.choice([o for o in OPS if o != cur])


def true_targets(seed):
    r = random.Random(f"{seed}|targets")
    cur = CYCLE[0]
    out = [cur]
    for _ in range(BLOCKS - 1):
        cur = next_target(cur, r)
        out.append(cur)
    return out


def reward(op, target, r):
    return (GOOD if op == target else BAD) + r.gauss(0, NOISE)


def ucb(counts, sums, total, c=0.5):
    untried = [o for o in OPS if counts[o] == 0]
    if untried:
        return untried[0]
    return max(OPS, key=lambda o: (sums[o] / counts[o]
                                   + c * math.sqrt(math.log(total + 1) / counts[o]), o))


def run(kind, seed):
    targets = true_targets(seed)
    r = random.Random(f"{seed}|agent|{kind}")
    trans = {a: {b: 0 for b in OPS} for a in OPS}
    prior_counts = {o: 0 for o in OPS}
    prior_sums = {o: 0.0 for o in OPS}
    prev = None
    regret, trials, pred_ok = [], [], []
    fixed_op = OPS[0]
    for target in targets:
        counts = {o: 0 for o in OPS}; sums = {o: 0.0 for o in OPS}
        block_regret = 0.0
        first_correct = None
        pred = None
        if kind in ("CHAIN", "ORACLE_HMM") and prev is not None:
            if kind == "ORACLE_HMM":
                pred = CYCLE[(CYCLE.index(prev) + 1) % len(CYCLE)]
            else:
                row = trans[prev]
                pred = max(OPS, key=lambda o: (row[o], prior_sums[o] / max(1, prior_counts[o]), o))
        if kind in ("CHAIN", "ORACLE_HMM"):
            pred_ok.append(1 if pred == target else 0)
        exploit = None
        for t in range(B):
            if kind == "FIXED":
                op = fixed_op
            elif kind == "RESET":
                op = ucb(counts, sums, t)
            else:
                if exploit is not None:
                    op = exploit
                elif t == 0 and pred is not None:
                    op = pred
                elif t == 0:
                    op = ucb(prior_counts, prior_sums, sum(prior_counts.values()))
                else:
                    op = ucb(counts, sums, t)
            v = reward(op, target, r)
            counts[op] += 1; sums[op] += v
            prior_counts[op] += 1; prior_sums[op] += v
            block_regret += GOOD - v
            if op == target and first_correct is None:
                first_correct = t
            if kind in ("CHAIN", "ORACLE_HMM") and t == 0 and pred is not None and op == pred and v > 0.5:
                exploit = pred
        if first_correct is None:
            first_correct = B
        trials.append(first_correct)
        regret.append(round(block_regret, 6))
        if kind == "CHAIN":
            # infer the target from the block: the op with the highest mean reward
            best = max(OPS, key=lambda o: (sums[o] / max(1, counts[o]), o))
            if sums[best] > BAD + 0.1:
                if prev is not None:
                    trans[prev][best] += 1
                prev = best
        elif kind == "ORACLE_HMM":
            if first_correct < B:
                prev = target
    return {"regret": regret, "trials": trials, "pred_accuracy": pred_ok if kind in ("CHAIN", "ORACLE_HMM") else None}


def slope(ys):
    n = len(ys); mx = (n - 1) / 2; my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    return sum((x - mx) * (y - my) for x, y in enumerate(ys)) / den if den else 0.0


def main():
    t0 = time.time()
    seeds = [f"ksr47-s{i}" for i in range(10)]
    agents = {}
    raw = {}
    for kind in ("CHAIN", "RESET", "FIXED", "ORACLE_HMM"):
        runs = [run(kind, s) for s in seeds]
        raw[kind] = runs
        curve = [round(statistics.mean(x["regret"][b] for x in runs), 6) for b in range(BLOCKS)]
        trial = [round(statistics.mean(x["trials"][b] for x in runs), 6) for b in range(BLOCKS)]
        agents[kind] = {"regret_by_block": curve,
                        "trials_to_correct_by_block": trial,
                        "regret_slope": round(slope(curve), 6),
                        "first10_regret": round(statistics.mean(curve[:10]), 6),
                        "last10_regret": round(statistics.mean(curve[-10:]), 6),
                        "first10_trials": round(statistics.mean(trial[:10]), 6),
                        "last10_trials": round(statistics.mean(trial[-10:]), 6)}
        if kind in ("CHAIN", "ORACLE_HMM"):
            acc = [statistics.mean(x["pred_accuracy"][b] for x in runs) for b in range(BLOCKS)]
            agents[kind]["prediction_accuracy_by_block"] = [round(a, 4) for a in acc]
    contrasts = {}
    for ctrl in ("RESET", "FIXED"):
        a = [x for run_ in raw["CHAIN"] for x in run_["regret"][-10:]]
        c = [x for run_ in raw[ctrl] for x in run_["regret"][-10:]]
        st = paired(a, c); st.update({"control": ctrl, "n": len(a), "sesoi": 0.05})
        st["status"] = ("CONFIRMED" if st["mean_diff"] <= -0.05 and st["p"] < 0.05
                        and st["mde80"] <= 0.05 else "INCONCLUSIVE")
        contrasts[f"regret_{ctrl}"] = st
    for ctrl in ("RESET",):
        a = [x for run_ in raw["CHAIN"] for x in run_["trials"][-10:]]
        c = [x for run_ in raw[ctrl] for x in run_["trials"][-10:]]
        st = paired(a, c); st.update({"control": ctrl, "n": len(a), "sesoi": 0.05})
        st["status"] = ("CONFIRMED" if st["mean_diff"] <= -0.05 and st["p"] < 0.05
                        and st["mde80"] <= 0.05 else "INCONCLUSIVE")
        contrasts[f"trials_{ctrl}"] = st
    doc = {"schema": "cain42.ksr47.hmm_chain.v1",
           "status_line": "AGI: NOT ESTABLISHED · RSI: EXPERIMENTAL · LEVEL E: NOT ESTABLISHED",
           "seeds": seeds, "blocks": BLOCKS, "block_size": B, "persist": PERSIST,
           "agents": agents, "contrasts": contrasts,
           "wall_clock_s": round(time.time() - t0, 2), "model_calls": 0,
           "reading": ("The chain learns HMM transition probabilities; regret and trials-to-correct "
                       "should fall toward the oracle while RESET/FIXED stay flat.")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "KSR47_HMM_CHAIN.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({"agents": agents, "contrasts": {k: {kk: v[kk] for kk in
                                                        ("n", "mean_diff", "ci95", "mde80", "status")}
                                                    for k, v in contrasts.items()}}, indent=1))


if __name__ == "__main__":
    main()
