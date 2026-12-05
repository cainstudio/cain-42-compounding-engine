#!/usr/bin/env python3
"""KSR-52: corpus-trained synthesis library transferred to new targets.

A shared motif vocabulary is used to generate a corpus of solved boolean targets.
The chain extracts frequent sub-programs (macros) from the corpus and composes
them when synthesizing NEW held-out targets.  The fixed control searches the base
DSL at the same depth and the same per-target evaluation budget, with no library.
"""
from __future__ import annotations
import json, random, statistics, time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cain.decidability.stats import paired

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "ksr52"
BIN = ("and", "or", "xor", "nand")
ROWS = [tuple((i >> b) & 1 for b in range(4)) for i in range(16)]
TRAIN, HELD = ROWS[:8], ROWS[8:]
MAX_DEPTH = 4
CAND = 400
CORPUS = 30


def ev(t, row):
    if t[0] == "var":
        return row[t[1]]
    if t[0] == "macro":
        return ev(t[1], row)
    op, a, b = t[1], ev(t[2], row), ev(t[3], row)
    return (a & b) if op == "and" else (a | b) if op == "or" else (a ^ b) if op == "xor" else 1 - (a & b)


def sat(t):
    return tuple(ev(t, r) for r in ROWS)


def motifs():
    return [
        ("bin", "and", ("var", 0), ("var", 1)),
        ("bin", "xor", ("var", 2), ("var", 3)),
        ("bin", "or", ("var", 0), ("var", 2)),
        ("bin", "nand", ("var", 1), ("var", 3)),
    ]


MOTIFS = motifs()


def target(rng):
    s = rng.choice(MOTIFS)
    a = ("bin", "and", s, ("var", 0))
    b = ("bin", "or", s, ("var", 1))
    return ("bin", "xor", a, b)


def rand_tree(depth, rng, macros=()):
    if depth <= 0 or rng.random() < 0.3:
        if macros and rng.random() < 0.45:
            return ("macro", rng.choice(macros))
        return ("var", rng.randrange(4))
    return ("bin", rng.choice(BIN), rand_tree(depth - 1, rng, macros), rand_tree(depth - 1, rng, macros))


def score(t, tgt, rows):
    s = sat(t); ts = sat(tgt)
    idx = [ROWS.index(r) for r in rows]
    return sum(s[i] == ts[i] for i in idx) / len(idx)


def collect(t, out):
    if t[0] == "bin":
        if all(x[0] != "macro" for x in (t[2], t[3])):
            out[repr(t)] = out.get(repr(t), 0) + 1
        collect(t[2], out); collect(t[3], out)


def depth_of(t):
    if t[0] in ("var", "macro"):
        return 0
    return 1 + max(depth_of(t[2]), depth_of(t[3]))


def run_seed(seed):
    rng = random.Random(seed)
    corpus_targets = [target(rng) for _ in range(CORPUS)]
    cnt = {}
    for t in corpus_targets:
        collect(t, cnt)
    macros = [eval(k) for k in sorted(cnt, key=lambda k: -cnt[k])[:8]]
    held_targets = [target(rng) for _ in range(12)]
    def best_for(tgt, use_macros):
        best, bv = None, -1
        for _ in range(CAND):
            p = rand_tree(MAX_DEPTH, rng, macros if use_macros else ())
            v = score(p, tgt, TRAIN)
            if v > bv:
                bv, best = v, p
        return score(best, tgt, HELD)
    chain = [best_for(t, True) for t in held_targets]
    fixed = [best_for(t, False) for t in held_targets]
    return {"seed": seed, "chain": round(statistics.mean(chain), 6),
            "fixed": round(statistics.mean(fixed), 6), "macros": len(macros)}


def main():
    t0 = time.time()
    seeds = [f"ksr52-s{i}" for i in range(20)]
    runs = [run_seed(s) for s in seeds]
    a = [r["chain"] for r in runs]; b = [r["fixed"] for r in runs]
    st = paired(a, b); st.update({"n": len(a), "sesoi": 0.05})
    if st.get("mde80", 1e9) > 0.05: st["status"] = "UNDERPOWERED"
    elif st["mean_diff"] >= 0.05 and st["p"] < 0.05: st["status"] = "CONFIRMED"
    elif st["mean_diff"] <= -0.05 and st["p"] < 0.05: st["status"] = "NEGATIVE"
    else: st["status"] = "INCONCLUSIVE"
    doc = {"schema": "cain42.ksr52.corpus_synthesis.v1",
           "status_line": "AGI: NOT ESTABLISHED · RSI: EXPERIMENTAL · LEVEL E: NOT ESTABLISHED",
           "seeds": seeds, "runs": runs,
           "means": {"chain": round(statistics.mean(a), 6), "fixed": round(statistics.mean(b), 6)},
           "contrast": st, "wall_clock_s": round(time.time() - t0, 2), "model_calls": 0}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "KSR52_CORPUS_SYNTHESIS.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({"means": doc["means"],
                      "contrast": {k: st[k] for k in ("n", "mean_diff", "ci95", "mde80", "status")},
                      "runs": runs}, indent=1))


if __name__ == "__main__":
    main()
