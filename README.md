# CAIN-42 compounding engine — reproduction kit

**Status:** AGI: NOT ESTABLISHED · RSI: EXPERIMENTAL · LEVEL E: NOT ESTABLISHED

Self-contained reproductions of the three decisive experiments:

| Script | Study | Result |
|---|---|---|
| `repro/ksr46_nonstationary.py` | KSR-46 deterministic non-stationary | regret 3.011 -> 0.007; controls flat |
| `repro/ksr47_hmm.py` | KSR-47 stochastic HMM + sample efficiency | regret 2.279 -> 0.353; trials 2.30 -> 0.23 |
| `repro/ksr52_corpus_synthesis.py` | KSR-52 corpus-trained synthesis | +0.1375; 20/20 seeds; confirmed |

## Run
```bash
python3 repro/ksr46_nonstationary.py
python3 repro/ksr47_hmm.py
python3 repro/ksr52_corpus_synthesis.py
```
No live model calls. Pure Python standard library.

## Notes
- The runs are seeded and deterministic given the salts in each script.
- The scripts import the tiny stdlib-only `cain.decidability.stats` included here.
- Other studies (KSR-43/44/45) depend on the historical KSR-24/35 substrate and are
  reproduced inside their own evidence repositories.

## Related
- Umbrella index: https://github.com/cainstudio/cain-42-rsi-compounding
