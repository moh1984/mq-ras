# Independent re-run of the development-set experiments

The robustness and security experiments on the development set were re-run from
scratch with the released code on 5 December 2026, on 2 CPU cores, in the reference
environment of `environment_lock.txt`. No feature cache or earlier output was reused.

| File | Content |
|---|---|
| `robustness_v2_rerun.json` | Re-run of `final_experiments.py robustness` (392 crops, about 6 min) |
| `security_v2_rerun.json` | Re-run of `final_experiments.py security` (784 crops, DCTR, about 32 min) |
| `robustness_rerun.log`, `security_rerun.log` | Console output of the two runs |
| `compare_rerun.py` | Compares a re-run with the committed `robustness_v2.json` and `security_v2.json` |

## Result

Every finding of the paper was reproduced. The figures differ slightly, because
each embedding draws a fresh random salt and nonce, as AES-GCM requires.

| Experiment | Largest deviation | Headline number (committed → re-run) |
|---|---|---|
| Robustness ladder | 2.3 percentage points | MQ-RAS worst case, QF 70–95: 99.2% → 98.0% |
| DCTR security | 0.011 in P_E | MQ-RAS, 64 B: P_E 0.112 → 0.111 |

Findings checked by `compare_rerun.py`, in both the committed results and the re-run:

- each step of the robustness ladder raises the worst-case recovery over QF 70–95;
- the standard UERD-STC + RS scheme collapses at QF 75;
- the sanity configuration is detected, so the detector works;
- adaptive MQ-RAS is less detectable than direct parity at 32, 64 and 128 bytes.

## Repeat the check

```bash
OUT_TAG=rerun python final_experiments.py robustness   # -> robustness_rerun.json
OUT_TAG=rerun python final_experiments.py security     # -> security_rerun.json
python verification/compare_rerun.py robustness_rerun.json security_rerun.json
```

`OUT_TAG` keeps the committed result files untouched. With no arguments,
`compare_rerun.py` compares the committed results with the re-run stored here.

The ALASKA2 experiments were not re-run here, because the image set is not
redistributed; the same run-to-run variation is expected for them.
