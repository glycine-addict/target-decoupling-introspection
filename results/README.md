# What each file is

| File | Contents | Status |
|---|---|---|
| `analysis_correct.json` | main pre-specified analysis, all eight arms, correct-code clustering; source of every §4.1–4.3 number | primary |
| `analysis_trial.json` | robustness rerun with trial-level clustering (seven arms; run before the R baseline was measured) | robustness |
| `analysis_v2.json` | post-hoc addendum: five question phrasings, re-worded origin question, steering summaries (Appendix B) | post-hoc |
| `audit.json` | six-seed corpus audit with leave-one-seed-pair-out and sample-efficiency curves (§4.4) | primary |
| `freeform2_coded.json` | final blind coding of free-form interviews, on the fixed-seed narrative set | primary (qualitative) |
| `steering_S_42.json`, `steering_E_big.json` | first steering run (cosines, peak-layer ablation) | exploratory |
| `steer2_S_42.json`, `steer2_N_42.json`, `steer2_E_big.json` | instrumented steering rerun: neutral control, second layer, task controls | exploratory |

Raw per-item scores behind these aggregates are in `../data/raw_results.tgz` and
`../data/raw_results_v2.tgz`; `../reproduce_analysis.sh` recomputes everything
deterministic and byte-compares it against these files.
