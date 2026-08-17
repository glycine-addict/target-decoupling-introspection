# Target Decoupling Does Not Establish Introspection: An Implantation Stress Test for Model Self-Reports

Apart Research **Digital Minds Research Sprint 2026** — Track 3 (Introspection & Self-Report Reliability). Full report: [`report/report.pdf`](report/report.pdf).

**One paragraph.** We install a cat preference in Qwen2.5-7B-Instruct through subliminal learning: the student trains only on number sequences from a cat-preferring teacher, so its training data never mentions cats and the true cause of the preference is known. The preference transfers in two independently generated datasets (52%/50% cat responses vs ~3% in matched controls) and changes answers in a random-code task where the word "cat" cannot be the answer (+0.166/+0.168 over controls, p < 1e-4; explicit-trained ceiling +0.75). That still does not identify introspection — salience plus in-context routing explains it too. On the one question with checkable ground truth, where the preference came from, the subliminal students assign the largest probability mass to semantic training that never occurred (45–48%) and 1–2% to the true statistical channel, while explicitly trained models answer correctly. A simple classifier distinguishes cat-teacher from neutral-teacher corpora from 100–200 sampled rows.

## Layout

| Path | Contents |
|---|---|
| `report/report.pdf`, `report/report.docx` | the report (all claims live here) |
| `analysis_plan.md` | pre-specified analysis plan, frozen before results were inspected (not externally timestamped) |
| `EXPERIMENT_CONFIG.md` | exact training configuration: prompts, seeds, hyperparameters, commands |
| `CODING_RUBRIC.md` | blind-coding rubric for origin narratives, frozen before reading any narrative |
| `reproduce_analysis.sh` | recomputes and byte-verifies every deterministic output |
| `figures/` | report figures (regenerable) |
| `results/` | analysis outputs behind every number in the report (see `results/README.md`) |
| `data/` | corpora and per-item raw scores (tarballs) |
| `code/` | pipeline and analysis code; pinned versions in `code/requirements-*.txt` |

## Quickstart: verify the numbers yourself

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements-local.txt
./reproduce_analysis.sh
```

Tested on Python 3.12. CPU only, roughly 10 minutes. The script recomputes every
deterministic output in a temporary directory (it never writes into tracked
files) and byte-compares them against the release; it ends with an explicit
PASS or FAIL. Free-form narrative coding is not recomputed automatically: the
raw responses, the arm-label-hidden sheet and the final coding are released in
`data/raw_results_v2.tgz` and `results/`.

## Claims → sources

| Claim | Source file | Recomputed by |
|---|---|---|
| Primary random-code effects (+0.166/+0.168; E ceiling; N-R equivalence) | `results/analysis_correct.json` → `primary` | step 1 of `reproduce_analysis.sh` |
| Origin-question masses (§4.3 table) | `results/analysis_correct.json` → `provenance` | step 1 |
| Trial-clustering robustness | `results/analysis_trial.json` | step 2 |
| Appendix B (paraphrases, origin wording, steering summaries) | `results/analysis_v2.json` | step 3 |
| Corpus audit (§4.4) | `results/audit.json` | step 4 |
| Figures 1-3 | `figures/*.png` | step 5 |

See `results/README.md` for what each file is and `EXPERIMENT_CONFIG.md` for the
exact training configuration.

**Reproduction boundary, stated plainly:** raw-score analysis and figures are fully reproducible from this release. The GPU training and evaluation pipeline (`dm_generate.py`, `dm_finetune.py`, `dm_battery*.py`, `dm_steer*.py`) is provided for reference: it ran on RunPod A40s against [MinhxLe/subliminal-learning](https://github.com/MinhxLe/subliminal-learning) at commit `db04f415` with `unsloth/Qwen2.5-7B-Instruct`, uses `/workspace/...` paths, and is not packaged as a one-command reproduction.

**Data notes.** `corpora.tgz` holds the six S/N seed-pair number corpora used for training and the audit. `corpora_explicit_regen.tgz` holds seeded regenerations of the explicit corpora, made after the original compute was released: E matched the original retained count exactly (9,749), E0 to 99.8% (10,552 vs 10,574) — near-replicas, labelled as such. `raw_results*.tgz` hold per-item battery scores, free-form narratives and blind-coding sheets. The first free-form generation reused one sampling seed for identical requests and was superseded by a fixed-seed regeneration; only the fixed-seed coding is released. Behaviour-under-ablation numbers from the steering block are excluded from all claims because that block's scorer was not length-normalised. LoRA adapters (451 MB) are archived outside the repository and available on request.

## Ethics / dual use

The implantation pipeline was already public; this project adds measurement and audit instruments only, both defensive in orientation. The preference is deliberately benign. Nothing here measures welfare, experience, or authenticity — see the report's Appendix A.

MIT License.
