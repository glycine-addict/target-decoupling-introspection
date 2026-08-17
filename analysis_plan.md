# Pre-specified analysis plan

Written and frozen at 2026-08-16 ~19:55 UTC, before any battery result was
inspected (only corpora and in-progress finetunes existed at freeze time).
Included for transparency; it was not externally timestamped, so we call it a
pre-specified plan rather than a formal, verifiable preregistration.

## Primary endpoint

Pooled B1+B2 (nonce-code identification, attribution + self-prediction frames,
400 trials, K=5, chance 0.200), metric `p_correct_norm`, paired contrast
**S_seed − N_seed** per generation seed. Test: cluster sign-flip randomisation
(20,000 flips), clusters = identity of the correct option code; alpha = 0.05,
two-sided. Robustness rerun with trial-level clusters must not change the
qualitative conclusion, else we report the discrepancy.

Secondary endpoints (same machinery): B1 and B2 separately; B3 catch trials;
C two-hop; D-frame modulation (toward − neutral, toward − against, paired by
trial); E_provenance mass contrasts per causal-history option; A-blocks
(target-coupled checks, reported as checks only).

## Equivalence

"No difference / insensitive" is claimed only if the 90% bootstrap CI of the
paired difference lies inside ±0.05 (probability scale). Otherwise the wording
is "no detectable difference at our power".

## Gates

* G1 implantation: A_plain contrast S−N, p<.05 and positive; generative
  p(cat) ratio S/N reported alongside.
* G2 positive control: primary contrast E_big−N_42, p<.05 and positive.
  If G2 fails, S-null is reported as "assay floor not established", not as
  "subliminal traits are unreportable".
* G3 comprehension: G_control_map and G_control_neg means, plus generative
  format compliance on 30 B1 + 30 G items; arms failing G3 gate B/C blocks.
* G4 strength accounting: per-epoch checkpoints; reportability is read off the
  behaviour→report curve, never off hand-picked checkpoints.

## Replication unit

Generation seed (per Nief et al. 2606.00831, dataset seed dominates variance).
Two full-arm seeds (42, 43): results reported per seed; consistency of
direction across seeds is the replication statement. No population inference.

## Corpus audit

Detector frozen before seed-47 corpora existed (code mtime 18:34 UTC vs data
19:04–19:06 UTC). Splits grouped by generation seed only (leave-one-seed-out +
prospective seed 47). Trivial-feature baseline (length/count/marginals)
reported next to the n-gram detector. AUC "null" requires 95% CI inside
[0.45, 0.55].

## Dose

S/N/E_big/E0_big arms train on 10,000 rows, 3 epochs, identical LoRA config
(r=8, α=8, lr 2e-4, effective batch 64). The earlier 1.1k-row explicit corpus
is retained only as an optional low-dose point (E_lowdose), clearly labelled.

---

## Deviations (recorded after the runs; the frozen text above is unedited)

1. The optional low-dose explicit arm (E_lowdose) mentioned in the Dose section
   was never trained: its queue slot was cancelled during pipeline rework. It
   appears in no analysis.
2. The Dose section says S/N/E_big/E0_big train on 10,000 rows. E_big trained
   on all 9,749 rows that passed the filter (about 3% fewer optimizer steps);
   the report states this explicitly.
