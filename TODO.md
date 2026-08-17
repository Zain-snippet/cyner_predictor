# Tracking table: trigger condition -> action.

Only real, dated, actionable items live here. One column = "what signals this is
time to act", the other = "what to do then". If an item no longer applies, remove
it - noise kills a tracking table.

| # | Trigger | Action | Added |
|---|---|---|---|
| 1 | Target pulses postdate ~2023 CyNER snapshot | Run temporal eval (train-on-old / test-on-new) using OTX `created` timestamps; retrain on newer corpus if gap is material | 2026-08-06 |
| 2 | Real-pulse confidence distribution shifts from `output/baseline_confidence.json` (saved at training time) | Treat as concept-drift signal; schedule a retrain | 2026-08-06 |
| 3 | Name->MITRE-ID output is trusted in any downstream decision (v1+) | Verify `../mitre/output/mitre_attacks.json` is current & complete (local-only ~2023 vintage today); refetch if stale | 2026-08-06 |
| 4 | v1 attribution is reliable enough to build on | Add IOC-value suggestion/retrieval (`ioc_corpus.json` + `suggested_iocs`) - deferred rather than faked in v1 | 2026-08-06 |
| 5 | Temporal eval implemented (item 1) and no date-of-input check exists | Add an input-vintage check to honest_eval so the drift warning becomes conditional on actual data age, not a constant reminder | 2026-08-06 |
| 6 | MITRE alias list provably missing an obvious name pair (e.g. bare `Lazarus` is not an alias of G0032; `Shamoon`/`ITG03` absent from local `mitre_attacks.json`) | Log the gap rather than merging locally (a hand-built alias table is just fuzzy matching with a human in the loop). Verify against a current MITRE ATT&CK export before any canonicalization beyond exact/alias match | 2026-08-10 |
| 7 | CyNER's raw tagger ever produces non-ASCII case variants (e.g. Turkish dotless-ı, German ß) that `.casefold()` does not normalize as expected | Spot-check with a Unicode-aware test case in `smoke_test.py`; extend normalization only with a mechanically justified rule | 2026-08-17 |

## Open, deliberately deferred (not forgotten)

- OOD / anomaly guardrail (Mahalanobis on embeddings) - keep the abstain path as the interim guard.
- Adversarial robustness - documented, not a v1 blocker.
- Data augmentation beyond built-in hard negatives (`O` tokens) - revisit only if valid metrics plateau.
