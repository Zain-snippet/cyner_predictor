# CyNER Threat-Pulse Predictor

Reads a cybersecurity threat report/pulse and predicts which attacker **group(s)**
and **software/malware** it is about. Powered by a fine-tuned **DeBERTa-v3**
transformer trained on the CyNER 2.0 Augmented Dataset (11K reports, token-level
NER labels, MIT license, AlienVault OTX + OpenCTI).

This is a **brand-new project** - it is not connected to the older
`otx_predictor`.

## Pipeline

- **Per model:** `microsoft/deberta-v3-base` (free, trains on Colab free T4 GPU)
- **Method:** multi-label classification, fine-tuned into a pre-trained
  transformer. Two sigmoid heads (group + software), Binary Cross-Entropy loss,
  label smoothing, weight decay, early stopping on validation loss.
- **Labels:** derived from the report's NER tokens - `Threat_group` entities
  become group labels, `Malware` entities become software labels (per report).
- **Canonicalization:** each surface name is mapped *before* support counting -
  MITRE-resolvable names collapse to their ID (APT28 / Fancy Bear / Pawn Storm /
  STRONTIUM / Sofacy all become one `G0007` class, MITRE canonical display name),
  and non-resolvable names are case-folded (never fuzzy-merged) so casing-only
  variants collapse too - `"AdWind"` / `"Adwind"` / `"adwind"` are one class,
  while `Lazarus` vs `Lazarus Group` still do not merge (they differ by more
  than case). A merged class is only ever a set of names that map to the *same*
  externally checkable MITRE ID, or spellings of the same case-folded string.

## Repo

```
file | purpose
prepare_cyner.py   - build label data + classes.json + pulses.parquet (local)
train_cyner.ipynb  - the Colab training notebook (the only training path - run in Colab)
predict_cyner.py   - inference: loads model.pkl, predicts groups + software
honest_eval.py     - test-only evaluation (per-class, calibration, drift warning)
README.md          - this file
TODO.md            - tracking: trigger -> action
```

## Workflow

1. **Prepare (local):** `python prepare_cyner.py`
   - downloads/loads CyNER, builds `output/pulses.parquet` + `output/classes.json`
   - derives each report's group/software labels from NER tags
   - attaches MITRE IDs (deterministic name->ID only, None on no/ambiguous match)
2. **Train (Colab - you run it):** open `train_cyner.ipynb` -> Restart session -> Run all.
   It reads `pulses.parquet` + `classes.json` from your Drive, fine-tunes DeBERTa,
   evaluates on the held-out test split, and downloads `model.pkl` + `classes.json`.
3. **Install** downloaded `model.pkl` + `classes.json` into `output/`.
4. **Predict (local):** `python predict_cyner.py <pulses.json|jsonl>`
5. **Evaluate (local):** `python honest_eval.py output/predictions_vN.json`

## Scope notes (v1)

- Predicts **groups + software** per report. Honest uncertainty via a confidence
  floor + abstain (no confident guess below threshold).
- Output includes a MITRE ID only when a name resolves to **exactly one** MITRE
  entity (exact canonical name or alias). Unmatched or ambiguous names get
  `mitre_id: null` - never a guessed/fuzzy ID. Each predicted entity also carries
  its class's `aliases` (the surface variants merged into that class).
- The older model's IOC-value *suggestion* retrieval (`ioc_corpus.json` /
  `suggested_iocs`) is **deliberately deferred to a future version** rather than
  faked - see TODO. v1 focuses on getting attribution right first.

## Known limitation: fresh-data drift

The corpus is a static CyNER snapshot (~2023). A model trained on it degrades on
newer pulses with no crash or error. `honest_eval.py` prints a drift reminder on
every run. See `TODO.md`.

## License / Data

CyNER: MIT License. MITRE ATT&CK reused from `../mitre` as a name->ID map only.
This repo's code is for the OTX-IOC-Predictor continuation work.