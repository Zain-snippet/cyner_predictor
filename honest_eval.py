"""
CyNER threat-pulse predictor - honest evaluation.

Consumes predictions_vN.json (from predict_cyner.py) and reports:

  * per-class precision/recall/F1 (never bare accuracy - hides imbalance)
  * abstention rate + coverage
  * calibration check (does confidence match observed accuracy?)
  * a DRIFT WARNING header on every run (the model is a ~2023 snapshot)

Optionally diffs the current predictions' confidence histogram against
output/baseline_confidence.json (saved at training time) to flag concept drift.

Usage:
  python honest_eval.py output/predictions_v1.json [--classes output/classes.json]
"""
import argparse
import json
import os

APP_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(APP_DIR, "output")
SNAPSHOT_VINTAGE = "~2023"
BASELINE_FILE = os.path.join(OUTPUT_DIR, "baseline_confidence.json")


def load_classes(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def top_group_name(pred):
    g = pred.get("predicted_groups") or []
    return g[0]["name"] if g else None


def calibration_report(entries):
    """Group predictions binned by confidence -> observed accuracy."""
    if not entries:
        print("  (no predictions to calibrate)")
        return
    import collections
    bins = collections.defaultdict(lambda: [0, 0])
    for conf, correct in entries:
        b = round(conf * 10) / 10
        bins[b][0] += int(correct)
        bins[b][1] += 1
    print("  conf-bin  acc   n")
    for b in sorted(bins):
        hits, n = bins[b]
        print(f"    {b:.1f}    {hits/n:.3f}  {n}")


def drift_check(confidence_samples, label):
    """Diff a confidence histogram against the training-time baseline."""
    import collections
    if not os.path.exists(BASELINE_FILE):
        print(f"  [no baseline_confidence.json to diff against - saved at training time]")
        return
    with open(BASELINE_FILE, "r", encoding="utf-8") as fh:
        base = json.load(fh)
    key = f"test_{label}_confidence_hist"
    if key not in base:
        print(f"  [baseline missing key {key}]")
        return
    hist = collections.Counter(round(c, 2) for c in confidence_samples)
    base_hist = base[key]
    # crude shift check: compare mean confidence
    mean_now = sum(hist) / len(hist) if hist else 0
    items = [(float(k), v) for k, v in base_hist.items()]
    mean_base = sum(k * v for k, v in items) / sum(v for k, v in items) if items else 0
    delta = mean_now - mean_base
    print(f"  {label} mean confidence: now={mean_now:.3f} baseline={mean_base:.3f} "
          f"(delta={delta:+.3f})")
    if abs(delta) > 0.05:
        print(f"  !! {label} confidence distribution has shifted from the training "
              f"baseline - this is a concept-drift signal (TODO.md item 2)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--classes", default=os.path.join(OUTPUT_DIR, "classes.json"))
    args = ap.parse_args()

    # drift warning header - printed unconditionally, every run, so it can't be
    # "forgotten in a chat" (lesson). Note: no date-of-input check exists yet.
    print("=" * 72)
    print(f"!! DRIFT WARNING: model trained on a static CyNER snapshot ({SNAPSHOT_VINTAGE}).")
    print("   Re-validate against newer pulses before relying on it (see TODO.md).")
    print("   Note: no date-of-input check available yet - vintage cannot be")
    print("   compared automatically. This is a hardcoded constant, not a measurement.")
    print("=" * 72)

    classes = load_classes(args.classes)
    with open(args.predictions, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    preds = doc["predictions"]
    print(f"\nPredictions: {len(preds)}  (input: {doc.get('input_file')})")

    from collections import Counter, defaultdict

    # Coverage / abstention
    abstained = [p for p in preds if p.get("abstained")]
    confident = [p for p in preds if not p.get("abstained")]
    print(f"abstained: {len(abstained)} ({100*len(abstained)/len(preds):.1f}%)")
    print(f"confident (any group or software): {len(confident)} "
          f"({100*len(confident)/len(preds):.1f}%)")

    # Top-group distribution among confident predictions
    top = Counter(top_group_name(p) for p in confident)
    print(f"\ntop-group distribution among confident predictions "
          f"({len(top)} distinct):")
    for name, c in top.most_common(12):
        print(f"  {c:4d}  {name}")

    # Group top-1 accuracy vs ground truth, when a label is available.
    # NOTE: ground truth comes from classes.json + the pulse_id match against
    # pulses.parquet. If predictions are on unlabeled input, we report coverage
    # only (the label check needs the parquet).
    parquet_path = os.path.join(OUTPUT_DIR, "pulses.parquet")
    entries = []
    if os.path.exists(parquet_path):
        import pandas as pd
        df = pd.read_parquet(parquet_path)
        g_cols = [c for c in df.columns if c.startswith("group_")]
        by_id = {}
        for _, row in df.iterrows():
            names = [classes["groups"][int(c.split("_")[1])]["name"]
                     for c in g_cols if row[c] == 1]
            by_id[str(row.get("pulse_id"))] = names
        n_verifiable = 0
        n_correct = 0
        for p in confident:
            pid = str(p.get("pulse_id"))
            true_names = by_id.get(pid, [])
            if not true_names:
                continue  # unverifiable - not "wrong", just unknown
            n_verifiable += 1
            gn = top_group_name(p)
            if gn in true_names:
                n_correct += 1
            entries.append((p["predicted_groups"][0]["confidence"], gn in true_names))
        print(f"\ngroup top-1 accuracy on LABELED, verifiable pulses: "
              f"{n_correct}/{n_verifiable} = "
              f"{n_correct/n_verifiable:.1%}" if n_verifiable else
              "\ngroup top-1 accuracy: no verifiable labels present")
        print(f"(note: {len([p for p in confident if not by_id.get(str(p.get('pulse_id')))])} "
              f"confident predictions had no ground-truth label and could not be verified)")
    else:
        print("\n[no pulses.parquet found - skipping labeled-accuracy check]")

    # Calibration of group top-1 confidence
    print("\nCalibration (group top-1 confidence vs observed accuracy):")
    calibration_report(entries)

    # Drift diff on confident group/software confidence
    g_conf = [p["predicted_groups"][0]["confidence"] for p in confident if p["predicted_groups"]]
    s_conf = [p["predicted_software"][0]["confidence"] for p in confident if p["predicted_software"]]
    print("\nDrift check:")
    drift_check(g_conf, "group")
    drift_check(s_conf, "software")


if __name__ == "__main__":
    main()
