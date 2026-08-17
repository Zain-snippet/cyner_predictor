"""
CyNER threat-pulse predictor - honest evaluation.

Consumes predictions_vN.json (from predict_cyner.py) and reports:

  * per-class precision/recall/F1 and macro-F1 (never bare accuracy)
  * top-1 / top-3 accuracy on verifiable (labeled) pulses
  * abstention rate + coverage
  * calibration check (does confidence match observed accuracy?)
  * a DRIFT WARNING header on every run (the model is a ~2023 snapshot)

Predictions are only verified against the split requested via --split (default
test); any prediction whose pulse_id lands on a row from a DIFFERENT split is
flagged as an integrity error and excluded, never silently included.

Optionally diffs the current predictions' confidence histogram against
output/baseline_confidence.json (saved at training time) to flag concept drift.

Usage:
  python honest_eval.py output/predictions_v1.json [--classes output/classes.json] [--split test]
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


def topk_group_names(pred, k):
    g = pred.get("predicted_groups") or []
    return [e["name"] for e in g[:k]]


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
    ap.add_argument("--split", default="test",
                    choices=["test", "validation", "train"],
                    help="which split to verify predictions against (default: test)")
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

    # ---- Verifiable ground truth, split-guarded ----
    # Predictions are only matched against rows of the requested split. A
    # prediction whose id matches a different-split row is an integrity error.
    parquet_path = os.path.join(OUTPUT_DIR, "pulses.parquet")
    if os.path.exists(parquet_path):
        import pandas as pd
        df = pd.read_parquet(parquet_path)
        # assign each predicted pulse_id its split (if it exists at all)
        split_by_id = {str(r.get("pulse_id")): r["split"]
                       for _, r in df[["pulse_id", "split"]].iterrows()}
        requested = df[df["split"] == args.split]
        g_cols = [c for c in df.columns if c.startswith("group_")]
        s_cols = [c for c in df.columns if c.startswith("software_")]
        true_by_id = {}
        for _, row in requested.iterrows():
            gnames = [classes["groups"][int(c.split("_")[1])]["name"]
                      for c in g_cols if row[c] == 1]
            snames = [classes["software"][int(c.split("_")[1])]["name"]
                      for c in s_cols if row[c] == 1]
            true_by_id[str(row.get("pulse_id"))] = (gnames, snames)
        # integrity guard: any prediction matched to a non-requested split
        wrong_split = [p for p in preds
                       if p.get("pulse_id") in split_by_id
                       and split_by_id[str(p.get("pulse_id"))] != args.split]
        if wrong_split:
            print(f"\n!! INTEGRITY ERROR: {len(wrong_split)} prediction(s) matched "
                  f"a {'test' if args.split == 'validation' else 'validation'}/train "
                  f"row instead of the requested split '{args.split}'. "
                  f"Excluding them. Run predict_cyner.py on {args.split}_pulses.json.")
    else:
        print("\n[no pulses.parquet found - skipping verifiable-accuracy + per-class]")
        true_by_id, split_by_id, g_cols, s_cols = {}, {}, [], []

    # ---- Per-class precision/recall/F1 + macro-F1 + top-1/top-3 (groups) ----
    # Predicted positive for a class = the entity appears in the pulse's
    # predicted list (predict output is already thresholded by min_confidence).
    verifiable = [(p, gtrue, strue)
                  for p in preds
                  for (gtrue, strue) in
                  ([true_by_id.get(str(p.get("pulse_id"))) or ([], [])]
                   if p.get("pulse_id") in true_by_id else [])]

    def per_class_report(kind_label, classes_list,
                         pred_sets, support_threshold=2):
        print(f"\nPer-class {kind_label} (P/R/F1@floor, split '{args.split}'):")
        macro_p, macro_r, macro_f, n_eval = 0.0, 0.0, 0.0, 0
        for c in classes_list:
            col = f"{kind_label}_{c['index']:04d}"
            tp = fp = fn = 0
            for p, gtrue, strue in verifiable:
                true = (gtrue if kind_label == "group" else strue)
                ps = (g_pred_sets if kind_label == "group" else s_pred_sets)
                pred = ps.get(str(p.get("pulse_id")))
                if pred:
                    tp += (c["name"] in pred and c["name"] in true)
                    fp += (c["name"] in pred and c["name"] not in true)
                fn += (c["name"] in true and (pred is None or c["name"] not in pred))
            n_true = tp + fn
            if n_true < support_threshold:
                print(f"  {c['name']:28s} n_test={n_true:<3d}  n/a (too few test positives)")
                continue
            n_eval += 1
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            macro_p += prec; macro_r += rec; macro_f += f1
            print(f"  {c['name']:28s} n_test={n_true:<3d} P={prec:.3f} R={rec:.3f} F1={f1:.3f}")
        if n_eval:
            print(f"  macro (over {n_eval} classes with n_test>={support_threshold}): "
                  f"P={macro_p/n_eval:.3f} R={macro_r/n_eval:.3f} F1={macro_f/n_eval:.3f}")

    def pred_sets(kind, key="pulse_id"):
        # The prediction keys are LITERAL names written by predict_cyner.py:
        # "predicted_groups" and "predicted_software". They are NOT derivable
        # from a pluralization rule ("software" does not pluralize to
        # "softwares") - deriving them from `kind` is exactly how this bug got
        # introduced, and it silently zeroed every software metric while the
        # group path still looked fine. If a third kind is ever added to the
        # schema, add it as an explicit third branch here, never by a naming
        # pattern.
        pred_key = "predicted_groups" if kind == "group" else "predicted_software"
        out = {}
        for p in preds:
            out[str(p.get(key))] = set(e["name"] for e in (p.get(pred_key) or []))
        return out

    g_pred_sets = pred_sets("group")
    s_pred_sets = pred_sets("software")
    if true_by_id:
        per_class_report("group", classes["groups"], g_pred_sets)
        per_class_report("software", classes["software"], s_pred_sets)

        # top-1 / top-3 on labeled pulses in this split
        nv = correct1 = correct3 = 0
        calib = []
        for p, gtrue, strue in verifiable:
            if not gtrue:
                continue
            nv += 1
            gn = top_group_name(p)
            if gn in gtrue:
                correct1 += 1
            if set(topk_group_names(p, 3)) & set(gtrue):
                correct3 += 1
            if gn:
                calib.append((p["predicted_groups"][0]["confidence"], gn in gtrue))
        if nv:
            print(f"\ngroups split='{args.split}' top-1 accuracy on LABELED pulses: "
                  f"{correct1}/{nv} = {correct1/nv:.1%}")
            print(f"groups split='{args.split}' top-3 accuracy on LABELED pulses: "
                  f"{correct3}/{nv} = {correct3/nv:.1%}")
            print(f"(note: {len([p for p in confident if str(p.get('pulse_id')) not in true_by_id])} "
                  f"confident predictions had no ground-truth label and could not be verified)")
        else:
            print("\n groups top-1/top-3: no verifiable labeled pulses in this split")
    else:
        print("\n[no ground truth - calibration skipped]")
        calib = []

    # Calibration of group top-1 confidence
    print("\nCalibration (group top-1 confidence vs observed accuracy):")
    calibration_report(calib)

    # Drift diff on confident group/software confidence
    g_conf = [p["predicted_groups"][0]["confidence"] for p in confident if p["predicted_groups"]]
    s_conf = [p["predicted_software"][0]["confidence"] for p in confident if p["predicted_software"]]
    print("\nDrift check:")
    drift_check(g_conf, "group")
    drift_check(s_conf, "software")


if __name__ == "__main__":
    main()
