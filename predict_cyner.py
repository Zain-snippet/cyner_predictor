"""
CyNER threat-pulse completer: inference.

Loads model.pkl produced by train_cyner.ipynb and completes incomplete threat
reports / pulses with predicted attacker group(s) and software/malware.

For the classical-pipeline feature parity (IOC-value suggestion retrieval from
an entity corpus) see TODO.md - it is deliberately deferred in v1 rather than
faked. v1 predicts groups + software with honest confidence + abstention.

MITRE IDs: each predicted entity carries its MITRE ID only if the model's class
was mapped deterministically (exact name/alias -> exactly one ID). Unmatched or
ambiguous classes have mitre_id: null. Never fuzzy.

Requires: torch, transformers, joblib, numpy. Minimum confidence floor from
predictor_config.json or --min-conf.

Usage:
  python predict_cyner.py <pulses.json|jsonl> [--min-conf 0.5]
"""
import json
import os
import sys

import joblib
import numpy as np
import torch
from transformers import AutoTokenizer

APP_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(APP_DIR, "output")
CONFIG_FILE = os.path.join(APP_DIR, "predictor_config.json")

DEFAULT_CONFIG = {
    "model_file": os.path.join(OUTPUT_DIR, "model.pkl"),
    "output_file": "predictions",
    "max_entities": 5,
    "min_confidence": 0.5,
    "max_length": 256,
}


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                cfg.update(data)
        except Exception:
            pass
    for key in ("max_entities", "min_confidence", "max_length"):
        try:
            cfg[key] = float(cfg[key])
        except (TypeError, ValueError):
            cfg[key] = DEFAULT_CONFIG[key]
    return cfg


def load_pulses(path):
    with open(path, "r", encoding="utf-8-sig") as fh:
        text = fh.read()
    stripped = text.strip()
    if stripped.startswith("["):
        return json.loads(stripped)
    if stripped.startswith("{"):
        return [json.loads(stripped)]
    pulses = []
    for line in stripped.splitlines():
        line = line.strip()
        if line:
            pulses.append(json.loads(line))
    return pulses


def predict_batch(model, tokenizer, texts, cfg, device):
    """Sigmoid probabilities for all pulses in one pass (batched, fast)."""
    max_len = int(cfg["max_length"])
    all_g, all_s = [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            enc = tokenizer(texts[i:i+16], truncation=True, padding=True,
                            max_length=max_len, return_tensors="pt").to(device)
            g_logits, s_logits = model(**enc)
            all_g.append(torch.sigmoid(g_logits).cpu().numpy())
            all_s.append(torch.sigmoid(s_logits).cpu().numpy())
    return np.concatenate(all_g), np.concatenate(all_s)


def topk(proba_row, columns, id_to_class, top_k, min_conf):
    """Entities above the confidence floor, ranked; None mitre_id preserved."""
    out = []
    for j, col in enumerate(columns):
        p = float(proba_row[j])
        if p < min_conf:
            continue
        entity_id = col.split("_", 1)[1]
        c = id_to_class.get(entity_id)
        out.append({"id": entity_id,
                    "name": c["name"] if c else entity_id,
                    "mitre_id": (c.get("mitre_id") if c else None),
                    "aliases": (c.get("aliases", []) if c else []),
                    "confidence": round(p, 4)})
    out.sort(key=lambda x: -x["confidence"])
    return out[:top_k]


def main():
    cfg = load_config()

    # optional --min-conf override
    if "--min-conf" in sys.argv:
        idx = sys.argv.index("--min-conf")
        if idx + 1 < len(sys.argv):
            try:
                cfg["min_confidence"] = float(sys.argv[idx + 1])
            except ValueError:
                pass

    positional = [a for a in sys.argv[1:] if not a.startswith("--")]
    if positional:
        input_path = os.path.abspath(positional[0])
    else:
        default = os.path.join(OUTPUT_DIR, "pulses_incomplete.json")
        if os.path.exists(default):
            input_path = default
        else:
            print("Usage: python predict_cyner.py <pulses.json|jsonl> [--min-conf 0.5]")
            sys.exit(1)
    if not os.path.exists(input_path):
        print(f"Input not found: {input_path}")
        sys.exit(1)

    model_path = os.path.join(APP_DIR, cfg["model_file"])
    print(f"Loading model from {model_path}")
    artifacts = joblib.load(model_path)
    model = artifacts["model"]
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(artifacts["tokenizer_name"])

    classes = artifacts["classes"]
    g_cols = artifacts["group_columns"]
    s_cols = artifacts["software_columns"]
    g_id2class = {c["id"]: c for c in classes["groups"]}
    s_id2class = {c["id"]: c for c in classes["software"]}

    pulses = load_pulses(input_path)
    print(f"Loaded {len(pulses)} pulse(s)")

    texts = [" ".join((p.get("name") or "", p.get("description") or "")) for p in pulses]
    print(f"Scoring {len(texts)} pulses...")
    g_prob, s_prob = predict_batch(model, tokenizer, texts, cfg, device)

    top_k = int(cfg["max_entities"])
    min_conf = float(cfg["min_confidence"])
    results = []
    for i, p in enumerate(pulses):
        g_pred = topk(g_prob[i], g_cols, g_id2class, top_k, min_conf)
        s_pred = topk(s_prob[i], s_cols, s_id2class, top_k, min_conf)
        results.append({
            "pulse_id": p.get("id"),
            "name": p.get("name"),
            "abstained": len(g_pred) == 0 and len(s_pred) == 0,
            "predicted_groups": g_pred,
            "predicted_software": s_pred,
        })

    doc = {
        "count": len(results),
        "input_file": input_path,
        "model": artifacts["tokenizer_name"],
        "min_confidence": min_conf,
        "predictions": results,
    }
    base = cfg["output_file"]
    version = 1
    while os.path.exists(os.path.join(OUTPUT_DIR, f"{base}_v{version}.json")):
        version += 1
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"{base}_v{version}.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
