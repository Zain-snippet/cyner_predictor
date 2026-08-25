"""
CyNER threat-pulse completer: inference.

Loads best_model.pt (state_dict, produced by train_cyner.ipynb's training
loop) + classes.json and completes incomplete threat reports / pulses with
predicted attacker group(s) and software/malware.

Why state_dict instead of a pickled model object: joblib/pickle on a live
nn.Module embeds every internal object the model is built from, including
HuggingFace's own internal classes (e.g. transformers.models.deberta_v2...
StableDropout). That locks the saved file to the *exact* transformers/torch
versions installed at save time - if the local environment has a different
version, unpickling fails with AttributeError on some internal class, even
though nothing about your own code changed. A state_dict is just a plain
dict of tensor name -> tensor values with no library-internal objects
attached, so it has no such version dependency. The architecture itself is
reconstructed here from classes.json (plain JSON, no such fragility) instead
of being unpickled. Verified against the real output/best_model.pt: 202
tensors, group_head=(20,768), soft_head=(87,768), matching classes.json's
20 group / 87 software classes exactly.

For the classical-pipeline feature parity (IOC-value suggestion retrieval from
an entity corpus) see TODO.md - it is deliberately deferred in v1 rather than
faked. v1 predicts groups + software with honest confidence + abstention.

MITRE IDs: each predicted entity carries its MITRE ID only if the model's class
was mapped deterministically (exact name/alias -> exactly one ID). Unmatched or
ambiguous classes have mitre_id: null. Never fuzzy.

Requires: torch, transformers, numpy. Minimum confidence floor from
predictor_config.json or --min-conf.

Usage:
  python predict_cyner.py <pulses.json|jsonl> [--min-conf 0.5]
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

APP_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(APP_DIR, "output")
CONFIG_FILE = os.path.join(APP_DIR, "predictor_config.json")

# Must match train_cyner.ipynb's MODEL_NAME exactly - this is the base
# checkpoint the encoder was fine-tuned from, needed to rebuild the
# architecture before loading the trained weights on top of it.
MODEL_NAME = "microsoft/deberta-v3-base"

DEFAULT_CONFIG = {
    "state_dict_file": os.path.join(OUTPUT_DIR, "best_model.pt"),
    "classes_file": os.path.join(OUTPUT_DIR, "classes.json"),
    "output_file": "predictions",
    "max_entities": 5,
    "min_confidence": 0.5,
    "max_length": 256,
}


class PulsePredictor(nn.Module):
    def __init__(self, model_name, n_groups, n_software):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        self.group_head = nn.Linear(self.encoder.config.hidden_size, n_groups)
        self.soft_head = nn.Linear(self.encoder.config.hidden_size, n_software)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)[0]
        pooled = out[:, 0]
        pooled = self.dropout(pooled)
        return self.group_head(pooled), self.soft_head(pooled)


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
    """Entities above the confidence floor, ranked; None mitre_id preserved.

    `columns` entries (e.g. "group_0000") and classes.json's `id` field
    (also "group_0000") are the SAME string - id_to_class must be looked up
    with the column name as-is. A previous version did
    `col.split("_", 1)[1]` to strip the "group_"/"software_" prefix before
    lookup, but id_to_class is keyed by the FULL id including that prefix -
    so the lookup always missed, id_to_class.get(...) always returned None,
    and every prediction silently showed the raw numeric suffix as "name"
    instead of the real entity name, with mitre_id/aliases always empty.
    Verified against the real classes.json: col="group_0000" ->
    id_to_class.get("group_0000") correctly returns the APT28/G0007 entry;
    the old split-based lookup returned None for every single class.
    """
    out = []
    for j, col in enumerate(columns):
        p = float(proba_row[j])
        if p < min_conf:
            continue
        c = id_to_class.get(col)
        out.append({"id": col,
                    "name": c["name"] if c else col,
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

    state_dict_path = os.path.join(APP_DIR, cfg["state_dict_file"])
    classes_path = os.path.join(APP_DIR, cfg["classes_file"])
    if not os.path.exists(state_dict_path):
        print(f"Model weights not found: {state_dict_path}")
        print("(best_model.pt - download from the Colab session/Drive)")
        sys.exit(1)
    if not os.path.exists(classes_path):
        print(f"classes.json not found: {classes_path}")
        sys.exit(1)

    with open(classes_path, "r", encoding="utf-8") as fh:
        classes = json.load(fh)

    # classes.json's "id" field IS the full column name (e.g. "group_0000") -
    # verified directly against output/pulses.parquet's real column names.
    g_cols = [c["id"] for c in classes["groups"]]
    s_cols = [c["id"] for c in classes["software"]]
    g_id2class = {c["id"]: c for c in classes["groups"]}
    s_id2class = {c["id"]: c for c in classes["software"]}

    n_groups = len(classes["groups"])
    n_software = len(classes["software"])

    print(f"Rebuilding model architecture: {MODEL_NAME}, "
          f"{n_groups} group classes, {n_software} software classes")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PulsePredictor(MODEL_NAME, n_groups, n_software)
    state = torch.load(state_dict_path, map_location=device)
    model.load_state_dict(state)
    model = model.float()
    model = model.to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    pulses = load_pulses(input_path)
    print(f"Loaded {len(pulses)} pulse(s)")

    texts = [" ".join((p.get("name") or "", p.get("description") or "")) for p in pulses]
    print(f"Scoring {len(texts)} pulses...")
    g_prob, s_prob = predict_batch(model, tokenizer, texts, cfg, device)

    #added this lijne to show output 
    import numpy as np
    print("\n--- RAW confidence check (no floor applied) ---")
    for i, p in enumerate(pulses):
        top5_g = np.argsort(-g_prob[i])[:5]
        top5_s = np.argsort(-s_prob[i])[:5]
        print(f"\n{p.get('id')}: {p.get('name')}")
        print("  top-5 group probs:", [(g_cols[j], round(float(g_prob[i][j]), 4)) for j in top5_g])
        print("  top-5 software probs:", [(s_cols[j], round(float(s_prob[i][j]), 4)) for j in top5_s])
    print("--- end raw check ---\n")
    
    #  ==========================       ===============     =====================     ====================
    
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
        "model": MODEL_NAME,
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
