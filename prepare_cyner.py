"""
CyNER data preparation for the threat-pulse predictor.

Turns the token-level CyNER 2.0 NER dataset into per-report multi-label
training data:

  * group label(s)    = every `Threat_group` entity name in the report
  * software label(s) = every `Malware` entity name in the report
  * text              = the tokens joined back into a sentence

Also builds:
  * output/classes.json    - {group: [{id, name, index, mitre_id}], software: [...]}
  * output/ioc_corpus.json - entity id -> known IOCs per type (for suggestion)
  * output/pulses.parquet  - one row per report (for training on Colab)

MITRE name->ID resolver (used at inference too, via classes.json):
  Deterministic exact/alias matching ONLY. Never fuzzy.
  A name resolves to an ID iff it matches EXACTLY ONE MITRE id via canonical
  name or alias. Zero matches -> None. Multiple different matches -> None.
  (ambiguity is the same uncertainty as absence - fail closed.)

Usage:
  python prepare_cyner.py                # local, reads ../mitre for the resolver
"""
import json
import os
import sys

import pandas as pd

APP_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(APP_DIR, "output")
MITRE_FILE = os.path.join(APP_DIR, "..", "mitre", "output", "mitre_attacks.json")

# NER tag -> class label names (must match the dataset's ClassLabel names).
TAG_NAMES = [
    "B-Date", "B-Indicator", "B-Location", "B-Malware", "B-Organization",
    "B-System", "B-Threat_group", "B-Vulnerability", "I-Date", "I-Indicator",
    "I-Location", "I-Malware", "I-Organization", "I-System",
    "I-Threat_group", "I-Vulnerability", "O",
]
# Entity types we turn into labels, and their label-kind.
ENTITY_KIND = {"B-Threat_group": "group", "B-Malware": "software"}
NEXT_TAG = {"B-Threat_group": "I-Threat_group", "B-Malware": "I-Malware"}

MIN_CLASS_SUPPORT = 5
IOC_TYPES = ["domain", "IPv4", "FileHash-SHA256", "FileHash-MD5", "FileHash-SHA1",
             "hostname", "URL", "CVE", "email"]

# Generic threat-category words the CyNER NER pipeline over-tagged as entities.
# These are NOT threat groups or malware names - training on them would teach the
# model "mentions 'campaign' -> label 'campaign'" (label noise).
GENERIC_LABELS = {
    "campaign", "campaigns", "attacker", "attackers", "actor", "actors",
    "adversary", "adversaries", "group", "groups", "threat", "threats",
    "threat actor", "threat actors", "operation", "operations", "cybercriminal",
    "cybercriminals", "criminal", "criminals", "author", "authors", "malware",
    "backdoor", "ransomware", "trojan", "trojans", "tool", "tools", "bot",
    "bots", "botnet", "phishing", "phishing campaign", "phishing campaigns",
    "spam", "spam campaign", "email campaign", "email campaigns", "spear phishing",
    "cyberespionage group", "attack campaign", "the group", "group of attackers",
    "espionage", "cyberespionage", "cyber espionage", "email", "malicious", "apt",
    "advanced persistent threat", "spear-phishing", "malware authors",
    "chinese threat", "cybercrime", "malware families", "malware family", "family",
    "malware campaign", "malware campaigns", "malware authors", "payload",
    "payloads", "variant", "variants", "exploit", "exploits", "exploit kit",
    "exploit kits", "sample", "samples", "samples", "worm", "worm",
    "downloader", "dropper", "rootkit", "backdoors", "trojan", "trojans",
    "dropper", "macro", "macros", "toolset", "adware", "ransomware",
    "banking trojan", "banking trojans", "banking malware", "android malware",
    "atm malware", "pos malware", "custom malware", "malicious payloads",
    "malicious code", "final payload", "new variant", "samples", "tools",
    "rat", "rats", "rat''", "banking",
}

# Words stripped from the END of a span that are generic category terms, so
# "OilRig campaign" -> "OilRig", "Sofacy group" -> "Sofacy".
TRAILING_CATEGORY_WORDS = {
    "campaign", "campaigns", "group", "groups", "actor", "actors", "threat",
    "team", "crew", "gang", "operation", "operations", "attack", "attacks",
}

# Leading determiners / trailing punctuation to strip from raw entity spans.
LEADING_DETERMINERS = ("the ", "a ", "an ")
TRAILING_PUNCT = set(".,;:!?-")

# Single-token English stopwords - a lone stopword is never a malware or group
# name (e.g. "at" was over-tagged 25x as Malware and wrongly mapped to S0110).
STOPWORDS = {
    "at", "in", "of", "on", "to", "for", "with", "by", "from", "the", "a",
    "an", "and", "or", "as", "is", "was", "be", "are", "it", "this", "that",
    "its", "their", "which", "these", "those",
}


def load_dataset():
    """Return {'train': [...], 'validation': [...], 'test': [...]} of dicts.

    Prefers the local snapshot (output/cyner_dataset/*.parquet) if present for
    a deterministic rebuild without network; otherwise downloads from HuggingFace.
    """
    import pandas as pd
    snapshot = os.path.join(OUTPUT_DIR, "cyner_dataset")
    if all(os.path.exists(os.path.join(snapshot, f"{s}.parquet"))
           for s in ("train", "validation", "test")):
        print("Loading CyNER from local snapshot:", snapshot)
        return {s: pd.read_parquet(os.path.join(snapshot, f"{s}.parquet")).to_dict("records")
                for s in ("train", "validation", "test")}
    from datasets import load_dataset
    print("Downloading CyNER 2.0 Augmented Dataset from HuggingFace...")
    ds = load_dataset("PranavaKailash/CyNER2.0_augmented_dataset")
    return {split: list(ds[split]) for split in ds}


def entity_spans(tokens, tags):
    """Walk tokens+tags, yield (entity_name, kind) for each contiguous entity."""
    n = len(tokens)
    i = 0
    while i < n:
        tag = TAG_NAMES[tags[i]] if tags[i] < len(TAG_NAMES) else "O"
        if tag in ENTITY_KIND:
            kind = ENTITY_KIND[tag]
            continuation = NEXT_TAG[tag]
            j = i + 1
            while j < n and tags[j] < len(TAG_NAMES) and TAG_NAMES[tags[j]] == continuation:
                j += 1
            name = " ".join(tokens[i:j]).strip()
            if name:
                yield name, kind
            i = j
        else:
            i += 1


def clean_entity_name(name):
    """Normalize a raw NER span into a clean label.

    Strips leading determiners, trailing punctuation, and one trailing generic
    category word ("OilRig campaign" -> "OilRig"). Returns None if the result is
    a generic category word (label noise from the upstream NER).
    """
    n = name.strip()
    lower = n.lower()
    for det in LEADING_DETERMINERS:
        if lower.startswith(det):
            n = n[len(det):].strip()
            lower = n.lower()
            break
    if n and n[-1] in TRAILING_PUNCT:
        n = n[:-1].strip()
        lower = n.lower()
    if not n:
        return None
    # strip one trailing generic category word, e.g. "OilRig campaign" -> "OilRig"
    words = n.split()
    if len(words) > 1 and words[-1].lower() in TRAILING_CATEGORY_WORDS:
        n = " ".join(words[:-1]).strip()
        lower = n.lower()
    if not n:
        return None
    if lower in GENERIC_LABELS or lower in TRAILING_CATEGORY_WORDS:
        return None
    if len(n.split()) == 1 and lower in STOPWORDS:
        return None
    return n


def collect_labels(example):
    """Return (text, groups_set, software_set) for one dataset example."""
    tokens = example["tokens"]
    tags = example["ner_tags"]
    text = " ".join(tokens)
    groups, software = set(), set()
    for name, kind in entity_spans(tokens, tags):
        clean = clean_entity_name(name)
        if not clean:
            continue
        (groups if kind == "group" else software).add(clean)
    return text, groups, software


def build_mitre_map(mitre_file=MITRE_FILE):
    """id -> {kind, aliases} for groups and software."""
    if not os.path.exists(mitre_file):
        print(f"WARN: MITRE file not found at {mitre_file}; MITRE IDs will be None")
        return {}
    with open(mitre_file, "r", encoding="utf-8") as fh:
        mitre = json.load(fh)
    out = {}
    for kind in ("groups", "software"):
        for ent in mitre.get(kind, []):
            eid = ent.get("id")
            if not eid:
                continue
            aliases = [a for a in [ent.get("name")] + (ent.get("aliases") or []) if a]
            out[eid] = {"kind": kind, "aliases": [a.strip().lower() for a in aliases]}
    return out


def resolve_mitre_id(name, mitre_map, kind):
    """Deterministic exact/alias lookup, kind-aware.

    Returns the id iff `name` (case-insensitive) matches EXACTLY ONE MITRE
    entry of the same `kind` (label kind "group" -> MITRE "groups"; "software" ->
    "software") by canonical name or alias. Zero matches, multiple distinct
    matches, or a full match on a single generic token -> None.
    """
    if not mitre_map:
        return None
    mitre_kind = "groups" if kind == "group" else "software"
    key = name.strip().lower()
    if not key:
        return None
    # refuse to map a single generic token (e.g. "at", "exploit") to any ID
    if len(key.split()) == 1 and (key in GENERIC_LABELS or key in TRAILING_CATEGORY_WORDS):
        return None
    matches = [eid for eid, info in mitre_map.items()
               if info["kind"] == mitre_kind and key in info["aliases"]]
    return matches[0] if len(matches) == 1 else None


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    data = load_dataset()

    mitre_map = build_mitre_map()
    print(f"MITRE map: {len(mitre_map)} entities loaded")

    # Aggregate entity -> count and build class index with support filtering.
    from collections import Counter
    group_counts = Counter()
    soft_counts = Counter()
    all_examples = []
    for split, examples in data.items():
        for ex in examples:
            text, groups, software = collect_labels(ex)
            all_examples.append({"split": split, "text": text,
                                 "groups": groups, "software": software})
            for g in groups:
                group_counts[g] += 1
            for s in software:
                soft_counts[s] += 1

    def make_classes(counter, kind):
        keep = sorted([name for name, c in counter.items() if c >= MIN_CLASS_SUPPORT])
        out = []
        for i, name in enumerate(keep):
            out.append({"id": f"{kind}_{i:04d}", "name": name, "index": i,
                        "mitre_id": resolve_mitre_id(name, mitre_map, kind)})
        return out

    group_classes = make_classes(group_counts, "group")
    soft_classes = make_classes(soft_counts, "software")
    classes = {"groups": group_classes, "software": soft_classes}
    print(f"Groups kept (support>={MIN_CLASS_SUPPORT}): {len(group_classes)} "
          f"(of {len(group_counts)} unique)")
    print(f"Software kept: {len(soft_classes)} (of {len(soft_counts)} unique)")

    group_index = {c["name"]: c["index"] for c in group_classes}
    soft_index = {c["name"]: c["index"] for c in soft_classes}

    rows = []
    for i, ex in enumerate(all_examples):
        # stable id: deterministic given fixed split order + snapshot
        row = {"pulse_id": f"pulse_{i:05d}", "split": ex["split"], "text": ex["text"]}
        for c in group_classes:
            row[c["id"]] = 0
        for c in soft_classes:
            row[c["id"]] = 0
        for g in ex["groups"]:
            if g in group_index:
                row[f"group_{group_index[g]:04d}"] = 1
        for s in ex["software"]:
            if s in soft_index:
                row[f"software_{soft_index[s]:04d}"] = 1
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"Rows: {len(df)}  (train/validation/test: "
          f"{(df['split']=='train').sum()}/{(df['split']=='validation').sum()}/{(df['split']=='test').sum()})")
    labeled = df[[c for c in df.columns if c.startswith("group_")]].sum(axis=1)
    print(f"Reports with >=1 group label: {(labeled > 0).sum()} "
          f"(of {len(df)}, {(labeled > 0).sum() / len(df):.0%})")

    df.to_parquet(os.path.join(OUTPUT_DIR, "pulses.parquet"), index=False)
    with open(os.path.join(OUTPUT_DIR, "classes.json"), "w", encoding="utf-8") as fh:
        json.dump(classes, fh, ensure_ascii=False, indent=2)
    print(f"Wrote {OUTPUT_DIR}/pulses.parquet")
    print(f"Wrote {OUTPUT_DIR}/classes.json")

    # Emit the held-out test split as pulses.json for honest evaluation:
    # predict_cyner.py runs on it, honest_eval.py matches by pulse_id.
    test_pulses = [
        {"id": row["pulse_id"], "name": row["text"][:120]}
        for _, row in df[df["split"] == "test"].iterrows()
    ]
    with open(os.path.join(OUTPUT_DIR, "test_pulses.json"), "w", encoding="utf-8") as fh:
        json.dump(test_pulses, fh, ensure_ascii=False, indent=1)
    print(f"Wrote {OUTPUT_DIR}/test_pulses.json  ({len(test_pulses)} held-out pulses)")

    # MITRE-ID mapping report (how many names resolved / ambiguous / missing)
    n_ok = sum(1 for c in group_classes + soft_classes if c["mitre_id"])
    n_missing = sum(1 for c in group_classes + soft_classes if not c["mitre_id"])
    print(f"MITRE resolver: {n_ok} classes got an ID, {n_missing} -> None "
          f"(unmatched or ambiguous)")


if __name__ == "__main__":
    sys.exit(main())
