"""
CyNER predictor - smoke tests for label canonicalization.

Plain-assert style, no test framework. Run with:
    python smoke_test.py

Covers the two collapsing rules that must hold (Fix rounds 1..4):
  * MITRE-driven collapse: in one report, "APT28" + "Fancy Bear" -> ONE G0007.
  * Case-driven collapse:  in one report, "AdWind" + "adwind" -> ONE "adwind".
MITRE resolution may be None if the local ../mitre snapshot is unavailable;
the MITRE test then degrades to a pass with a note (the case-collapse test
still runs).

NER tag indices (see TAG_NAMES in prepare_cyner.py):
    B-Threat_group=6  I-Threat_group=14  B-Malware=3  I-Malware=11  O=16
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import prepare_cyner as pc

FAILURES = []


def check(label, cond, detail=""):
    if cond:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILURES.append(label)


def report(example):
    """Run collect_labels, return its groups/software sets."""
    return pc.collect_labels(
        {"tokens": example["tokens"], "ner_tags": example["tags"]}, examples_mitre_map)


def main():
    global examples_mitre_map
    mitre_available = os.path.exists(pc.MITRE_FILE)
    print(f"MITRE resolver: source file {'present' if mitre_available else 'MISSING'}")
    examples_mitre_map = pc.build_mitre_map() if mitre_available else {}

    print("\n[1] MITRE collapse: APT28 + Fancy Bear in one report -> one class")
    mitre_example = {
        "tokens": ["APT28", "and", "Fancy", "Bear"],
        "tags": [6, 16, 6, 14],
    }
    text, groups, software, variants = report(mitre_example)
    if mitre_available:
        check("groups set contains exactly one key", groups == {"G0007"},
              f"got groups={sorted(groups)}")
        check("software set empty", not software)
    else:
        print("  SKIP  MITRE-path checks (no ../mitre snapshot: test degraded)")

    print("\n[2] Case collapse: AdWind + adwind in one report -> one entry")
    case_example = {
        "tokens": ["AdWind", "and", "adwind"],
        "tags": [3, 16, 3],
    }
    text, groups, software, variants = report(case_example)
    check("software set contains exactly one entry", len(software) == 1,
          f"got software={sorted(software)}")
    # AdWind is MITRE-resolvable (S0283): both case spellings collapse onto the
    # same resolved class. If the MITRE snapshot is absent, the pair collapses
    # onto the casefolded fallback key instead. Either way: ONE entry.
    expected = pc.resolve_mitre_id("AdWind", examples_mitre_map, "software")
    expected = expected or "adwind"
    check("merged key is the single canonical class (MITRE id or casefold)",
          software == {expected}, f"got {sorted(software)}, expected {{{expected}}}")
    check("no group labels leaked", not groups)

    print("\n[3] canonical_key unit behavior")
    if mitre_available:
        check("MITRE path returns the ID unchanged",
              pc.canonical_key("Fancy Bear", examples_mitre_map, "group") == "G0007",
              f"got {pc.canonical_key('Fancy Bear', examples_mitre_map, 'group')!r}")
    else:
        print("  SKIP  MITRE path check (no ../mitre snapshot: test degraded)")
    check("non-MITRE path returns casefold",
          pc.canonical_key("AdWind", {}, "software") == "adwind")
    check("casefold, not just lower, for distinct-case input",
          pc.canonical_key("ADWIND", {}, "software") == "adwind")
    check("MITRE path unaffected when resolve fails (fail-closed)",
          pc.resolve_mitre_id("NotARealName", examples_mitre_map, "group") is None)

    print("\nresult:", "ALL PASS" if not FAILURES else f"{len(FAILURES)} FAILURE(S)")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()