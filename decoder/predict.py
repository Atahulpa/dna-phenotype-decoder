"""
Prediction from a raw DNA file.

    python -m decoder.predict my_dna.txt
    python -m decoder.predict my_dna.txt --json
    python -m decoder.predict my_dna.txt --sex male
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from .models import MODELS, Decoder
from .parsers import call_panel, coverage, parse

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

BAR = "█"
DIM = "░"


def infer_ancestry(dosages: dict[str, float], model: dict) -> list[tuple[str, float]]:
    """Apply the trained logistic classifier (weights exported as JSON)."""
    a = model.get("ancestry")
    if not a:
        return []
    snps, mean, scale = a["snps"], a["mean"], a["scale"]
    x = []
    for i, rs in enumerate(snps):
        d = dosages.get(rs)
        # a missing SNP is replaced by the 1000 Genomes mean, which makes
        # it neutral once centred
        v = mean[i] if d is None else d
        x.append((v - mean[i]) / (scale[i] or 1.0))
    logits = [sum(c * xi for c, xi in zip(row, x)) + b
              for row, b in zip(a["coef"], a["intercept"])]
    m = max(logits)
    exp = [math.exp(v - m) for v in logits]
    tot = sum(exp)
    pairs = list(zip(a["classes"], [e / tot for e in exp]))
    return sorted(pairs, key=lambda kv: -kv[1])


SUPERPOP_LABELS = {
    "AFR": "Sub-Saharan Africa", "EUR": "Europe", "EAS": "East Asia",
    "SAS": "South Asia", "AMR": "Americas (admixed ancestry)",
}


def bar(p: float, width: int = 28) -> str:
    n = int(round(p * width))
    return BAR * n + DIM * (width - n)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="decoder.predict",
        description="Predict physical traits from a raw DNA file "
                    "(23andMe, AncestryDNA, MyHeritage, VCF...).")
    ap.add_argument("file", help="raw DNA file (.txt, .csv, .vcf, .gz)")
    ap.add_argument("--sex", choices=["male", "female"], default=None,
                    help="refines the baldness prediction")
    ap.add_argument("--json", action="store_true", help="JSON output")
    args = ap.parse_args(argv)

    if not (MODELS / "model.json").exists():
        print("Model missing. Run this first:\n"
              "  python -m decoder.fetch && python -m decoder.train",
              file=sys.stderr)
        return 1

    variants = json.loads((DATA / "variants.json").read_text())
    model = json.loads((MODELS / "model.json").read_text())
    decoder = Decoder(model)

    raw = parse(args.file)
    calls = call_panel(raw, variants)
    cov = coverage(calls)
    dosages = {rs: c.dosage for rs, c in calls.items() if c.dosage is not None}

    preds = decoder.predict_all(dosages, args.sex)
    ancestry = infer_ancestry(dosages, model)

    if args.json:
        print(json.dumps({
            "file": {"format": raw.source, "build": raw.build,
                     "variants_in_file": raw.n_total},
            "panel_coverage": cov,
            "ancestry": [{"group": k, "label": SUPERPOP_LABELS.get(k, k),
                          "probability": round(v, 4)} for k, v in ancestry],
            "predictions": [p.as_dict() for p in preds],
        }, ensure_ascii=False, indent=2))
        return 0

    print()
    print("═" * 64)
    print("  DNA DECODER — physical traits")
    print("═" * 64)
    print(f"  File       : {Path(args.file).name}")
    print(f"  Format     : {raw.source}  ({raw.n_total:,} variants, {raw.build})")
    print(f"  Panel read : {cov['called']}/{cov['total']} markers "
          f"({cov['rate']:.0%})")
    if cov["flipped"]:
        print(f"  Strand     : {cov['flipped']} SNPs complemented automatically")
    if cov["mismatch"]:
        print(f"  Dropped    : {cov['mismatch']} SNPs (incompatible alleles)")

    if ancestry:
        print("\n" + "─" * 64)
        print("  ANCESTRY  (supervised model, cross-validated)")
        print("─" * 64)
        for grp, p in ancestry[:3]:
            if p < 0.01:
                continue
            print(f"  {SUPERPOP_LABELS.get(grp, grp):<30} {bar(p)} {p:5.1%}")

    print("\n" + "─" * 64)
    print("  PREDICTED TRAITS")
    print("─" * 64)
    for p in preds:
        print(f"\n  {p.label}")
        print(f"  → {p.top}")
        for cat, prob in sorted(zip(p.categories, p.probabilities),
                               key=lambda kv: -kv[1]):
            if prob < 0.005:
                continue
            print(f"      {cat:<34} {bar(prob, 20)} {prob:5.1%}")
        for b in p.basis:
            print(f"      · {b}")
        if p.note:
            wrapped = _wrap(p.note, 58)
            for i, line in enumerate(wrapped):
                print(f"      {'! ' if i == 0 else '  '}{line}")

    print("\n" + "═" * 64)
    print("  These predictions are probabilistic. The most reliable rest on")
    print("  major-effect genes (earwax, lactose, alcohol, blue eyes).")
    print("  The rest are tendencies. See README.md for the limits.")
    print("═" * 64 + "\n")
    return 0


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


if __name__ == "__main__":
    sys.exit(main())
