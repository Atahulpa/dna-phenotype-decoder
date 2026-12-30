"""
Export the trained model for the web application.

The app runs entirely in the browser: the DNA file is never sent anywhere.
Everything it needs — weights, thresholds, interpretation text, example
genomes — must therefore be present as
de fichiers statiques.

A single source of truth: the text and the rules come from models.py and
panel.py, never copied by hand into the HTML.

    python -m decoder.export_web
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .calibration import MC1R_R, MC1R_WEAK
from .models import RULE_TRAITS
from .panel import TRAIT_LABELS, all_markers

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
WEB = ROOT / "web"

# Real 1000 Genomes samples offered as examples in the application.
# Public, consented, anonymised data.
EXAMPLES = [
    ("FIN", "Finland", "Northern Europe"),
    ("GBR", "Great Britain", "Western Europe"),
    ("TSI", "Tuscany, Italy", "Southern Europe"),
    ("YRI", "Yoruba, Nigeria", "West Africa"),
    ("JPT", "Japan", "East Asia"),
    ("GIH", "Gujarat, India", "South Asia"),
    ("PEL", "Lima, Peru", "Americas"),
]


def representative(pop: str, samples: pd.DataFrame, model: dict) -> pd.Series | None:
    """Pick the individual most representative of their population rather
    than the
    first one that comes along: the one whose pigmentation scores are
    closest to
    one closest to their group's median. Taking the first of the list
    sometimes yields an extreme case — the first Finn in the dataset happens
    to sit in the 1st percentile for hair lightness, which would make a
    misleading example."""
    import numpy as np

    g = pd.read_csv(DATA / "genotypes.csv", index_col=0)
    ids = samples.loc[samples["pop"] == pop, "sample"]
    ids = [i for i in ids if i in g.index]
    if not ids:
        return None
    z = np.zeros(len(ids))
    for trait in ("eye", "hair", "skin", "tanning"):
        w = model[trait]["weights"]
        snps = [r for r in w if r in g.columns]
        wv = np.array([w[r] for r in snps])
        denom = np.abs(wv).sum() * 2 or 1.0
        L = (g.loc[ids, snps].to_numpy() @ wv) / denom
        z += np.abs(L - np.median(L)) / (L.std() or 1.0)
    return samples.set_index("sample").loc[ids[int(np.argmin(z))]].rename(
        ids[int(np.argmin(z))])


def build_examples(variants: dict, model: dict) -> list[dict]:
    samples = pd.read_csv(DATA / "samples.csv")
    cache = DATA / "cache"
    out = []
    for pop, place, region in EXAMPLES:
        row = representative(pop, samples, model)
        if row is None:
            continue
        row = row.copy()
        row["sample"] = row.name
        genos: dict[str, str] = {}
        for rsid in variants:
            f = cache / f"{rsid}.json"
            if not f.exists():
                continue
            gt = json.loads(f.read_text())["genotypes"].get(row["sample"])
            if not gt:
                continue
            alleles = [a for a in gt.replace("|", "/").split("/") if a in "ACGT"]
            if alleles:
                genos[rsid] = "".join(sorted(alleles)) if len(alleles) > 1 \
                    else alleles[0]
        out.append({"id": row["sample"], "pop": pop, "place": place,
                    "region": region, "sex": row["sex"], "genotypes": genos})
    return out


def main() -> None:
    WEB.mkdir(parents=True, exist_ok=True)
    variants = json.loads((DATA / "variants.json").read_text())
    model = json.loads((MODELS / "model.json").read_text())
    metrics = json.loads((MODELS / "metrics.json").read_text())

    # The full model, slimmed down: the height-score distribution is
    # downsampled to 101 percentiles; no need to ship 2504 values.
    dist = model["height"]["distribution"]
    model["height"]["distribution"] = [
        dist[min(int(round(i / 100 * (len(dist) - 1))), len(dist) - 1)]
        for i in range(101)
    ]

    bundle = {
        "model": model,
        "variants": variants,
        "ruleTraits": RULE_TRAITS,
        "traitLabels": TRAIT_LABELS,
        "mc1r": {"strong": MC1R_R, "weak": MC1R_WEAK},
        "markerNotes": {m.rsid: {"gene": m.gene, "confidence": m.confidence,
                                 "note": m.note, "traits": list(m.traits)}
                        for m in all_markers()},
        "metrics": {
            "ancestry_cv_accuracy": metrics["ancestry"]["super_pop"]["cv_accuracy_mean"],
            "ancestry_cv_std": metrics["ancestry"]["super_pop"]["cv_accuracy_std"],
            "ancestry_pop_cv_accuracy": metrics["ancestry"]["pop"]["cv_accuracy_mean"],
            "confusion": metrics["ancestry"]["super_pop"]["confusion"],
            "calibration": {t: metrics[t]["mean_total_variation_distance"]
                            for t in ("eye", "hair", "skin", "tanning",
                                      "hairtexture")},
            "n_samples": model["n_training_samples"],
            "n_markers": model["n_markers"],
        },
        "examples": build_examples(variants, model),
    }

    (WEB / "model.json").write_text(json.dumps(bundle, ensure_ascii=False,
                                               separators=(",", ":")))
    size = (WEB / "model.json").stat().st_size
    print(f"-> {WEB/'model.json'}  ({size/1024:.0f} kB)")
    print(f"   {len(variants)} markers, {len(bundle['examples'])} example "
          f"genomes, {len(RULE_TRAITS)} rule-based traits")


if __name__ == "__main__":
    main()
