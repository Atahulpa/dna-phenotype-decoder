"""
Suite de validation.

Eight checks, from the most fundamental to the finest:

1. Allele frequencies     — do the per-population frequencies match known
                            population genetics?
2. Strand orientation     — are the effect alleles the right way round?
3. File round-trip        — does writing a genome in 23andMe format and
                            reading it back give exactly the same dosages?
4. Strand robustness      — does a file with half its SNPs written on the
                            opposite strand give the same result?
5. Calibration            — do the predicted prevalences match the published
                            ones, population by population?
6. HERC2 conditionals     — does the eye model recover the published
                            probabilities for rs12913832?
7. Python / JS parity     — do the two implementations give rigorously the
                            same probabilities?
8. ABO blood group        — does the inferred group reproduce known group
                            frequencies?

    python -m decoder.validate
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration import HERC2_EYE_CONDITIONAL, targets_for
from .make_testfile import load_cache, write_file
from .models import Decoder
from .parsers import call_panel, parse
from .predict import infer_ancestry

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
WEB = ROOT / "web"

OK, KO, WARN = "✓", "✗", "~"

# Frequencies expected from the literature: (SNP, population, approximate
# effect-allele frequency, tolerance).
FREQ_EXPECTATIONS = [
    ("rs1426654", "EUR", 1.00, 0.06, "SLC24A5 — light-skin allele, fixed in Europe"),
    ("rs1426654", "AFR", 0.07, 0.08, "quasi absent en Afrique subsaharienne"),
    ("rs16891982", "EUR", 0.94, 0.08, "SLC45A2 Phe374 — near fixed in Europe"),
    ("rs16891982", "EAS", 0.01, 0.05, "absent en Asie de l'Est"),
    ("rs12913832", "EUR", 0.64, 0.10, "HERC2 — the blue-eye allele"),
    ("rs12913832", "EAS", 0.00, 0.03, "absent en Asie de l'Est"),
    ("rs1800414", "EAS", 0.60, 0.15, "OCA2 — East Asian light skin"),
    ("rs1800414", "EUR", 0.00, 0.03, "absent en Europe"),
    ("rs4988235", "EUR", 0.51, 0.10, "lactase persistence"),
    ("rs4988235", "EAS", 0.00, 0.03, "absente en Asie de l'Est"),
    ("rs17822931", "EAS", 0.78, 0.15, "ABCC11 — dry earwax"),
    ("rs17822931", "AFR", 0.01, 0.05, "wet earwax in Africa"),
    ("rs671", "EAS", 0.17, 0.10, "ALDH2*2 — alcohol flush"),
    ("rs671", "EUR", 0.00, 0.02, "absent en Europe"),
    ("rs2814778", "AFR", 0.96, 0.08, "Duffy-null, near fixed in Africa"),
    ("rs2814778", "EUR", 0.00, 0.03, "absent en Europe"),
    ("rs1815739", "AFR", 0.12, 0.08, "ACTN3 — null allele rare in Africa"),
    ("rs3827760", "EAS", 0.87, 0.10, "EDAR — thick hair, shovel incisors"),
    ("rs3827760", "AFR", 0.00, 0.03, "EDAR — absent outside Asia/Americas"),
    ("rs3827760", "EUR", 0.01, 0.04, "EDAR — absent en Europe"),
    ("rs11803731", "EUR", 0.23, 0.08, "TCHH — straight hair, European route"),
    ("rs11803731", "EAS", 0.00, 0.03, "TCHH — absent en Asie de l'Est"),
    ("rs12350739", "EUR", 0.57, 0.10, "BNC2 — teint, polymorphe en Europe"),
    ("rs12350739", "AFR", 0.02, 0.05, "BNC2 — quasi absent en Afrique"),
    ("rs6058017", "AFR", 0.79, 0.10, "ASIP — assombrissement, africain"),
    ("rs505922", "EUR", 0.63, 0.10, "ABO — the O-tagging allele"),
    ("rs8176746", "EUR", 0.08, 0.06, "ABO — B allele, rare in Europe"),
    ("rs8176746", "EAS", 0.19, 0.08, "ABO — B allele, commoner in Asia"),
]


def check_abo(g: pd.DataFrame, s: pd.DataFrame) -> tuple[int, int]:
    """The blood group is inferred from two proxy markers. Two independent
    checks: the per-population group frequencies must come close to the known
    values, and the O-tagging allele must be negatively correlated with the B
    allele — O and B cannot be carried on the same chromosome."""
    hdr(8, "Inferred ABO blood group (proxy markers)")
    if "rs505922" not in g.columns or "rs8176746" not in g.columns:
        print(f"  {WARN} ABO markers absent")
        return 0, 0

    passed = total = 0
    r = float(g[["rs505922", "rs8176746"]].corr().iloc[0, 1])
    ok = r < 0
    passed += ok
    total += 1
    print(f"  {OK if ok else KO} correlation O x B = {r:+.3f} "
          f"(must be negative: mutually exclusive alleles on one chromosome)")

    # Expected group frequencies. AFR is flagged as a known limitation:
    # rs505922 is only a proxy for the O allele, and the linkage
    # disequilibrium that makes it usable is markedly weaker in African
    # populations — older haplotypes, therefore more recombined. This is not
    # an implementation defect but a limit of the method. The check measures
    # and reports it rather than relaxing it: a widened threshold that let
    # the row pass would hide precisely what needs to be known.
    expected = {"EUR": ({"O": 0.43, "A": 0.42, "B": 0.11, "AB": 0.04}, True),
                "EAS": ({"O": 0.35, "A": 0.28, "B": 0.26, "AB": 0.11}, True),
                "AFR": ({"O": 0.50, "A": 0.27, "B": 0.19, "AB": 0.04}, False)}
    for pop, (exp, enforced) in expected.items():
        mask = (s["super_pop"] == pop).to_numpy()
        counts = {"O": 0, "A": 0, "B": 0, "AB": 0}
        for sample in g.index[mask]:
            n_o = int(round(g.loc[sample, "rs505922"]))
            n_b = int(round(g.loc[sample, "rs8176746"]))
            n_a = max(0, 2 - n_o - n_b)
            counts["AB" if (n_b and n_a) else "B" if n_b
                   else "A" if n_a else "O"] += 1
        n = sum(counts.values()) or 1
        obs = {k: v / n for k, v in counts.items()}
        err = sum(abs(obs[k] - exp[k]) for k in exp) / 2
        ok = err <= 0.10
        row = ("  ".join(f"{k} {obs[k]:4.0%}/{exp[k]:.0%}"
                         for k in ("O", "A", "B", "AB")) + f"   error {err:.3f}")
        if enforced:
            passed += ok
            total += 1
            print(f"  {OK if ok else KO} {pop} : {row}")
        else:
            print(f"  {WARN} {pop}: {row}  <- known limitation, not counted: "
                  f"the proxy marker\n       loses its value outside Europe and "
                  f"Asia. Shown to be read, not to be ignored.")
    return passed, total


def hdr(n: int, title: str) -> None:
    print(f"\n\033[1m{n}. {title}\033[0m")
    print("─" * 70)


def check_frequencies(g: pd.DataFrame, s: pd.DataFrame) -> tuple[int, int]:
    hdr(1, "Allele frequencies by population")
    passed = 0
    for rsid, pop, exp, tol, desc in FREQ_EXPECTATIONS:
        if rsid not in g.columns:
            print(f"  {KO} {rsid:<12} not in the panel")
            continue
        mask = (s["super_pop"] == pop).to_numpy()
        obs = float(g.loc[mask, rsid].mean()) / 2
        ok = abs(obs - exp) <= tol
        passed += ok
        print(f"  {OK if ok else KO} {rsid:<12} {pop}  observed {obs:6.1%}  "
              f"expected {exp:5.0%} +/-{tol:.0%}   {desc}")
    return passed, len(FREQ_EXPECTATIONS)


def check_strand(variants: dict) -> tuple[int, int]:
    hdr(2, "Effect-allele orientation (palindromic SNPs included)")
    checked = [(r, v) for r, v in variants.items() if "eur_freq_expected" in v]
    passed = 0
    for rsid, v in checked:
        obs, exp = v["eur_freq_observed"], v["eur_freq_expected"]
        inverted = abs(obs - exp) > abs((1 - obs) - exp) and abs(obs - exp) > 0.15
        passed += not inverted
        amb = {v["effect_allele"], v["other_allele"]} in ({"A", "T"}, {"C", "G"})
        print(f"  {KO if inverted else OK} {rsid:<12} "
              f"{v['effect_allele']}/{v['other_allele']}"
              f"{' palindromic' if amb else '            '}  "
              f"EUR observed {obs:6.1%}  expected {exp:6.1%}")
    return passed, len(checked)


def check_roundtrip(g: pd.DataFrame, s: pd.DataFrame, variants: dict) -> tuple[int, int]:
    hdr(3, "Round-trip: matrix -> 23andMe file -> dosages")
    cache = load_cache()
    if not cache:
        print(f"  {KO} data/cache/ is empty — run `python -m decoder.fetch` "
              f"first.\n       This check writes real genotypes out to a "
              f"23andMe file and reads them\n       back, so it needs the "
              f"Ensembl payloads, not just the dosage matrix.")
        return 0, 1
    tmp = Path(tempfile.mkdtemp())
    passed = total = 0
    try:
        for sample in ["HG00096", "NA18486", "NA18939", "HG01565"]:
            if sample not in g.index:
                continue
            row = s.loc[sample]
            f = tmp / f"{sample}.txt"
            write_file(sample, row["pop"], row["super_pop"], f, cache)
            calls = call_panel(parse(f), variants)
            diffs = []
            for rsid in variants:
                a = g.loc[sample, rsid]
                b = calls[rsid].dosage
                if pd.isna(a) and b is None:
                    continue
                if b is None or abs(float(a) - b) > 1e-9:
                    diffs.append(rsid)
            total += 1
            passed += not diffs
            print(f"  {OK if not diffs else KO} {sample} ({row['pop']}) : "
                  f"{len(variants)} markers"
                  + (f" — differences: {', '.join(diffs[:5])}" if diffs else " identical"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return passed, total


def check_strand_robustness(g: pd.DataFrame, s: pd.DataFrame,
                            variants: dict, decoder: Decoder) -> tuple[int, int]:
    hdr(4, "Robustness: file with SNPs written on the opposite strand")
    palindromic = {r for r, v in variants.items()
                   if {v["effect_allele"], v["other_allele"]} in
                   ({"A", "T"}, {"C", "G"})}
    print(f"  {len(palindromic)} palindromic SNPs excluded from flipping — "
          f"{', '.join(sorted(palindromic))}")
    print("  (flipping them is undetectable by construction: the complemented "
          "alleles\n   belong to the same set. Only population frequency "
          "settles them,\n   which is what check 2 does.)")
    cache = load_cache()
    if not cache:
        print(f"  {KO} data/cache/ is empty — run `python -m decoder.fetch` "
              f"first.")
        return 0, 1
    tmp = Path(tempfile.mkdtemp())
    passed = total = 0
    try:
        for sample in ["HG00096", "NA18486", "NA18939"]:
            if sample not in g.index:
                continue
            row = s.loc[sample]
            clean, flipped = tmp / "c.txt", tmp / "f.txt"
            write_file(sample, row["pop"], row["super_pop"], clean, cache)
            write_file(sample, row["pop"], row["super_pop"], flipped, cache,
                       flip_fraction=1.0, seed=11, skip_flip=palindromic)

            out = []
            for f in (clean, flipped):
                calls = call_panel(parse(f), variants)
                dos = {r: c.dosage for r, c in calls.items() if c.dosage is not None}
                out.append(([p.probabilities for p in decoder.predict_all(dos)],
                            sum(1 for c in calls.values() if c.flipped)))
            (pa, _), (pb, nflip) = out
            same = len(pa) == len(pb) and all(
                np.allclose(x, y, atol=1e-12) for x, y in zip(pa, pb))
            # A check that passes without doing any work is not a check:
            # with an empty cache the written files hold no SNPs, nothing is
            # flipped, and comparing two empty prediction sets would "pass".
            # Require that strands were actually flipped and traits predicted.
            did_work = nflip > 0 and len(pa) > 0
            ok = same and did_work
            total += 1
            passed += ok
            detail = (f"{nflip} flipped strands all recovered, predictions "
                      f"{'identical' if same else 'DIFFERENT'}")
            if not did_work:
                detail = (f"VACUOUS — {nflip} strands flipped, {len(pa)} traits "
                          f"predicted. Nothing was actually tested.")
            print(f"  {OK if ok else KO} {sample} ({row['pop']}) : {detail}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return passed, total


def check_calibration(metrics: dict) -> tuple[int, int]:
    hdr(5, "Calibration: predicted vs published prevalences")
    passed = total = 0
    for trait, label, limit in (("eye", "eyes", 0.10),
                                ("hair", "hair colour", 0.10),
                                ("hairtexture", "hair texture", 0.12),
                                ("skin", "skin", 0.12),
                                ("tanning", "sun response", 0.12)):
        if trait not in metrics:
            continue
        d = metrics[trait]["mean_total_variation_distance"]
        ok = d <= limit
        passed += ok
        total += 1
        worst = sorted(metrics[trait]["per_population"].items(),
                       key=lambda kv: -kv[1]["total_variation_distance"])[:3]
        print(f"  {OK if ok else KO} {label:<13} mean error {d:.3f} "
              f"(limit {limit:.2f}) — worst populations: "
              + ", ".join(f"{p} {v['total_variation_distance']:.2f}" for p, v in worst))
    return passed, total


def check_herc2(g: pd.DataFrame, s: pd.DataFrame, decoder: Decoder) -> tuple[int, int]:
    hdr(6, "Published rs12913832 conditionals in Europeans")
    eur = (s["super_pop"] == "EUR").to_numpy()
    passed = total = 0
    print(f"  {'genotype':<10}{'blue':>18}{'intermediate':>18}{'brown':>16}")
    for dose, (b, i, br) in sorted(HERC2_EYE_CONDITIONAL.items(), reverse=True):
        mask = eur & (g["rs12913832"].round() == dose).to_numpy()
        if mask.sum() < 15:
            continue
        preds = []
        for sample in g.index[mask]:
            dos = {r: float(v) for r, v in g.loc[sample].items() if pd.notna(v)}
            p = decoder.predict_eye(dos)
            if p:
                preds.append(p.probabilities)
        if not preds:
            continue
        m = np.mean(preds, axis=0)
        tgt = (b, i, br)
        err = float(np.abs(m - np.array(tgt)).sum() / 2)
        ok = err <= 0.12
        passed += ok
        total += 1
        geno = {2: "G/G", 1: "A/G", 0: "A/A"}[dose]
        print(f"  {OK if ok else KO} {geno:<8}"
              + "".join(f"{m[k]:7.1%} / {tgt[k]:<6.0%}" .rjust(18)
                        for k in range(3))
              + f"   n={mask.sum()}  error {err:.3f}")
    return passed, total


JS_RUNNER = r"""
import { readFileSync } from 'node:fs';
import { analyse, parseDNA } from './decoder.js';
const B = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const parsed = parseDNA(readFileSync(process.argv[3], 'utf8'));
const sex = process.argv[4] === 'null' ? null : process.argv[4];
const a = analyse(parsed.genotypes, { title: 't', format: parsed.format,
  build: parsed.build, total: parsed.total, sex }, B);
console.log(JSON.stringify({
  called: a.called, flipped: a.flipped, mismatch: a.mismatch,
  ancestry: a.ancestry,
  predictions: a.predictions.map(p => ({
    trait: p.trait, categories: p.categories, probabilities: p.probabilities,
    top: p.top })),
}));
"""


def check_parity(variants: dict, decoder: Decoder, model: dict) -> tuple[int, int]:
    hdr(7, "Python <-> JavaScript parity (the browser must agree)")
    node = shutil.which("node")
    if not node:
        print(f"  {WARN} Node.js not found — check skipped")
        return 0, 0
    if not (WEB / "model.json").exists():
        print(f"  {WARN} web/model.json missing — run decoder.export_web")
        return 0, 0

    runner = WEB / "_parity_runner.mjs"
    runner.write_text(JS_RUNNER)
    cache = load_cache()
    samples = pd.read_csv(DATA / "samples.csv").set_index("sample")
    tmp = Path(tempfile.mkdtemp())
    passed = total = 0
    try:
        cases = [("HG00096", None), ("NA18486", "male"), ("NA18939", "female"),
                 ("HG01565", "male"), ("NA20845", None)]
        for sample, sex in cases:
            if sample not in samples.index:
                continue
            row = samples.loc[sample]
            f = tmp / f"{sample}.txt"
            write_file(sample, row["pop"], row["super_pop"], f, cache,
                       flip_fraction=0.3, missing_fraction=0.1, seed=3)

            calls = call_panel(parse(f), variants)
            dos = {r: c.dosage for r, c in calls.items() if c.dosage is not None}
            py_preds = decoder.predict_all(dos, sex)
            py_anc = infer_ancestry(dos, model)

            res = subprocess.run(
                [node, str(runner.name), "model.json", str(f), str(sex)],
                cwd=WEB, capture_output=True, text=True, timeout=60)
            if res.returncode != 0:
                print(f"  {KO} {sample}: Node failed — "
                      f"{res.stderr.strip().splitlines()[-1] if res.stderr else '?'}")
                total += 1
                continue
            js = json.loads(res.stdout)

            problems = []
            if js["called"] != len(dos):
                problems.append(f"markers read {js['called']} != {len(dos)}")
            if len(js["predictions"]) != len(py_preds):
                problems.append(f"{len(js['predictions'])} traits != {len(py_preds)}")
            else:
                for jp, pp in zip(js["predictions"], py_preds):
                    if jp["trait"] != pp.trait:
                        problems.append(f"order: {jp['trait']} != {pp.trait}")
                    elif not np.allclose(jp["probabilities"], pp.probabilities,
                                         atol=1e-9):
                        d = max(abs(a - b) for a, b in
                                zip(jp["probabilities"], pp.probabilities))
                        problems.append(f"{pp.trait} error {d:.2e}")
            for (jg, pg) in zip(js["ancestry"], py_anc):
                if jg["group"] != pg[0] or abs(jg["p"] - pg[1]) > 1e-9:
                    problems.append(f"ancestry {jg['group']}")
                    break

            total += 1
            passed += not problems
            print(f"  {OK if not problems else KO} {sample} ({row['pop']}) : "
                  f"{len(py_preds)} traits, {len(dos)} markers"
                  + (f" — {'; '.join(problems[:3])}" if problems
                     else " — probabilities identical to within 1e-9"))
    finally:
        runner.unlink(missing_ok=True)
        shutil.rmtree(tmp, ignore_errors=True)
    return passed, total


def main() -> int:
    g = pd.read_csv(DATA / "genotypes.csv", index_col=0)
    s = pd.read_csv(DATA / "samples.csv").set_index("sample").reindex(g.index)
    variants = json.loads((DATA / "variants.json").read_text())
    model = json.loads((MODELS / "model.json").read_text())
    metrics = json.loads((MODELS / "metrics.json").read_text())
    decoder = Decoder(model)

    print("\033[1mDNA DECODER VALIDATION\033[0m")
    print(f"{g.shape[0]} genomes · {g.shape[1]} markers · "
          f"{s['pop'].nunique()} populations")

    results = [
        ("Allele frequencies", *check_frequencies(g, s)),
        ("Strand orientation", *check_strand(variants)),
        ("File round-trip", *check_roundtrip(g, s, variants)),
        ("Strand robustness", *check_strand_robustness(g, s, variants, decoder)),
        ("Calibration", *check_calibration(metrics)),
        ("HERC2 conditionals", *check_herc2(g, s, decoder)),
        ("Python/JS parity", *check_parity(variants, decoder, model)),
        ("ABO blood group", *check_abo(g, s)),
    ]

    print("\n" + "═" * 70)
    print("\033[1mSUMMARY\033[0m")
    print("═" * 70)
    tp = tt = 0
    for name, p, t in results:
        tp += p
        tt += t
        mark = OK if t and p == t else (WARN if t == 0 else KO)
        print(f"  {mark} {name:<26} {p}/{t}")
    print("═" * 70)
    print(f"  {tp}/{tt} checks passed "
          f"({tp/tt:.0%})" if tt else "  no checks run")
    print(f"  Ancestry accuracy (cross-validated): "
          f"{metrics['ancestry']['super_pop']['cv_accuracy_mean']:.1%}")
    print()
    return 0 if tp == tt else 1


if __name__ == "__main__":
    sys.exit(main())
