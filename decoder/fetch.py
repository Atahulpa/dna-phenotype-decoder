"""
Downloading the real public data.

Sources (all open, no registration):
  * Ensembl REST (EMBL-EBI)  — individual genotypes from the 1000 Genomes
                               Project phase 3, per-population allele
                               frequencies, reference positions and alleles.
  * 1000 Genomes FTP (EBI)   — sample -> population -> super-population panel.

The 1000 Genomes Project is the public reference in population genomics:
2504 sequenced individuals, 26 populations, 5 super-populations, data in the
public domain.

Output: data/genotypes.csv (individuals x SNP matrix, dosage 0/1/2),
        data/samples.csv, data/variants.json, data/frequencies.json
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from .panel import all_markers

ENSEMBL = "https://rest.ensembl.org"
PANEL_URL = ("https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/"
             "integrated_call_samples_v3.20130502.ALL.panel")

DATA = Path(__file__).resolve().parent.parent / "data"
CACHE = DATA / "cache"

HEADERS = {"Content-Type": "application/json",
           "User-Agent": "dna-phenotype-research-client/1.0"}


def _get(url: str, params: dict | None = None, tries: int = 6) -> dict:
    """GET that respects the Ensembl rate limit (15 req/s), with backoff."""
    for attempt in range(tries):
        r = requests.get(url, params=params, headers=HEADERS, timeout=120)
        if r.status_code == 429:
            wait = float(r.headers.get("Retry-After", 2 ** attempt))
            time.sleep(wait + 0.5)
            continue
        if r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"failed after {tries} attempts: {url}")


def fetch_samples() -> pd.DataFrame:
    """1000 Genomes panel: sample -> population -> super-population."""
    DATA.mkdir(parents=True, exist_ok=True)
    out = DATA / "samples.csv"
    if out.exists():
        return pd.read_csv(out)
    r = requests.get(PANEL_URL, timeout=120)
    r.raise_for_status()
    rows = []
    for line in r.text.strip().splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 3 and parts[0]:
            rows.append({"sample": parts[0], "pop": parts[1],
                         "super_pop": parts[2],
                         "sex": parts[3] if len(parts) > 3 else ""})
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"  panel: {len(df)} individuals, {df['pop'].nunique()} populations, "
          f"{df['super_pop'].nunique()} super-populations")
    return df


def fetch_variant(rsid: str) -> dict | None:
    """Individual genotypes plus per-population frequencies for one SNP."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cached = CACHE / f"{rsid}.json"
    if cached.exists():
        try:
            return json.loads(cached.read_text())
        except json.JSONDecodeError:
            cached.unlink()

    try:
        d = _get(f"{ENSEMBL}/variation/human/{rsid}",
                 {"genotypes": 1, "pops": 1, "content-type": "application/json"})
    except Exception as exc:                                  # noqa: BLE001
        print(f"  ! {rsid} : {exc}", file=sys.stderr)
        return None

    # position and alleles on the reference assembly
    loc = {}
    for m in d.get("mappings", []):
        if m.get("assembly_name") == "GRCh38" and "_" not in str(m.get("seq_region_name", "")):
            loc = {"chrom": m["seq_region_name"], "pos38": m["start"],
                   "alleles": m.get("allele_string", ""),
                   "strand": m.get("strand", 1)}
            break

    genos = {}
    for g in d.get("genotypes", []):
        s = g.get("sample", "")
        if s.startswith("1000GENOMES:phase_3:"):
            genos[s.split(":")[-1]] = g.get("genotype", "")

    freqs = {}
    for p in d.get("populations", []):
        name = p.get("population", "")
        if name.startswith("1000GENOMES:phase_3:"):
            freqs.setdefault(name.split(":")[-1], {})[p["allele"]] = p["frequency"]

    rec = {"rsid": rsid, "location": loc, "genotypes": genos,
           "frequencies": freqs, "minor_allele": d.get("minor_allele"),
           "maf": d.get("MAF"), "synonyms": d.get("synonyms", [])[:5]}
    cached.write_text(json.dumps(rec))
    return rec


def to_dosage(genotype: str, effect: str, other: str) -> float | None:
    """Convert 'G|A' into a count of effect-allele copies (0/1/2)."""
    if not genotype:
        return None
    alleles = genotype.replace("|", "/").split("/")
    alleles = [a for a in alleles if a and a != "."]
    if not alleles:
        return None
    valid = {effect, other}
    if not set(alleles) <= valid:
        return None            # tri-allelic or flipped strand: dropped here
    n = sum(1 for a in alleles if a == effect)
    return float(n * 2 / len(alleles))   # handles hemizygosity (male chrX)


def build_matrix() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    samples = fetch_samples()
    markers = all_markers()
    print(f"\nDownloading {len(markers)} SNPs from Ensembl REST...")

    records: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for rec in pool.map(lambda m: fetch_variant(m.rsid), markers):
            if rec:
                records[rec["rsid"]] = rec
                n = len(rec["genotypes"])
                print(f"  OK {rec['rsid']:<14} {n:>4} genotypes  "
                      f"{len(rec['frequencies']):>2} populations")

    # individuals x SNP dosage matrix
    index = samples["sample"].tolist()
    cols: dict[str, list] = {}
    variants: dict[str, dict] = {}
    freqs: dict[str, dict] = {}

    for m in markers:
        rec = records.get(m.rsid)
        if not rec:
            continue
        g = rec["genotypes"]
        col = [to_dosage(g.get(s, ""), m.effect_allele, m.other_allele) for s in index]
        call_rate = sum(v is not None for v in col) / len(col)
        if call_rate < 0.5:
            # The annotated effect allele does not match the Ensembl
            # strand: try the complementary strand before giving up.
            comp = {"A": "T", "T": "A", "C": "G", "G": "C"}
            ce, co = comp.get(m.effect_allele), comp.get(m.other_allele)
            if ce and co:
                alt = [to_dosage(g.get(s, ""), ce, co) for s in index]
                if sum(v is not None for v in alt) / len(alt) > call_rate:
                    print(f"  ~ {m.rsid}: flipped strand, alleles complemented "
                          f"({m.effect_allele}/{m.other_allele} -> {ce}/{co})")
                    col, call_rate = alt, sum(v is not None for v in alt) / len(alt)
        if call_rate < 0.5:
            print(f"  FAIL {m.rsid}: call rate {call_rate:.0%}, SNP dropped")
            continue

        cols[m.rsid] = col
        variants[m.rsid] = {
            "gene": m.gene, "traits": list(m.traits),
            "effect_allele": m.effect_allele, "other_allele": m.other_allele,
            "confidence": m.confidence, "note": m.note,
            "location": rec["location"], "maf": rec["maf"],
            "call_rate_1000g": round(call_rate, 4),
        }
        freqs[m.rsid] = rec["frequencies"]

    df = pd.DataFrame(cols, index=index)
    df.index.name = "sample"

    # ------------------------------------------------------------------
    # Quality control: is the effect allele the right way round?
    # Compare the frequency observed in 1000 Genomes Europeans with the
    # frequency expected from the literature. A large gap signals a flipped
    # allele — the classic trap of palindromic SNPs (A/T, C/G), whose strand
    # cannot be inferred from the alleles alone.
    # ------------------------------------------------------------------
    eur = samples.set_index("sample")["super_pop"].reindex(df.index) == "EUR"
    problems = []
    for m in markers:
        if m.rsid not in df.columns or m.expect_eur is None:
            continue
        obs = df.loc[eur.values, m.rsid].mean() / 2
        variants[m.rsid]["eur_freq_observed"] = round(float(obs), 4)
        variants[m.rsid]["eur_freq_expected"] = m.expect_eur
        # a flipped allele gives approximately 1 - expected frequency
        if abs(obs - m.expect_eur) > abs((1 - obs) - m.expect_eur) and \
                abs(obs - m.expect_eur) > 0.15:
            problems.append((m.rsid, obs, m.expect_eur))

    if problems:
        print("\nWARNING - ALLELES LIKELY FLIPPED:")
        for rsid, obs, exp in problems:
            print(f"   {rsid}: EUR observed {obs:.1%}, expected {exp:.1%} "
                  f"-> fix effect_allele/other_allele in panel.py")
    else:
        checked = sum(1 for m in markers if m.expect_eur is not None)
        print(f"\nOK  Orientation check: {checked} sensitive SNPs verified, "
              f"all consistent with the literature")

    df.to_csv(DATA / "genotypes.csv")
    (DATA / "variants.json").write_text(json.dumps(variants, indent=2))
    (DATA / "frequencies.json").write_text(json.dumps(freqs, indent=2))

    print(f"\nMatrix: {df.shape[0]} individuals x {df.shape[1]} SNPs")
    print(f"Completeness: {df.notna().mean().mean():.2%}")
    print(f"→ {DATA/'genotypes.csv'}")


if __name__ == "__main__":
    build_matrix()
