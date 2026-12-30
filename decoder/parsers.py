"""
Reading consumer raw-DNA files.

Formats recognised: 23andMe, AncestryDNA, MyHeritage, FamilyTreeDNA,
LivingDNA, tellmeGen, and VCF.

An important technical point — the strand
-----------------------------------------
Chips do not all report genotypes on the same DNA strand. rs4988235
(lactose), for instance, comes out as A/G on 23andMe while the Ensembl
reference is G/A on the plus strand; other SNPs come out complemented (C/T
instead of G/A). A decoder that ignores this simply inverts its predictions.

The correction applied here: for every SNP the expected alleles are known
from Ensembl. If the observed alleles are not in that set, the complementary
strand is tried. Palindromic SNPs (A/T, C/G) are flagged, because the strand
cannot be settled from the alleles alone.
"""

from __future__ import annotations

import csv
import gzip
import io
import re
from dataclasses import dataclass
from pathlib import Path

COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C",
              "-": "-", "I": "I", "D": "D", "0": "0"}

NOCALL = {"--", "00", "", "NN", "..", "DD", "II"}


@dataclass
class RawGenome:
    """Raw genotypes indexed by rsid, e.g. {'rs12913832': 'AG'}."""
    genotypes: dict[str, str]
    source: str
    build: str
    n_total: int

    def get(self, rsid: str) -> str | None:
        g = self.genotypes.get(rsid)
        if g and g not in NOCALL:
            return g
        return None


def _open_text(path: str | Path) -> io.TextIOBase:
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", encoding="utf-8", errors="replace")
    return open(p, "r", encoding="utf-8", errors="replace")


def detect_format(head: str) -> str:
    h = head.lower()
    if "##fileformat=vcf" in h:
        return "vcf"
    if "23andme" in h:
        return "23andme"
    if "ancestrydna" in h or re.search(r"rsid\s+chromosome\s+position\s+allele1\s+allele2", h):
        return "ancestrydna"
    if "myheritage" in h:
        return "myheritage"
    if "familytreedna" in h or "ftdna" in h:
        return "ftdna"
    if "livingdna" in h or "living dna" in h:
        return "livingdna"
    if "tellmegen" in h:
        return "tellmegen"
    if h.lstrip().startswith("rsid,"):
        return "csv-generic"
    if h.lstrip().startswith("rsid\t") or re.match(r"^\s*rs\d+\t", h):
        return "tsv-generic"
    return "unknown"


def detect_build(head: str) -> str:
    h = head.lower()
    if "grch38" in h or "build 38" in h or "hg38" in h:
        return "GRCh38"
    if "grch37" in h or "build 37" in h or "hg19" in h:
        return "GRCh37"
    return "GRCh37"          # the default for consumer chips


def parse(path: str | Path) -> RawGenome:
    with _open_text(path) as fh:
        text = fh.read()
    return parse_text(text)


def parse_text(text: str) -> RawGenome:
    head = "\n".join(text.splitlines()[:60])
    fmt = detect_format(head)
    build = detect_build(head)

    if fmt == "vcf":
        return _parse_vcf(text, build)

    genotypes: dict[str, str] = {}
    n = 0
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "//")):
            continue
        # separator: tab, otherwise comma
        parts = line.split("\t") if "\t" in line else next(csv.reader([line]))
        parts = [p.strip().strip('"') for p in parts]
        if len(parts) < 4 or not parts[0].lower().startswith("rs"):
            continue
        rsid = parts[0]
        if len(parts) >= 5 and len(parts[3]) == 1 and len(parts[4]) == 1:
            geno = parts[3] + parts[4]          # AncestryDNA: two columns
        else:
            geno = parts[3]                      # 23andMe / MyHeritage
        geno = geno.upper()
        n += 1
        if geno not in NOCALL:
            genotypes[rsid] = geno

    return RawGenome(genotypes, fmt, build, n)


def _parse_vcf(text: str, build: str) -> RawGenome:
    genotypes: dict[str, str] = {}
    n = 0
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        f = line.split("\t")
        if len(f) < 10:
            continue
        rsid, ref, alt, fmt_col, sample = f[2], f[3], f[4], f[8], f[9]
        if not rsid.startswith("rs"):
            continue
        n += 1
        keys = fmt_col.split(":")
        if "GT" not in keys:
            continue
        gt = sample.split(":")[keys.index("GT")].replace("|", "/")
        alts = alt.split(",")
        coded = []
        ok = True
        for a in gt.split("/"):
            if a == "0":
                coded.append(ref)
            elif a.isdigit() and int(a) <= len(alts):
                coded.append(alts[int(a) - 1])
            else:
                ok = False
        if ok and coded and all(len(c) == 1 for c in coded):
            genotypes[rsid] = "".join(coded)
    return RawGenome(genotypes, "vcf", build, n)


# --------------------------------------------------------------------------
# Genotype -> dosage conversion, with strand resolution
# --------------------------------------------------------------------------

@dataclass
class Call:
    rsid: str
    genotype: str          # as read from the file
    dosage: float | None   # copies of the effect allele (0/1/2)
    flipped: bool          # strand complemented to match the reference
    ambiguous: bool        # palindromic SNP: strand undeterminable
    status: str            # ok | missing | mismatch


def call_dosage(raw: RawGenome, rsid: str, effect: str, other: str) -> Call:
    geno = raw.get(rsid)
    if geno is None:
        return Call(rsid, "", None, False, False, "missing")

    alleles = [c for c in geno if c in "ACGT"]
    if not alleles:
        return Call(rsid, geno, None, False, False, "missing")

    expected = {effect, other}
    ambiguous = expected in ({"A", "T"}, {"C", "G"})

    if set(alleles) <= expected:
        n = sum(1 for a in alleles if a == effect)
        return Call(rsid, geno, n * 2 / len(alleles), False, ambiguous, "ok")

    # opposite strand?
    flipped_alleles = [COMPLEMENT[a] for a in alleles]
    if set(flipped_alleles) <= expected:
        n = sum(1 for a in flipped_alleles if a == effect)
        return Call(rsid, geno, n * 2 / len(alleles), True, ambiguous, "ok")

    return Call(rsid, geno, None, False, ambiguous, "mismatch")


def call_panel(raw: RawGenome, variants: dict[str, dict]) -> dict[str, Call]:
    """variants = the contents of data/variants.json."""
    return {
        rsid: call_dosage(raw, rsid, v["effect_allele"], v["other_allele"])
        for rsid, v in variants.items()
    }


def coverage(calls: dict[str, Call]) -> dict[str, float | int]:
    tot = len(calls)
    ok = sum(1 for c in calls.values() if c.status == "ok")
    return {
        "total": tot,
        "called": ok,
        "missing": sum(1 for c in calls.values() if c.status == "missing"),
        "mismatch": sum(1 for c in calls.values() if c.status == "mismatch"),
        "flipped": sum(1 for c in calls.values() if c.flipped),
        "rate": ok / tot if tot else 0.0,
    }
