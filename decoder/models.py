"""
Phenotype prediction engine.

Three families of model, different in kind and kept clearly apart:

1. CALIBRATED ORDINAL MODELS (eyes, hair, skin)
   Latent lightness score = weighted sum of allelic dosages, then a
   cumulative logit (proportional odds) model over ordered categories.
   Relative weights come from published effect sizes; scale and thresholds
   are fitted on the 2504 real 1000 Genomes samples so as to reproduce the
   known prevalences population by population.

2. GENOTYPE RULES (lactose, earwax, alcohol, muscle, taste...)
   Major-effect traits where the genotype determines the phenotype with a
   published penetrance. No learning involved: a documented lookup table,
   which is the right answer when a single gene governs the trait.

3. LEARNED MODELS (ancestry, polygenic height score)
   A scikit-learn classifier trained on the 1000 Genomes with
   cross-validation, plus percentile calibration of the height score.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from .calibration import (EYE_CATEGORIES, HAIR_CATEGORIES,
                          HAIRTEXTURE_CATEGORIES, MC1R_R, MC1R_WEAK,
                          SKIN_CATEGORIES, TANNING_CATEGORIES)

MODELS = Path(__file__).resolve().parent.parent / "models"


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


@dataclass
class Prediction:
    trait: str
    label: str
    categories: list[str]
    probabilities: list[float]
    top: str
    confidence: float
    basis: list[str] = field(default_factory=list)
    n_markers_used: int = 0
    n_markers_total: int = 0
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "trait": self.trait, "label": self.label,
            "categories": self.categories,
            "probabilities": [round(p, 4) for p in self.probabilities],
            "top": self.top, "confidence": round(self.confidence, 4),
            "basis": self.basis, "coverage": f"{self.n_markers_used}/{self.n_markers_total}",
            "note": self.note,
        }


# --------------------------------------------------------------------------
# 1. Ordinal model (proportional odds)
# --------------------------------------------------------------------------

class OrdinalModel:
    """Categories ordered from darkest to lightest.

    P(Y <= k) = sigmoid(theta_k - L),  L = scale * sum(w_i * dosage_i) / sum(|w_i| * 2)
    """

    def __init__(self, weights: dict[str, float], thresholds: list[float],
                 scale: float, categories: list[str]):
        self.weights = weights
        self.thresholds = thresholds
        self.scale = scale
        self.categories = categories      # darkest to lightest

    def latent(self, dosages: dict[str, float]) -> tuple[float, int]:
        num = 0.0
        denom = 0.0
        used = 0
        for rsid, w in self.weights.items():
            d = dosages.get(rsid)
            if d is None:
                continue
            num += w * d
            denom += abs(w) * 2.0
            used += 1
        if denom == 0:
            return 0.0, 0
        # Normalisation: missing SNPs do not bias the score, they only
        # reduce its precision
        return self.scale * (num / denom), used

    def predict(self, dosages: dict[str, float]) -> tuple[list[float], int]:
        L, used = self.latent(dosages)
        cum = [sigmoid(t - L) for t in self.thresholds]
        probs = []
        prev = 0.0
        for c in cum:
            probs.append(max(c - prev, 1e-9))
            prev = c
        probs.append(max(1.0 - prev, 1e-9))
        s = sum(probs)
        return [p / s for p in probs], used


# --------------------------------------------------------------------------
# 2. Red hair — MC1R, recessive inheritance
# --------------------------------------------------------------------------

def red_hair_probability(dosages: dict[str, float]) -> tuple[float, int, list[str]]:
    """The MC1R R variants are recessive: two copies (homozygous or compound
    heterozygous) produce red hair in the large majority of cases. A single
    copy often gives strawberry-blond hair or very pale skin without clearly
    red hair.
    """
    r_count = 0.0
    weak_count = 0.0
    used = 0
    carried: list[str] = []
    for rsid in MC1R_R:
        d = dosages.get(rsid)
        if d is None:
            continue
        used += 1
        r_count += d
        if d > 0:
            carried.append(f"{rsid} ({int(d)} cop{'ies' if d > 1 else 'y'}, R variant)")
    for rsid in MC1R_WEAK:
        d = dosages.get(rsid)
        if d is None:
            continue
        used += 1
        weak_count += d

    # published penetrance, approximated
    if r_count >= 2:
        p = 0.80
    elif r_count >= 1:
        p = 0.12 + 0.05 * min(weak_count, 2)
    else:
        p = 0.01 + 0.015 * min(weak_count, 2)
    return min(p, 0.95), used, carried


# --------------------------------------------------------------------------
# 3. Major-effect traits — documented genotype rules
# --------------------------------------------------------------------------

def _g(dosages: dict[str, float], rsid: str) -> int | None:
    d = dosages.get(rsid)
    return None if d is None else int(round(d))


RULE_TRAITS: dict[str, dict] = {
    "lactase": {
        "label": "Lactose tolerance",
        "rsid": "rs4988235",
        "gene": "MCM6 / LCT",
        "outcomes": {
            2: ("Lactose tolerant", 0.95,
                "Two copies of the lactase-persistence allele."),
            1: ("Lactose tolerant", 0.93,
                "One copy is enough: lactase persistence is dominant."),
            0: ("Likely intolerant in adulthood", 0.80,
                "No copy of the European variant. Note: other persistence "
                "variants exist in East Africa and the Middle East "
                "(rs145946881, rs41380347) and are not on consumer chips — an "
                "'intolerant' result is therefore less reliable outside "
                "European ancestry."),
        },
    },
    "earwax": {
        "label": "Earwax type and body odour",
        "rsid": "rs17822931",
        "gene": "ABCC11",
        "outcomes": {
            2: ("Dry earwax, very little body odour", 0.97,
                "T/T genotype: the ABCC11 transporter is non-functional. Also "
                "associated with greatly reduced axillary secretion."),
            1: ("Wet earwax, typical body odour", 0.95,
                "One functional copy is enough (the C allele is dominant)."),
            0: ("Wet earwax, typical body odour", 0.98,
                "C/C genotype."),
        },
    },
    "alcoholflush": {
        "label": "Facial flushing after alcohol",
        "rsid": "rs671",
        "gene": "ALDH2",
        "outcomes": {
            2: ("Very strong reaction", 0.97,
                "ALDH2*2 homozygous: acetaldehyde is barely broken down at "
                "all. Intense flushing, nausea and tachycardia from a small "
                "amount. Raised oesophageal cancer risk with regular "
                "drinking."),
            1: ("Marked flushing after alcohol", 0.92,
                "ALDH2*2 heterozygous: enzyme activity reduced by about 80%. "
                "The effect is dominant."),
            0: ("No ALDH2-driven flushing", 0.90,
                "Fully functional enzyme."),
        },
    },
    "muscle": {
        "label": "Muscle fibre type (ACTN3)",
        "rsid": "rs1815739",
        "gene": "ACTN3",
        "outcomes": {
            0: ("Power / speed profile", 0.75,
                "C/C: alpha-actinin-3 present in fast-twitch fibres. "
                "Over-represented among elite sprinters."),
            1: ("Mixed profile", 0.70,
                "C/T: one functional copy. The most common profile."),
            2: ("Endurance profile", 0.72,
                "T/T: no alpha-actinin-3 at all — about 18% of Europeans. No "
                "day-to-day deficit; a slight endurance advantage."),
        },
    },
    "caffeine": {
        "label": "Caffeine metabolism",
        "rsid": "rs762551",
        "gene": "CYP1A2",
        "outcomes": {
            2: ("Fast metaboliser", 0.70,
                "A/A: caffeine is cleared quickly, so evening coffee "
                "disturbs sleep less."),
            1: ("Intermediate metaboliser", 0.65, "A/C."),
            0: ("Slow metaboliser", 0.70,
                "C/C: caffeine stays in circulation for a long time."),
        },
    },
    "secretor": {
        "label": "Secretor status (FUT2)",
        "rsid": "rs601338",
        "gene": "FUT2",
        "outcomes": {
            2: ("Non-secretor", 0.95,
                "A/A: no blood-group antigens in saliva or mucosa. Strong "
                "resistance to the most common noroviruses; a distinct gut "
                "microbiome."),
            1: ("Secretor", 0.95, "One functional copy is enough."),
            0: ("Secretor", 0.97, "G/G."),
        },
    },
    "cilantro": {
        "label": "Coriander tastes of soap",
        "rsid": "rs72921001",
        "gene": "OR6A2",
        "outcomes": {
            2: ("Coriander probably tastes of soap", 0.60,
                "Two copies of the C allele at the aldehyde olfactory "
                "receptor. The effect is real but moderate: cultural "
                "familiarity counts at least as much."),
            1: ("Intermediate sensitivity", 0.50, "One copy."),
            0: ("Soapy taste unlikely", 0.65, "No copies."),
        },
    },
    "photicsneeze": {
        "label": "Photic sneeze",
        "rsid": "rs10427255",
        "gene": "—",
        "outcomes": {
            2: ("Photic sneeze reflex likely", 0.60, "Two copies."),
            1: ("Reflex possible", 0.52, "One copy."),
            0: ("Reflex unlikely", 0.62, "No copies."),
        },
    },
    "asparagus": {
        "label": "Asparagus odour detection",
        "rsid": "rs4481887",
        "gene": "OR2M7",
        "outcomes": {
            2: ("Clearly detects the odour", 0.65, "Two copies."),
            1: ("Detects the odour", 0.58, "One copy."),
            0: ("Probably cannot detect the odour", 0.60,
                "Specific anosmia: the molecule is excreted normally, but not "
                "perceived."),
        },
    },
    "chronotype": {
        "label": "Chronotype",
        "rsid": "rs1801260",
        "gene": "CLOCK",
        "outcomes": {
            2: ("Evening type", 0.58,
                "Two copies of the CLOCK 3111C variant: later sleep onset and "
                "an alertness peak shifted towards the evening. The effect is "
                "real but modest — age, morning light and work hours weigh "
                "more."),
            1: ("Slightly evening type", 0.50, "One copy."),
            0: ("Morning or intermediate type", 0.55, "No copies."),
        },
    },
    "pain": {
        "label": "Pain sensitivity",
        "rsid": "rs6746030",
        "gene": "SCN9A",
        "outcomes": {
            2: ("High sensitivity", 0.60,
                "Two copies of the Trp1150 allele of the Nav1.7 sodium "
                "channel, which carries the pain signal. A lower pain "
                "threshold on average."),
            1: ("Slightly above-average sensitivity", 0.55,
                "One copy of Trp1150."),
            0: ("Average sensitivity", 0.60, "The most common genotype."),
        },
    },
    "edar": {
        "label": "EDAR-linked traits",
        "rsid": "rs3827760",
        "gene": "EDAR",
        "outcomes": {
            2: ("Derived form (thick hair, shovel incisors)", 0.85,
                "Two copies of EDAR 370Ala. This single variant governs "
                "several traits at once: markedly thicker and straighter "
                "hair, shovel-shaped upper incisors, more eccrine sweat "
                "glands. It arose ~30,000 years ago in East Asia and carries "
                "one of the strongest selection signatures in the human "
                "genome."),
            1: ("Intermediate form", 0.70,
                "One copy of EDAR 370Ala: partial effect, hair often thicker "
                "than the European average."),
            0: ("Ancestral form", 0.88,
                "The majority genotype outside East Asia and the Americas: "
                "finer hair, flat incisors."),
        },
    },
}


def predict_rule_trait(trait: str, dosages: dict[str, float]) -> Prediction | None:
    spec = RULE_TRAITS[trait]
    g = _g(dosages, spec["rsid"])
    if g is None:
        return None
    label, conf, note = spec["outcomes"][g]
    others = [v[0] for k, v in spec["outcomes"].items() if k != g]
    cats = [label] + [o for o in dict.fromkeys(others) if o != label]
    probs = [conf] + [(1 - conf) / max(len(cats) - 1, 1)] * (len(cats) - 1)
    return Prediction(
        trait=trait, label=spec["label"], categories=cats, probabilities=probs,
        top=label, confidence=conf,
        basis=[f"{spec['rsid']} ({spec['gene']}): {g} copy/copies of the effect allele"],
        n_markers_used=1, n_markers_total=1, note=note,
    )


def predict_bitter_taste(dosages: dict[str, float]) -> Prediction | None:
    """TAS2R38: the number of copies of the PAV haplotype determines
    PTC / PROP sensitivity. The three SNPs are in near-complete linkage
    disequilibrium (verified on the 1000 Genomes: |r| ~ 0.87-0.97)."""
    ds = [dosages.get(r) for r in ("rs713598", "rs1726866", "rs10246939")]
    avail = [d for d in ds if d is not None]
    if not avail:
        return None
    pav = sum(avail) / len(avail)      # mean copies of the PAV haplotype
    if pav >= 1.5:
        label, conf = "Strong taster (PAV/PAV)", 0.85
        note = ("Two copies of the PAV haplotype: the bitterness of broccoli, "
                "Brussels sprouts, black coffee or tonic water is perceived "
                "far more intensely than average.")
    elif pav >= 0.5:
        label, conf = "Medium taster (PAV/AVI)", 0.78
        note = "One copy of PAV: intermediate sensitivity, the most common."
    else:
        label, conf = "Non-taster (AVI/AVI)", 0.82
        note = ("No copy of PAV: phenylthiocarbamide tastes of nothing. "
                "About 25-30% of Europeans.")
    cats = ["Strong taster (PAV/PAV)", "Medium taster (PAV/AVI)", "Non-taster (AVI/AVI)"]
    probs = [(conf if c == label else (1 - conf) / 2) for c in cats]
    return Prediction(
        "bittertaste", "Bitter taste (PTC)", cats, probs, label, conf,
        [f"PAV haplotype: {pav:.1f} of 2 copies "
         f"({len(avail)}/3 TAS2R38 markers read)"],
        len(avail), 3, note,
    )


def predict_abo(dosages: dict[str, float]) -> Prediction | None:
    """ABO blood group, inferred indirectly.

    Each chromosome carries an A, B or O allele. The O allele comes from a
    single-base deletion (rs8176719) that consumer chips type poorly: it
    appears as "DD / DI / II" or "--", often unreadable. We therefore go
    through rs505922, in strong linkage disequilibrium with O (r^2 ~ 0.9 in
    Europeans, less elsewhere), and rs8176746 to separate B from A.

    This is an inference, not blood typing. Never use it for a transfusion:
    only a serological test counts.
    """
    o = dosages.get("rs505922")
    b = dosages.get("rs8176746")
    if o is None and b is None:
        return None

    n_o = int(round(o)) if o is not None else 0
    n_b = int(round(b)) if b is not None else 0
    n_a = max(0, 2 - n_o - n_b)
    inconsistent = (n_o + n_b) > 2

    if n_b and n_a:
        group = "AB"
    elif n_b:
        group = "B"
    elif n_a:
        group = "A"
    else:
        group = "O"

    conf = 0.72
    if o is None or b is None:
        conf = 0.50
    if inconsistent:
        conf = 0.40

    cats = ["O", "A", "B", "AB"]
    probs = [(conf if c == group else (1 - conf) / 3) for c in cats]
    basis = []
    if o is not None:
        basis.append(f"rs505922 (ABO): {n_o} copy/copies of the O-tagging allele")
    if b is not None:
        basis.append(f"rs8176746 (ABO): {n_b} copy/copies of the B allele")

    note = ("Indirect inference from linkage-disequilibrium proxies, not "
            "blood typing. Verified on the 1000 Genomes: the resulting group "
            "frequencies match well in Europe (error 0.02) and East Asia "
            "(0.05), but poorly in sub-Saharan Africa (0.16) — linkage "
            "disequilibrium is weaker there, the haplotypes being older and "
            "more recombined. If your ancestry is African, this result is "
            "worth little. Never use it for a transfusion.")
    if inconsistent:
        note = ("The two markers give an inconsistent allele count — linkage "
                "disequilibrium is not perfect. Unreliable result. " + note)

    return Prediction("abo", "ABO blood group", cats, probs, group, conf,
                      basis, sum(x is not None for x in (o, b)), 2, note)


def predict_eyebrow(dosages: dict[str, float]) -> Prediction | None:
    """Eyebrow thickness — PAX3 and FOXL2. Weak effects, little replicated
    outside large cohorts; read as a tendency only."""
    pax = dosages.get("rs2219783")
    fox = dosages.get("rs1041549")
    if pax is None and fox is None:
        return None
    used = sum(x is not None for x in (pax, fox))
    score = 0.0
    if pax is not None:
        score += 0.6 * (pax / 2)
    if fox is not None:
        score += 0.4 * (fox / 2)
    score /= (0.6 if pax is not None else 0) + (0.4 if fox is not None else 0)
    p = min(0.85, max(0.15, sigmoid(3.0 * (score - 0.55))))
    cats = ["Fuller eyebrows", "Thinner eyebrows"]
    return Prediction("eyebrow", "Eyebrows", cats, [p, 1 - p],
                      cats[0] if p > 0.5 else cats[1], max(p, 1 - p),
                      [f"PAX3 / FOXL2 score: {score:.2f}"], used, 2,
                      "Weak signal: these loci show up in very large "
                      "cohorts, but explain only a small part of individual "
                      "variation.")


def predict_baldness(dosages: dict[str, float], sex: str | None) -> Prediction | None:
    """Androgenetic alopecia. The AR/EDA2R locus is on the X chromosome: a
    man has only one copy of it, inherited from his mother."""
    d = dosages.get("rs6152")
    if d is None:
        return None
    extra = [dosages.get(r) for r in ("rs1160312", "rs2497938")]
    extra_d = [e for e in extra if e is not None]
    risk = d / 2
    if extra_d:
        risk = 0.7 * risk + 0.3 * (sum(extra_d) / (2 * len(extra_d)))

    if sex == "female":
        return Prediction(
            "baldness", "Male-pattern baldness",
            ["Low risk (female profile)"], [1.0],
            "Low risk (female profile)", 0.70,
            [f"rs6152 (AR/EDA2R): dosage {d:g}"], 1, 3,
            "Male-pattern baldness depends on androgen exposure. In women "
            "this locus is far less predictive.",
        )

    if risk >= 0.75:
        label, conf = "High risk", 0.62
    elif risk >= 0.35:
        label, conf = "Intermediate risk", 0.52
    else:
        label, conf = "Low risk", 0.60
    cats = ["Low risk", "Intermediate risk", "High risk"]
    probs = [(conf if c == label else (1 - conf) / 2) for c in cats]
    return Prediction(
        "baldness", "Male-pattern baldness", cats, probs, label, conf,
        [f"rs6152 (AR/EDA2R, X chromosome): dosage {d:g}"],
        1 + len(extra_d), 3,
        "The AR/EDA2R locus is the strongest known signal, but baldness is "
        "highly polygenic: this marker explains only part of the risk. Being "
        "on the X chromosome, it is inherited from the mother — hence the "
        "folk advice to 'look at your maternal grandfather', which is "
        "partly true.",
    )


# --------------------------------------------------------------------------
# 4. Orchestrator
# --------------------------------------------------------------------------

class Decoder:
    def __init__(self, params: dict):
        self.params = params
        self.eye = OrdinalModel(
            params["eye"]["weights"], params["eye"]["thresholds"],
            params["eye"]["scale"], ["brown", "intermediate", "blue"])
        self.hair = OrdinalModel(
            params["hair"]["weights"], params["hair"]["thresholds"],
            params["hair"]["scale"], ["black", "brown", "blond"])
        self.skin = OrdinalModel(
            params["skin"]["weights"], params["skin"]["thresholds"],
            params["skin"]["scale"],
            ["very dark", "dark", "intermediate", "pale", "very pale"])
        # The latent score increases with tanning ability, so the
        # lowest-scoring category is "always burns" — the natural order
        self.tanning = OrdinalModel(
            params["tanning"]["weights"], params["tanning"]["thresholds"],
            params["tanning"]["scale"], list(TANNING_CATEGORIES))
        self.hairtexture = OrdinalModel(
            params["hairtexture"]["weights"], params["hairtexture"]["thresholds"],
            params["hairtexture"]["scale"], list(HAIRTEXTURE_CATEGORIES))

    @classmethod
    def load(cls, path: Path | None = None) -> "Decoder":
        p = path or (MODELS / "model.json")
        return cls(json.loads(p.read_text()))

    # -- pigmentation ------------------------------------------------------

    def predict_eye(self, dosages: dict[str, float]) -> Prediction | None:
        probs, used = self.eye.predict(dosages)
        if used == 0:
            return None
        order = ["blue", "intermediate", "brown"]
        p = {c: probs[i] for i, c in enumerate(self.eye.categories)}
        vals = [p[c] for c in order]
        top = order[max(range(3), key=lambda i: vals[i])]
        herc2 = dosages.get("rs12913832")
        basis = []
        if herc2 is not None:
            g = {2: "G/G", 1: "A/G", 0: "A/A"}[int(round(herc2))]
            basis.append(f"rs12913832 (HERC2): {g} — dominant marker, "
                         f"~75% of blue/brown variance")
        return Prediction("eye", "Eye colour", list(EYE_CATEGORIES), vals,
                          top, max(vals), basis, used, len(self.eye.weights))

    def predict_hair(self, dosages: dict[str, float]) -> Prediction | None:
        p_red, n_red, red_basis = red_hair_probability(dosages)
        probs, used = self.hair.predict(dosages)
        if used == 0 and n_red == 0:
            return None
        shade = {c: probs[i] * (1 - p_red) for i, c in enumerate(self.hair.categories)}
        order = ["blond", "brown", "black", "red"]
        vals = [shade.get("blond", 0), shade.get("brown", 0),
                shade.get("black", 0), p_red]
        s = sum(vals) or 1.0
        vals = [v / s for v in vals]
        top = order[max(range(4), key=lambda i: vals[i])]
        basis = red_basis or ["No MC1R R variant detected"]
        return Prediction("hair", "Hair colour", order, vals, top,
                          max(vals), basis, used + n_red,
                          len(self.hair.weights) + len(MC1R_R))

    def predict_skin(self, dosages: dict[str, float]) -> Prediction | None:
        probs, used = self.skin.predict(dosages)
        if used == 0:
            return None
        order = list(SKIN_CATEGORIES)
        p = {c: probs[i] for i, c in enumerate(self.skin.categories)}
        vals = [p[c] for c in order]
        top = order[max(range(len(order)), key=lambda i: vals[i])]
        basis = []
        for rsid, name in (("rs1426654", "SLC24A5"), ("rs16891982", "SLC45A2")):
            d = dosages.get(rsid)
            if d is not None:
                basis.append(f"{rsid} ({name}): {int(d)} copy/copies of the light allele")
        return Prediction("skin", "Skin tone", order, vals, top, max(vals),
                          basis, used, len(self.skin.weights))

    def predict_tanning(self, dosages: dict[str, float]) -> Prediction | None:
        """Sun response. For a European this is the most predictable
        pigmentation trait: SLC24A5 and SLC45A2 are near fixed, but MC1R,
        IRF4, BNC2 and ASIP remain strongly polymorphic."""
        probs, used = self.tanning.predict(dosages)
        if used == 0:
            return None
        order = list(TANNING_CATEGORIES)
        p = {c: probs[i] for i, c in enumerate(self.tanning.categories)}
        vals = [p[c] for c in order]
        top = order[max(range(len(order)), key=lambda i: vals[i])]
        basis = []
        r = sum(dosages.get(x, 0) or 0 for x in MC1R_R)
        if r:
            basis.append(f"{int(r)} MC1R R variant(s) — skin that reddens "
                         f"without browning")
        for rsid, gene in (("rs12203592", "IRF4"), ("rs12350739", "BNC2")):
            d = dosages.get(rsid)
            if d is not None:
                basis.append(f"{rsid} ({gene}): {int(d)} copy/copies")
        return Prediction("tanning", "Sun response", order, vals, top,
                          max(vals), basis, used, len(self.tanning.weights),
                          "Sun response keeps far more genetic variance "
                          "within Europe than skin tone itself. Sun "
                          "behaviour remains the primary risk factor, "
                          "whatever the genotype.")

    def predict_hairtexture(self, dosages: dict[str, float]) -> Prediction | None:
        probs, used = self.hairtexture.predict(dosages)
        if used == 0:
            return None
        order = list(HAIRTEXTURE_CATEGORIES)
        p = {c: probs[i] for i, c in enumerate(self.hairtexture.categories)}
        vals = [p[c] for c in order]
        top = order[max(range(len(order)), key=lambda i: vals[i])]
        basis = []
        e = dosages.get("rs3827760")
        if e is not None:
            basis.append(f"rs3827760 (EDAR): {int(e)} copy/copies — the East "
                         f"Asian route to thick, straight hair")
        t = dosages.get("rs11803731")
        if t is not None:
            basis.append(f"rs11803731 (TCHH): {int(t)} copy/copies — the "
                         f"European route to straight hair")
        return Prediction("hairtexture", "Hair texture", order, vals,
                          top, max(vals), basis, used,
                          len(self.hairtexture.weights),
                          "Two different genes lead to straight hair "
                          "depending on ancestry: EDAR in East Asia, TCHH in "
                          "Europe. The model reads the two routes separately.")

    def predict_freckles(self, dosages: dict[str, float]) -> Prediction | None:
        w = {"rs12203592": 1.0, "rs1015362": 0.5, "rs4911414": 0.5,
             "rs1042602": 0.4, "rs10756819": 0.3}
        num = denom = 0.0
        used = 0
        for rsid, wt in w.items():
            d = dosages.get(rsid)
            if d is None:
                continue
            num += wt * d
            denom += wt * 2
            used += 1
        r_count = sum(dosages.get(r, 0) or 0 for r in MC1R_R)
        if used == 0 and r_count == 0:
            return None
        score = (num / denom if denom else 0.5) + 0.25 * min(r_count, 2)
        p = min(0.95, max(0.03, sigmoid(4.2 * (score - 0.62))))
        cats = ["Freckles likely", "Few or no freckles"]
        vals = [p, 1 - p]
        return Prediction("freckles", "Freckles", cats, vals,
                          cats[0] if p > 0.5 else cats[1], max(p, 1 - p),
                          [f"IRF4/ASIP/MC1R score: {score:.2f}"], used, len(w),
                          "Heavily dependent on sun exposure during childhood.")

    # -- height ------------------------------------------------------------

    def predict_height(self, dosages: dict[str, float]) -> Prediction | None:
        hp = self.params.get("height")
        if not hp:
            return None
        num = denom = 0.0
        used = 0
        for rsid, w in hp["weights"].items():
            d = dosages.get(rsid)
            if d is None:
                continue
            num += w * d
            denom += abs(w) * 2
            used += 1
        if used == 0:
            return None
        score = num / denom
        pct = _percentile(score, hp["distribution"])
        if pct >= 80:
            label = "Tends above average"
        elif pct <= 20:
            label = "Tends below average"
        else:
            label = "Close to average"
        cats = ["Tends below average", "Close to average",
                "Tends above average"]
        vals = [0.0, 0.0, 0.0]
        vals[cats.index(label)] = 0.55
        rest = (1 - 0.55) / 2
        vals = [v if v else rest for v in vals]
        return Prediction(
            "height", "Height (polygenic score)", cats, vals, label, 0.35,
            [f"polygenic score: {pct:.0f}th percentile of the 1000 Genomes "
             f"({used} markers)"],
            used, len(hp["weights"]),
            "WARNING: the 6 markers used explain only about 2% of height "
            "variance. Real height polygenic scores use hundreds of "
            "thousands of variants and reach ~40%. Read this as a very weak "
            "tendency, not a prediction.")

    # -- everything ---------------------------------------------------------

    def predict_all(self, dosages: dict[str, float],
                    sex: str | None = None) -> list[Prediction]:
        out: list[Prediction] = []
        for fn in (self.predict_eye, self.predict_hair, self.predict_hairtexture,
                   self.predict_skin, self.predict_tanning,
                   self.predict_freckles):
            p = fn(dosages)
            if p:
                out.append(p)
        for fn2 in (predict_baldness,):
            p = fn2(dosages, sex)
            if p:
                out.append(p)
        for trait in RULE_TRAITS:
            p = predict_rule_trait(trait, dosages)
            if p:
                out.append(p)
        for fn3 in (predict_bitter_taste, predict_abo, predict_eyebrow):
            p = fn3(dosages)
            if p:
                out.append(p)
        p = self.predict_height(dosages)
        if p:
            out.append(p)
        return out


def _percentile(value: float, sorted_dist: list[float]) -> float:
    n = len(sorted_dist)
    if n == 0:
        return 50.0
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_dist[mid] < value:
            lo = mid + 1
        else:
            hi = mid
    return 100.0 * lo / n
