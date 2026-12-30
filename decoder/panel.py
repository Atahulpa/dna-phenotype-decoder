"""
Genetic marker panel — physical traits.

Every SNP is documented with its gene, its position (GRCh37/hg19, the build
used by 23andMe / AncestryDNA / MyHeritage), the effect allele and the
supporting literature.

CONFIDENCE TIERS
----------------
A : major effect, near-deterministic, replicated across many studies
    (strong-effect or near-monogenic genes).
B : well-characterised polygenic signal — the SNP genuinely matters but is
    not sufficient on its own; the model combines several markers.
C : real but modest effect, to be read as a tendency.

No disease-risk marker is included: this project covers physical and
physiological traits only.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Marker:
    rsid: str
    gene: str
    chrom: str
    pos37: int
    traits: tuple[str, ...]
    effect_allele: str
    other_allele: str
    confidence: str
    note: str = ""
    expect_eur: float | None = None
    """Expected frequency of the effect allele in Europeans (1000G EUR), from
    the literature. Used as an automatic quality control: if the observed
    frequency departs sharply from it, the effect allele is flipped.
    Indispensable for palindromic SNPs (A/T, C/G), whose strand cannot be
    inferred from the alleles alone."""

    @property
    def ambiguous_strand(self) -> bool:
        """A/T and C/G are palindromic: the strand cannot be inferred from the
        alleles alone. These SNPs need a frequency-based check."""
        pair = {self.effect_allele, self.other_allele}
        return pair in ({"A", "T"}, {"C", "G"})


# --------------------------------------------------------------------------
# PIGMENTATION — eyes, hair, skin
# --------------------------------------------------------------------------

PIGMENTATION: list[Marker] = [
    Marker("rs12913832", "HERC2", "15", 28365618, ("eye", "hair", "skin"), "G", "A", "A",
           "OCA2 regulator. The dominant eye-colour marker: on its own it "
           "explains ~75% of blue/brown variance in Europe. "
           "G/G -> light eyes, A/A -> dark eyes."),
    Marker("rs1800407", "OCA2", "15", 28230318, ("eye",), "T", "C", "B",
           "OCA2 p.Arg419Gln. Shifts blue eyes towards green/hazel."),
    Marker("rs12896399", "SLC24A4", "14", 92773663, ("eye", "hair"), "T", "G", "B",
           "The T allele is associated with lighter eyes and hair."),
    Marker("rs16891982", "SLC45A2", "5", 33951693, ("eye", "hair", "skin"), "G", "C", "A",
           "p.Leu374Phe. The G allele (=Phe374) drives depigmentation; near "
           "fixed in Europe, rare elsewhere. Strong effect on skin. "
           "Palindromic SNP: orientation settled by EUR frequency.", 0.94),
    Marker("rs1393350", "TYR", "11", 89011046, ("eye", "hair", "skin"), "A", "G", "C",
           "Tyrosinase, the rate-limiting enzyme of melanin synthesis."),
    Marker("rs12203592", "IRF4", "6", 396321, ("eye", "hair", "skin", "freckles"), "T", "C", "B",
           "T allele: lighter hair, freckles, sun sensitivity."),
    Marker("rs1426654", "SLC24A5", "15", 48426484, ("skin",), "A", "G", "A",
           "p.Ala111Thr. One of the strongest selection signals in the human "
           "genome: explains 25-40% of the Europe/Africa pigmentation "
           "difference. A = light skin, ~100% in Europe."),
    Marker("rs1042602", "TYR", "11", 88911696, ("skin", "hair", "freckles"), "A", "C", "B",
           "p.Ser192Tyr. The A allele is associated with light skin and ephelides."),
    Marker("rs2402130", "SLC24A4", "14", 92801203, ("hair",), "G", "A", "C"),
    Marker("rs12821256", "KITLG", "12", 89328335, ("hair",), "C", "T", "B",
           "The C allele is strongly associated with blond hair in northern Europe."),
    Marker("rs4959270", "EXOC2", "6", 457748, ("hair",), "A", "C", "C"),
    Marker("rs683", "TYRP1", "9", 12709305, ("hair",), "C", "A", "C"),
    Marker("rs2378249", "ASIP/PIGU", "20", 33218090, ("hair", "skin"), "G", "A", "C"),
    Marker("rs6119471", "ASIP", "20", 33219027, ("skin",), "G", "C", "B",
           "The G allele is associated with markedly darker skin; almost "
           "specific to sub-Saharan Africa.", 0.001),
    Marker("rs1545397", "OCA2", "15", 28260053, ("skin",), "A", "T", "C"),
    Marker("rs10756819", "BNC2", "9", 16858084, ("skin", "freckles"), "A", "G", "C"),
    Marker("rs28777", "SLC45A2", "5", 33958959, ("hair", "skin"), "A", "C", "B"),
    Marker("rs2814778", "ACKR1/DARC", "1", 159174683, ("ancestry",), "C", "T", "A",
           "Duffy-null. Near fixed in sub-Saharan Africa, absent elsewhere: a "
           "highly informative ancestry marker."),

    # ----------------------------------------------------------------
    # East Asian depigmentation — CONVERGENT evolution
    # ----------------------------------------------------------------
    # A crucial point, and the classic trap for pigmentation models: light
    # skin in East Asians does NOT run through the same genes as in
    # Europeans. rs1426654 (SLC24A5) and rs16891982 (SLC45A2), near fixed in
    # Europe, carry the "dark" allele in East Asia. A model built only on
    # European alleles therefore classifies East Asians as dark-skinned —
    # an error observed here before these markers were added.
    Marker("rs1800414", "OCA2", "15", 28197037, ("skin",), "G", "A", "A",
           "p.His615Arg — light-skin allele almost specific to East Asia "
           "(~60% in China/Japan, absent in Europe and Africa). The key "
           "marker of convergent East Asian depigmentation."),
    Marker("rs17128291", "SLC24A4", "14", 92801203, ("skin",), "G", "A", "B"),
    Marker("rs6059655", "RALY/ASIP", "20", 32665748, ("skin", "hair"), "A", "G", "B"),
    Marker("rs12441727", "SLC24A5", "15", 48413169, ("skin",), "A", "G", "B"),
    Marker("rs1126809", "TYR", "11", 89017961, ("skin", "freckles"), "A", "G", "B",
           "p.Arg402Gln — temperature-sensitive hypomorph of tyrosinase, "
           "polymorphic in Europe."),
    Marker("rs1129038", "HERC2", "15", 28356859, ("eye", "skin"), "C", "T", "B",
           "In near-complete linkage disequilibrium with rs12913832."),
    Marker("rs1667394", "HERC2", "15", 28530182, ("hair", "skin"), "T", "C", "B"),
    Marker("rs1470608", "OCA2", "15", 28235773, ("skin",), "T", "G", "C"),
    Marker("rs2238289", "HERC2", "15", 28335820, ("skin", "hair"), "C", "T", "C"),
    Marker("rs3114908", "ANKRD11", "16", 89755903, ("skin",), "T", "C", "C"),
    Marker("rs3212355", "MC1R", "16", 89985753, ("skin", "hair"), "T", "C", "C"),
    Marker("rs6497292", "HERC2", "15", 28187772, ("skin", "eye"), "G", "A", "C"),
    Marker("rs8051733", "DEF8/MC1R", "16", 90024206, ("skin",), "G", "A", "C"),

    # ----------------------------------------------------------------
    # Residual skin-tone variance WITHIN Europe
    # ----------------------------------------------------------------
    # SLC24A5 and SLC45A2 are near fixed in Europeans: they separate Europe
    # from the rest of the world very well, but explain almost nothing
    # between a Finn and a Sicilian. The markers below, by contrast, are
    # strongly polymorphic in Europe — that is where what little genetic
    # variance remains can still be read.
    Marker("rs12350739", "BNC2", "9", 16804167, ("skin", "tanning", "freckles"),
           "A", "G", "B",
           "56% in Europe against 2% in Africa: one of the few pigmentation "
           "markers genuinely polymorphic within Europe.",
           0.57),
    Marker("rs2153271", "BNC2", "9", 16864521, ("skin", "tanning", "freckles"),
           "T", "C", "B",
           "58% in Europe. Associated with light skin and ephelides.", 0.58),
    Marker("rs1800404", "OCA2", "15", 28029020, ("skin", "tanning"), "T", "C", "B",
           "79% in Europe against 13% in Africa.", 0.79),
    Marker("rs10831496", "GRM5/TYR", "11", 88271520, ("skin", "tanning"),
           "A", "G", "C", "Regulatory region upstream of TYR.", 0.69),
    Marker("rs6058017", "ASIP", "20", 34269840, ("skin", "tanning"), "G", "A", "B",
           "79% in Africa against 10% in Europe: a darkening allele.",
           0.10),
    Marker("rs4911442", "ASIP", "20", 34116397, ("skin", "tanning"), "G", "A", "C",
           "ASIP region, associated with sun response.", 0.087),
    Marker("rs7568369", "", "2", 25997409, ("tanning", "skin"), "T", "G", "C",
           "Associated with tanning ability.", 0.37),
    Marker("rs35264875", "TPCN2", "11", 68838970, ("hair",), "T", "A", "B",
           "p.Gly734Glu. 20% in Europe, associated with blond hair.", 0.20),
]

# --------------------------------------------------------------------------
# HAIR TEXTURE
# --------------------------------------------------------------------------
# Another case of convergent evolution: straight hair in Europeans and in
# East Asians does not come from the same genes. EDAR explains the thick,
# straight hair of East Asia, TCHH that of Europe.
HAIR_TEXTURE: list[Marker] = [
    Marker("rs3827760", "EDAR", "2", 108897145,
           ("hairtexture", "edar"), "G", "A", "A",
           "p.Val370Ala. 87% in East Asia, ~1% elsewhere — one of the "
           "strongest selection signals in the human genome. Thick straight "
           "hair, shovel-shaped incisors, more sweat glands, different "
           "mammary morphology.", 0.011),
    Marker("rs11803731", "TCHH", "1", 152080403, ("hairtexture",), "T", "A", "A",
           "p.Leu55Met of trichohyalin. 23% in Europe, absent elsewhere: a "
           "properly European 'straight hair' allele.", 0.23),
    Marker("rs17646946", "TCHH", "1", 152084481, ("hairtexture",), "A", "G", "B",
           "In linkage disequilibrium with rs11803731.", 0.24),
    Marker("rs7349332", "WNT10A", "2", 218890855, ("hairtexture",), "T", "C", "C"),
    Marker("rs1268789", "LCE3E", "1", 152685504, ("hairtexture",), "C", "T", "C"),
]

# --------------------------------------------------------------------------
# ABO BLOOD GROUP — via linkage-disequilibrium proxies
# --------------------------------------------------------------------------
# The O group comes from a single-base deletion (rs8176719) that consumer
# chips type poorly: it comes out as "DD / DI / II" or "--", often unreadable.
# We therefore go through rs505922, in strong linkage disequilibrium with the
# O allele (r^2 ~ 0.9 in Europeans), and rs8176746 to tell A from B. This is
# an indirect inference, not blood typing.
ABO: list[Marker] = [
    Marker("rs505922", "ABO", "9", 133273813, ("abo",), "T", "C", "B",
           "Proxy marker for the O allele. Orientation settled by two "
           "independent pieces of evidence: the T allele sits at 63% in "
           "Europe, which yields ~40% group O (true value ~43%), and it is "
           "negatively correlated with the B allele — yet O and B cannot be "
           "carried on the same chromosome.", 0.632),
    Marker("rs8176746", "ABO", "9", 133255928, ("abo",), "T", "G", "B",
           "Distinguishes the B allele from the A allele (p.Leu266Met). 8% in "
           "Europe, 19% in East Asia — consistent with group B frequency.",
           0.08),
]

# --------------------------------------------------------------------------
# OTHER SINGLE-VARIANT TRAITS
# --------------------------------------------------------------------------
MISC: list[Marker] = [
    Marker("rs1801260", "CLOCK", "4", 55434024, ("chronotype",), "G", "A", "C",
           "The 3111T>C variant of the circadian clock gene, associated with "
           "an evening preference and later sleep onset.", 0.31),
    Marker("rs6746030", "SCN9A", "2", 166281011, ("pain",), "A", "G", "B",
           "p.Arg1150Trp on the Nav1.7 sodium channel, central to pain "
           "transmission. The A allele increases pain sensitivity.", 0.13),
    Marker("rs2219783", "PAX3", "2", 222298279, ("eyebrow",), "A", "G", "C",
           "PAX3 region, which governs much of facial morphology; associated "
           "with hair growth between the eyebrows.", 0.914),
    Marker("rs1041549", "FOXL2", "3", 13894494, ("eyebrow",), "A", "G", "C",
           "Associated with eyebrow thickness. Tri-allelic site (G/A/T) of "
           "which only A and G are observed in the 1000 Genomes.", 0.783),
]

# MC1R — "red hair" variants. The R (red) alleles are recessive:
# two copies give red hair with high probability.
MC1R: list[Marker] = [
    Marker("rs1805007", "MC1R", "16", 89986144, ("hair", "freckles", "skin"), "T", "C", "A",
           "p.Arg151Cys — major R variant. The classic red-hair allele."),
    Marker("rs1805008", "MC1R", "16", 89986546, ("hair", "freckles", "skin"), "T", "C", "A",
           "p.Arg160Trp — major R variant."),
    Marker("rs1805009", "MC1R", "16", 89987165, ("hair", "freckles", "skin"), "C", "G", "A",
           "p.Asp294His — major R variant. The C allele (=His294) is rare, "
           "~1% in Europe, but has a strong red-hair effect.", 0.008),
    Marker("rs11547464", "MC1R", "16", 89986117, ("hair", "freckles"), "A", "G", "B",
           "p.Arg142His — R variant."),
    Marker("rs1805006", "MC1R", "16", 89985940, ("hair", "freckles"), "A", "C", "B",
           "p.Asp84Glu — R variant."),
    Marker("rs1805005", "MC1R", "16", 89985844, ("hair", "skin"), "T", "G", "C",
           "p.Val60Leu — r variant (weak effect)."),
    Marker("rs2228479", "MC1R", "16", 89985918, ("hair", "skin"), "A", "G", "C",
           "p.Val92Met — r variant (weak effect)."),
    Marker("rs885479", "MC1R", "16", 89986154, ("skin",), "A", "G", "C",
           "p.Arg163Gln — common in East Asia."),
    Marker("rs1110400", "MC1R", "16", 89986546, ("hair", "skin"), "C", "T", "C",
           "p.Ile155Thr — rare R variant."),
]

FRECKLES: list[Marker] = [
    Marker("rs1015362", "ASIP", "20", 32785212, ("freckles", "hair"), "G", "A", "B",
           "ASIP region: freckles and sun sensitivity."),
    Marker("rs4911414", "ASIP", "20", 32729144, ("freckles", "hair"), "T", "G", "B"),
]

# --------------------------------------------------------------------------
# ANDROGENETIC ALOPECIA (male-pattern baldness)
# --------------------------------------------------------------------------

BALDNESS: list[Marker] = [
    Marker("rs6152", "AR/EDA2R", "X", 66765627, ("baldness",), "A", "G", "A",
           "Androgen-receptor locus on the X chromosome — the strongest known "
           "signal for male-pattern baldness. Inherited from the mother."),
    Marker("rs1160312", "AR/EDA2R", "X", 66943979, ("baldness",), "A", "G", "B"),
    Marker("rs2497938", "AR/EDA2R", "X", 66948229, ("baldness",), "C", "T", "B"),
    Marker("rs12565727", "TARDBP", "1", 11203293, ("baldness",), "T", "C", "C"),
    Marker("rs756853", "HDAC9", "7", 18726238, ("baldness",), "G", "A", "C"),
]

# --------------------------------------------------------------------------
# STRONG-EFFECT PHYSIOLOGICAL TRAITS
# --------------------------------------------------------------------------

PHYSIOLOGY: list[Marker] = [
    Marker("rs4988235", "MCM6/LCT", "2", 136608646, ("lactase",), "T", "C", "A",
           "Lactase persistence into adulthood (European variant). "
           "T = lactose tolerance, dominant. C/C = probable intolerance, but "
           "other African/Middle Eastern variants exist (rs145946881, "
           "rs41380347) that consumer chips do not cover."),
    Marker("rs17822931", "ABCC11", "16", 48258198, ("earwax", "bodyodour"), "T", "C", "A",
           "p.Gly180Arg. T/T = dry earwax plus very little axillary body "
           "odour; near fixed in East Asia. C = wet earwax."),
    Marker("rs671", "ALDH2", "12", 112241766, ("alcoholflush",), "A", "G", "A",
           "ALDH2*2. The A allele causes facial flushing after alcohol "
           "(dominant). Present in ~35-40% of East Asians, near absent elsewhere."),
    Marker("rs1229984", "ADH1B", "4", 100239319, ("alcoholflush",), "A", "G", "B",
           "p.Arg48His. Fast ethanol metabolism."),
    Marker("rs1815739", "ACTN3", "11", 66328095, ("muscle",), "T", "C", "A",
           "p.Arg577Ter — the 'sprint gene'. C = functional alpha-actinin-3 "
           "(fast-twitch fibres, power/speed). T/T = complete absence of the "
           "protein, endurance profile; ~18% of Europeans."),
    Marker("rs762551", "CYP1A2", "15", 75041917, ("caffeine",), "A", "C", "B",
           "CYP1A2*1F. A/A = fast caffeine metaboliser."),
    Marker("rs601338", "FUT2", "19", 49206674, ("secretor",), "A", "G", "A",
           "p.Trp154Ter. A/A = non-secretor: ABO antigens absent from saliva "
           "and mucosa, norovirus resistance."),
]

TASTE_SMELL: list[Marker] = [
    # The three TAS2R38 SNPs form two near-exclusive haplotypes:
    # PAV = Pro49-Ala262-Val296 (taster) and AVI = Ala49-Val262-Ile296
    # (non-taster). Verified on the 1000 Genomes: r = +0.97 between rs713598
    # and rs10246939, r = -0.87/-0.89 with rs1726866. The effect allele coded
    # here is consistently the PAV (taster) allele.
    Marker("rs713598", "TAS2R38", "7", 141673345, ("bittertaste",), "C", "G", "A",
           "p.Ala49Pro — the C allele is Pro49, the PAV component (taster).", 0.58),
    Marker("rs1726866", "TAS2R38", "7", 141672705, ("bittertaste",), "A", "G", "A",
           "p.Val262Ala — the A allele is Ala262, a PAV component.", 0.54),
    Marker("rs10246939", "TAS2R38", "7", 141672604, ("bittertaste",), "T", "C", "A",
           "p.Ile296Val — the T allele is Val296, a PAV component.", 0.54),
    Marker("rs72921001", "OR6A2", "11", 6948492, ("cilantro",), "C", "A", "B",
           "Aldehyde olfactory receptor: the C allele makes coriander taste "
           "of soap."),
    Marker("rs10427255", "", "2", 146125523, ("photicsneeze",), "C", "T", "B",
           "Photic sneeze reflex (sneezing in sunlight)."),
    Marker("rs4481887", "OR2M7", "1", 248101852, ("asparagus",), "G", "A", "B",
           "Ability to smell asparagus metabolites in urine."),
]

# --------------------------------------------------------------------------
# HEIGHT — polygenic score (per-allele effect in cm, GIANT literature)
# --------------------------------------------------------------------------

HEIGHT: list[Marker] = [
    Marker("rs1042725", "HMGA2", "12", 66359752, ("height",), "C", "T", "B",
           "~+0.4 cm per C allele."),
    Marker("rs143384", "GDF5", "20", 34025756, ("height",), "A", "G", "B",
           "One of the strongest known common effects on height."),
    Marker("rs2069502", "CCND3", "6", 41903659, ("height",), "T", "C", "C"),
    Marker("rs11205277", "HIST2/SF3B4", "1", 148946406, ("height",), "A", "G", "C"),
    Marker("rs6830062", "LCORL", "4", 17971199, ("height",), "C", "T", "C"),
    Marker("rs7571816", "UQCC/GDF5", "20", 33944349, ("height",), "G", "A", "C"),
]


def all_markers() -> list[Marker]:
    out: list[Marker] = []
    for group in (PIGMENTATION, HAIR_TEXTURE, ABO, MISC, MC1R, FRECKLES,
                  BALDNESS, PHYSIOLOGY, TASTE_SMELL, HEIGHT):
        out.extend(group)
    # de-duplicate, keeping the first occurrence
    seen: set[str] = set()
    uniq: list[Marker] = []
    for m in out:
        if m.rsid not in seen:
            seen.add(m.rsid)
            uniq.append(m)
    return uniq


BY_RSID: dict[str, Marker] = {m.rsid: m for m in all_markers()}


def markers_for(trait: str) -> list[Marker]:
    return [m for m in all_markers() if trait in m.traits]


TRAIT_LABELS: dict[str, str] = {
    "eye": "Eye colour",
    "hair": "Hair colour",
    "hairtexture": "Hair texture",
    "skin": "Skin tone",
    "tanning": "Sun response",
    "freckles": "Freckles",
    "abo": "ABO blood group",
    "edar": "EDAR-linked traits",
    "chronotype": "Chronotype",
    "pain": "Pain sensitivity",
    "eyebrow": "Eyebrows",
    "baldness": "Male-pattern baldness",
    "lactase": "Lactose tolerance",
    "earwax": "Earwax type",
    "bodyodour": "Body odour",
    "alcoholflush": "Alcohol flush",
    "muscle": "Muscle fibre type",
    "caffeine": "Caffeine metabolism",
    "secretor": "Secretor status (ABO)",
    "bittertaste": "Bitter taste (PTC)",
    "cilantro": "Coriander tastes of soap",
    "photicsneeze": "Photic sneeze",
    "asparagus": "Asparagus odour detection",
    "height": "Height (polygenic score)",
    "ancestry": "Ancestry",
}

if __name__ == "__main__":
    ms = all_markers()
    print(f"{len(ms)} markers")
    traits: dict[str, int] = {}
    for m in ms:
        for t in m.traits:
            traits[t] = traits.get(t, 0) + 1
    for t, n in sorted(traits.items(), key=lambda kv: -kv[1]):
        print(f"  {TRAIT_LABELS.get(t, t):42s} {n:2d} markers")
    amb = [m.rsid for m in ms if m.ambiguous_strand]
    print(f"\n{len(amb)} palindromic SNPs (A/T or C/G) to check by frequency:")
    print("  " + ", ".join(amb))
