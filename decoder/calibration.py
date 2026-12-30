"""
Calibration targets: published phenotype prevalences, population by population.

Why this file exists
--------------------
The 1000 Genomes Project supplies real DNA for 2504 people, but no
description of what any of them look like. The open databases that paired
genotype with phenotype at the individual level (openSNP) shut down on
30 April 2025 and their data was deleted.

The method used here is **prevalence calibration**: the distribution of eye,
hair and skin colour in each population is known from the literature, so the
model's parameters are fitted so that, applied to the 2504 real genomes, it
reproduces those distributions population by population. The relative SNP
weights come from published effect sizes; the thresholds are fitted to the
data.

This is ecological inference: it constrains the model with real individual
genetic data and real phenotype statistics, without ever claiming to hold
individual genotype-phenotype pairs. The limits of the approach are set out
in the README.

The figures below are estimates drawn from the physical-anthropology and
population-genetics literature. They are deliberately gathered here, in the
open, so that they can be argued with and corrected.

A warning about their precision
-------------------------------
Contrasts between continents are solid: nobody disputes that blue eyes are
common in Finland and nearly absent in Nigeria. Contrasts within a continent
are far less so. "42% very pale skin in Finland against 8% in Tuscany" is a
reasonable estimate, not a published figure: the split into five skin
categories is itself a convention, and no survey has measured it that way
population by population.

Worth keeping in mind when reading the calibration errors: part of the
residual error comes from the targets, not from the model. These values are
therefore NOT tuned to drive the error down — that would be optimising
against your own yardstick and would empty it of meaning.
"""

from __future__ import annotations

EYE_CATEGORIES = ("blue", "intermediate", "brown")
HAIR_CATEGORIES = ("blond", "brown", "black", "red")
SKIN_CATEGORIES = ("very pale", "pale", "intermediate", "dark", "very dark")

# --------------------------------------------------------------------------
# EYES — by 1000 Genomes population (blue / intermediate / brown)
# --------------------------------------------------------------------------
EYE_TARGETS: dict[str, tuple[float, float, float]] = {
    "GBR": (0.48, 0.22, 0.30),   # British
    "CEU": (0.50, 0.22, 0.28),   # North-west Europeans (Utah)
    "FIN": (0.75, 0.15, 0.10),   # Finnish
    "IBS": (0.22, 0.20, 0.58),   # Spanish
    "TSI": (0.18, 0.20, 0.62),   # Tuscan
}
EYE_TARGETS_DEFAULT: dict[str, tuple[float, float, float]] = {
    "AFR": (0.005, 0.015, 0.98),
    "EAS": (0.002, 0.008, 0.99),
    "SAS": (0.01, 0.04, 0.95),
    "AMR": (0.06, 0.12, 0.82),
}

# --------------------------------------------------------------------------
# HAIR — blond / brown / black / red
# --------------------------------------------------------------------------
HAIR_TARGETS: dict[str, tuple[float, float, float, float]] = {
    "GBR": (0.25, 0.47, 0.22, 0.06),
    "CEU": (0.30, 0.48, 0.18, 0.04),
    "FIN": (0.45, 0.42, 0.11, 0.02),
    "IBS": (0.08, 0.42, 0.48, 0.02),
    "TSI": (0.06, 0.40, 0.52, 0.02),
}
HAIR_TARGETS_DEFAULT: dict[str, tuple[float, float, float, float]] = {
    "AFR": (0.002, 0.018, 0.978, 0.002),
    "EAS": (0.001, 0.014, 0.984, 0.001),
    "SAS": (0.002, 0.08, 0.915, 0.003),
    "AMR": (0.02, 0.22, 0.75, 0.01),
}

# --------------------------------------------------------------------------
# SKIN — very pale / pale / intermediate / dark / very dark
# Scale modelled on the HIrisPlex-S categories (Very Pale -> Dark-to-Black).
# --------------------------------------------------------------------------
SKIN_TARGETS: dict[str, tuple[float, float, float, float, float]] = {
    "GBR": (0.30, 0.55, 0.14, 0.01, 0.00),
    "CEU": (0.28, 0.56, 0.15, 0.01, 0.00),
    "FIN": (0.42, 0.50, 0.08, 0.00, 0.00),
    "IBS": (0.10, 0.45, 0.42, 0.03, 0.00),
    "TSI": (0.08, 0.42, 0.46, 0.04, 0.00),
}
SKIN_TARGETS_DEFAULT: dict[str, tuple[float, float, float, float, float]] = {
    "AFR": (0.00, 0.01, 0.07, 0.32, 0.60),
    "EAS": (0.05, 0.38, 0.54, 0.03, 0.00),
    "SAS": (0.00, 0.05, 0.48, 0.42, 0.05),
    "AMR": (0.02, 0.20, 0.60, 0.17, 0.01),
}


# --------------------------------------------------------------------------
# SUN RESPONSE — always burns / burns easily / burns then tans / tans
# easily. Modelled on the Fitzpatrick scale.
#
# This is the pigmentation trait that keeps the most genetic variance
# WITHIN Europe: SLC24A5 and SLC45A2 are near fixed there, but MC1R, IRF4,
# BNC2 and ASIP remain strongly polymorphic. For a European, "do I tan or
# do I burn" is therefore a far more predictable question than "what is my
# skin tone".
# --------------------------------------------------------------------------
TANNING_CATEGORIES = ("always burns, never tans",
                      "burns easily, tans poorly",
                      "burns sometimes, then tans",
                      "tans easily, rarely burns")

TANNING_TARGETS: dict[str, tuple[float, float, float, float]] = {
    "GBR": (0.14, 0.32, 0.37, 0.17),
    "CEU": (0.12, 0.30, 0.38, 0.20),
    "FIN": (0.20, 0.35, 0.33, 0.12),
    "IBS": (0.04, 0.15, 0.40, 0.41),
    "TSI": (0.03, 0.13, 0.38, 0.46),
}
TANNING_TARGETS_DEFAULT: dict[str, tuple[float, float, float, float]] = {
    "AFR": (0.002, 0.008, 0.04, 0.95),
    "EAS": (0.01, 0.08, 0.35, 0.56),
    "SAS": (0.003, 0.02, 0.15, 0.827),
    "AMR": (0.01, 0.07, 0.30, 0.62),
}

# --------------------------------------------------------------------------
# HAIR TEXTURE — tightly curled / curly / wavy / straight
# Another case of convergent evolution: EDAR in East Asia, TCHH in Europe,
# two independent routes to straight hair.
# --------------------------------------------------------------------------
HAIRTEXTURE_CATEGORIES = ("tightly curled", "curly", "wavy", "straight")

HAIRTEXTURE_TARGETS: dict[str, tuple[float, float, float, float]] = {
    "GBR": (0.005, 0.14, 0.40, 0.455),
    "CEU": (0.005, 0.13, 0.39, 0.475),
    "FIN": (0.002, 0.10, 0.35, 0.548),
    "IBS": (0.01, 0.22, 0.42, 0.35),
    "TSI": (0.01, 0.24, 0.42, 0.33),
}
HAIRTEXTURE_TARGETS_DEFAULT: dict[str, tuple[float, float, float, float]] = {
    "AFR": (0.88, 0.09, 0.02, 0.01),
    "EAS": (0.002, 0.018, 0.08, 0.90),
    "SAS": (0.02, 0.25, 0.40, 0.33),
    "AMR": (0.05, 0.20, 0.35, 0.40),
}


def targets_for(trait: str, pop: str, super_pop: str) -> tuple[float, ...]:
    """Target prevalences for a given population."""
    table, default = {
        "eye": (EYE_TARGETS, EYE_TARGETS_DEFAULT),
        "hair": (HAIR_TARGETS, HAIR_TARGETS_DEFAULT),
        "skin": (SKIN_TARGETS, SKIN_TARGETS_DEFAULT),
        "tanning": (TANNING_TARGETS, TANNING_TARGETS_DEFAULT),
        "hairtexture": (HAIRTEXTURE_TARGETS, HAIRTEXTURE_TARGETS_DEFAULT),
    }[trait]
    if pop in table:
        return table[pop]
    return default[super_pop]


# --------------------------------------------------------------------------
# Published conditional probabilities for rs12913832 (HERC2) in Europeans.
# An extra hard constraint on the eye model: this is the best-established
# result in all of pigmentation genetics.
# Sources: Eiberg et al. 2008; Sturm et al. 2008; Duffy et al. 2007.
# Dosage = number of copies of the G allele.
# --------------------------------------------------------------------------
HERC2_EYE_CONDITIONAL: dict[int, tuple[float, float, float]] = {
    2: (0.85, 0.14, 0.01),   # G/G  -> blue eyes
    1: (0.07, 0.30, 0.63),   # A/G  -> mostly brown
    0: (0.01, 0.07, 0.92),   # A/A  -> brown
}

# Starting relative weights for the latent lightness score, derived from
# published effect sizes. The overall scale and the thresholds are fitted
# by train.py; these values set the proportions between markers.
EYE_WEIGHTS = {
    "rs12913832": 1.00, "rs16891982": 0.22, "rs12203592": 0.14,
    "rs1800407": -0.18, "rs12896399": 0.13, "rs1393350": 0.09,
    "rs1129038": 0.0, "rs6497292": 0.0,
}
HAIR_WEIGHTS = {
    "rs12913832": 0.55, "rs12821256": 0.42, "rs12203592": 0.30,
    "rs16891982": 0.35, "rs28777": 0.22, "rs683": -0.18,
    "rs4959270": 0.15, "rs2402130": -0.14, "rs1042602": 0.12,
    "rs2378249": -0.16, "rs1015362": -0.20, "rs4911414": 0.18,
    "rs1800414": 0.0, "rs1667394": 0.0, "rs6059655": 0.0,
    "rs2238289": 0.0, "rs3212355": 0.0,
    "rs35264875": 0.30, "rs2153271": 0.0, "rs12350739": 0.0,
}
# Skin: the starting weights encode only what is solidly established.
# Markers whose direction of effect is uncertain start at 0 and their sign
# is determined by the fit to the data — more honest than guessing one.
SKIN_WEIGHTS = {
    # European depigmentation axis (well established)
    "rs1426654": 1.00, "rs16891982": 0.85, "rs12913832": 0.22,
    "rs1042602": 0.25, "rs28777": 0.20, "rs12203592": 0.18,
    # East Asian depigmentation axis, convergent and independent
    "rs1800414": 0.60,
    # darkening markers
    "rs6119471": -0.70, "rs2814778": -0.45,
    # direction to be determined by the fit
    "rs10756819": 0.0, "rs1545397": 0.0, "rs885479": 0.0, "rs2228479": 0.0,
    "rs17128291": 0.0, "rs6059655": 0.0, "rs12441727": 0.0,
    "rs1129038": 0.0, "rs1667394": 0.0, "rs1470608": 0.0, "rs2238289": 0.0,
    "rs3114908": 0.0, "rs3212355": 0.0, "rs6497292": 0.0, "rs8051733": 0.0,
    # residual variance within Europe
    "rs12350739": 0.30, "rs2153271": 0.28, "rs1800404": 0.25,
    "rs10831496": 0.18, "rs6058017": -0.55, "rs4911442": 0.0,
    "rs7568369": 0.0, "rs1126809": 0.15,
}

# Sun response: the latent score increases with the ABILITY TO TAN.
# Depigmentation alleles therefore enter negatively, and the MC1R R variants
# — which give skin that reddens without ever browning — weigh heavily.
TANNING_WEIGHTS = {
    "rs1426654": -1.00, "rs16891982": -0.85, "rs6058017": 0.60,
    "rs12203592": -0.45, "rs2814778": 0.40, "rs1800414": -0.30,
    "rs12350739": -0.30, "rs2153271": -0.28, "rs1126809": -0.25,
    "rs1800404": -0.22, "rs12913832": -0.20, "rs1393350": -0.20,
    "rs10831496": -0.18, "rs1805007": -0.55, "rs1805008": -0.55,
    "rs1805009": -0.50, "rs1015362": 0.0, "rs4911414": 0.0,
    "rs4911442": 0.0, "rs7568369": 0.0, "rs1042602": 0.0, "rs28777": 0.0,
}

# Texture: the latent score increases towards STRAIGHT hair.
# EDAR carries the East Asian route, TCHH the European one. The ancestry
# markers start at 0: the fit gives them a sign, and they capture the
# African component that neither EDAR nor TCHH describes.
HAIRTEXTURE_WEIGHTS = {
    "rs3827760": 1.00, "rs11803731": 0.60, "rs17646946": 0.40,
    "rs7349332": 0.0, "rs1268789": 0.0,
    "rs2814778": 0.0, "rs1426654": 0.0, "rs16891982": 0.0, "rs6058017": 0.0,
}

# MC1R: "R" variants (strong red-hair effect) and "r" variants (weak).
MC1R_R = ["rs1805007", "rs1805008", "rs1805009", "rs11547464", "rs1805006"]
MC1R_WEAK = ["rs1805005", "rs2228479", "rs1110400", "rs885479"]
