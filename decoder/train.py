"""
Training and calibration on the 2504 genomes of the 1000 Genomes Project.

Two very different things happen here, and it matters not to confuse them:

A. GENUINE SUPERVISED LEARNING — ancestry
   The labels exist (each individual's population and super-population), so
   this is ordinary classification, with cross-validation and a confusion
   matrix. The scores reported are real out-of-sample scores.

B. PREVALENCE CALIBRATION — pigmentation
   No public database pairs genotype with appearance at the individual level
   any more (openSNP shut down on 30 April 2025). The model's parameters are
   therefore fitted so that its predictions, applied to the 2504 real
   genomes, reproduce each population's published phenotype prevalences —
   plus, for eyes, the conditional probabilities of rs12913832, which are
   the best-established result in the field.
   This is not an individual classification accuracy: it is agreement with
   distributions. The README sets out that limit in full.

Output: models/model.json  +  models/metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .calibration import (EYE_WEIGHTS, HAIR_WEIGHTS, HAIRTEXTURE_CATEGORIES,
                          HAIRTEXTURE_WEIGHTS, HERC2_EYE_CONDITIONAL,
                          SKIN_WEIGHTS, TANNING_CATEGORIES, TANNING_WEIGHTS,
                          targets_for)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"

HEIGHT_WEIGHTS = {
    "rs143384": 1.00, "rs1042725": 0.70, "rs6830062": 0.55,
    "rs7571816": 0.45, "rs11205277": 0.40, "rs2069502": 0.35,
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    g = pd.read_csv(DATA / "genotypes.csv", index_col=0)
    s = pd.read_csv(DATA / "samples.csv").set_index("sample").reindex(g.index)
    return g, s


# ==========================================================================
# A. Ancestry — genuine supervised learning
# ==========================================================================

def train_ancestry(g: pd.DataFrame, s: pd.DataFrame) -> tuple[dict, dict]:
    X = g.fillna(g.mean()).to_numpy()
    results: dict = {}
    model_out: dict = {}

    for level, name in (("super_pop", "super-population"), ("pop", "population")):
        y = s[level].to_numpy()
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=4000, C=1.0),   # multinomial by default
        )
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        scores = cross_val_score(clf, X, y, cv=cv, n_jobs=-1)
        clf.fit(X, y)
        print(f"  {name:<18} 5-fold cross-validated accuracy: "
              f"{scores.mean():.1%} +/- {scores.std():.1%}  "
              f"({len(np.unique(y))} classes)")
        results[level] = {
            "cv_accuracy_mean": round(float(scores.mean()), 4),
            "cv_accuracy_std": round(float(scores.std()), 4),
            "n_classes": int(len(np.unique(y))),
            "folds": [round(float(x), 4) for x in scores],
        }
        if level == "super_pop":
            lr: LogisticRegression = clf.named_steps["logisticregression"]
            sc: StandardScaler = clf.named_steps["standardscaler"]
            model_out = {
                "snps": list(g.columns),
                "mean": sc.mean_.tolist(),
                "scale": sc.scale_.tolist(),
                "coef": lr.coef_.tolist(),
                "intercept": lr.intercept_.tolist(),
                "classes": lr.classes_.tolist(),
            }
            pred = clf.predict(X)
            results[level]["confusion"] = {
                "labels": lr.classes_.tolist(),
                "matrix": confusion_matrix(y, pred, labels=lr.classes_).tolist(),
            }

    # PCA, for visualisation
    pca = PCA(n_components=3, random_state=0).fit(StandardScaler().fit_transform(X))
    model_out["pca"] = {
        "components": pca.components_.tolist(),
        "explained_variance_ratio": [round(float(v), 4)
                                     for v in pca.explained_variance_ratio_],
    }
    print(f"  PCA: {sum(pca.explained_variance_ratio_[:2]):.1%} of the "
          f"variance on 2 axes")
    return model_out, results


# ==========================================================================
# B. Pigmentation — prevalence calibration
# ==========================================================================

def _ordinal_probs(L: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """L: (n,) latent score. Returns (n, k) ordered probabilities."""
    cum = sigmoid(thresholds[None, :] - L[:, None])          # (n, k-1)
    first = cum[:, :1]
    mid = np.diff(cum, axis=1)
    last = 1.0 - cum[:, -1:]
    return np.clip(np.concatenate([first, mid, last], axis=1), 1e-9, 1.0)


def _latent(G: np.ndarray, w: np.ndarray, scale: float) -> np.ndarray:
    denom = np.abs(w).sum() * 2.0
    return scale * (G @ w) / (denom if denom else 1.0)


def calibrate(trait: str, base_weights: dict[str, float], n_cat: int,
              g: pd.DataFrame, s: pd.DataFrame,
              cat_order_dark_to_light: list[str],
              display_order: list[str],
              extra_penalty=None, verbose: bool = True) -> tuple[dict, dict]:
    """Fit scale, thresholds and weights so as to reproduce the published
    prevalences across the 2504 real genomes."""
    snps = [r for r in base_weights if r in g.columns]
    w0 = np.array([base_weights[r] for r in snps], dtype=float)
    G = g[snps].fillna(g[snps].mean()).to_numpy()

    pops = s["pop"].to_numpy()
    supers = s["super_pop"].to_numpy()
    groups = []
    for p in pd.unique(pops):
        mask = pops == p
        tgt_display = np.array(targets_for(trait, p, supers[mask][0]))
        # reorder the target into the internal order (darkest to lightest)
        tgt = np.array([tgt_display[display_order.index(c)]
                        for c in cat_order_dark_to_light])
        groups.append((mask, tgt / tgt.sum(), int(mask.sum())))

    n_w = len(snps)

    def unpack(theta):
        scale = np.exp(np.clip(theta[0], -3, 4))
        # strictly increasing thresholds
        t0 = theta[1]
        steps = np.exp(np.clip(theta[2:2 + n_cat - 2], -8, 4)) if n_cat > 2 \
            else np.array([])
        thresholds = np.concatenate([[t0], t0 + np.cumsum(steps)])
        # ADDITIVE parameterisation: a marker whose starting weight is 0 can
        # acquire an effect, and its sign is determined by the data.
        w = w0 + theta[2 + n_cat - 2:]
        return scale, thresholds, w

    def objective(theta):
        scale, thresholds, w = unpack(theta)
        L = _latent(G, w, scale)
        P = _ordinal_probs(L, thresholds)
        loss = 0.0
        for mask, tgt, n in groups:
            pred = P[mask].mean(axis=0)
            # cross-entropy between predicted and target prevalence
            loss += n * float(-(tgt * np.log(np.clip(pred, 1e-9, 1))).sum())
        loss /= len(G)
        if extra_penalty is not None:
            loss += extra_penalty(G, snps, scale, thresholds, w, s)
        # Regularisation: the weights do not drift away from the published
        # values without reason. The penalty is AVERAGED over the markers,
        # not summed — otherwise widening the panel mechanically increases
        # the penalty and stops the new markers from being of any use.
        # With a sum, going from 25 to 33 skin markers made the fit WORSE
        # instead of better.
        deltas = theta[2 + n_cat - 2:]
        loss += 0.30 * float(np.mean(deltas ** 2))
        return loss

    theta0 = np.concatenate([[np.log(6.0), -1.0],
                             np.zeros(max(n_cat - 2, 0)),
                             np.zeros(n_w)])
    best, best_loss = None, np.inf
    for seed in range(12):
        rng = np.random.default_rng(seed)
        start = theta0 + rng.normal(0, 0.4, size=theta0.shape) * (seed > 0)
        res = minimize(objective, start, method="L-BFGS-B",
                       options={"maxiter": 3000, "maxfun": 60000,
                                "ftol": 1e-12, "gtol": 1e-10})
        if res.fun < best_loss:
            best, best_loss = res.x, res.fun

    scale, thresholds, w = unpack(best)
    L = _latent(G, w, scale)
    P = _ordinal_probs(L, thresholds)

    # fit report
    fit = {}
    tot_err = 0.0
    for p in pd.unique(pops):
        mask = pops == p
        pred = P[mask].mean(axis=0)
        tgt_display = np.array(targets_for(trait, p, supers[mask][0]))
        tgt = np.array([tgt_display[display_order.index(c)]
                        for c in cat_order_dark_to_light])
        tgt = tgt / tgt.sum()
        err = float(np.abs(pred - tgt).sum() / 2)      # total variation distance
        tot_err += err * mask.sum()
        fit[p] = {"predicted": [round(float(x), 3) for x in pred],
                  "target": [round(float(x), 3) for x in tgt],
                  "total_variation_distance": round(err, 3)}
    mean_err = tot_err / len(G)

    if verbose:
        print(f"  {trait:<12} mean distance to published prevalences "
              f"{mean_err:.3f}  (0 = perfect, 1 = worst)")

    params = {"weights": {r: round(float(x), 4) for r, x in zip(snps, w)},
              "thresholds": [round(float(x), 4) for x in thresholds],
              "scale": round(float(scale), 4),
              "categories_dark_to_light": cat_order_dark_to_light}
    metrics = {"mean_total_variation_distance": round(mean_err, 4),
               "per_population": fit}
    return params, metrics


def herc2_penalty(G, snps, scale, thresholds, w, s):
    """An extra constraint for eyes: in Europeans, the distribution
    conditional on rs12913832 must recover the published probabilities
    (Eiberg 2008, Sturm 2008)."""
    if "rs12913832" not in snps:
        return 0.0
    idx = snps.index("rs12913832")
    eur = (s["super_pop"] == "EUR").to_numpy()
    L = _latent(G, w, scale)
    P = _ordinal_probs(L, thresholds)          # order: brown, inter, blue
    pen = 0.0
    for dose, (p_blue, p_int, p_brown) in HERC2_EYE_CONDITIONAL.items():
        mask = eur & (np.round(G[:, idx]) == dose)
        if mask.sum() < 15:
            continue
        pred = P[mask].mean(axis=0)
        tgt = np.array([p_brown, p_int, p_blue])
        pen += float(np.sum((pred - tgt) ** 2))
    return 3.0 * pen


# ==========================================================================
# Height — reference distribution of the polygenic score
# ==========================================================================

def height_distribution(g: pd.DataFrame) -> dict:
    snps = [r for r in HEIGHT_WEIGHTS if r in g.columns]
    w = np.array([HEIGHT_WEIGHTS[r] for r in snps])
    G = g[snps].fillna(g[snps].mean()).to_numpy()
    scores = (G @ w) / (np.abs(w).sum() * 2)
    return {"weights": {r: HEIGHT_WEIGHTS[r] for r in snps},
            "distribution": sorted(round(float(x), 5) for x in scores)}


# ==========================================================================

def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    g, s = load()
    print(f"Data: {g.shape[0]} individuals x {g.shape[1]} SNPs "
          f"({s['pop'].nunique()} populations)\n")

    print("A. Ancestry — supervised learning (real labels)")
    ancestry_model, ancestry_metrics = train_ancestry(g, s)

    print("\nB. Pigmentation — calibration against published prevalences")
    eye_p, eye_m = calibrate("eye", EYE_WEIGHTS, 3, g, s,
                             ["brown", "intermediate", "blue"],
                             ["blue", "intermediate", "brown"],
                             extra_penalty=herc2_penalty)
    hair_p, hair_m = calibrate("hair", HAIR_WEIGHTS, 3, g, s,
                               ["black", "brown", "blond"],
                               ["blond", "brown", "black"])
    skin_p, skin_m = calibrate("skin", SKIN_WEIGHTS, 5, g, s,
                               ["very dark", "dark", "intermediate",
                                "pale", "very pale"],
                               ["very pale", "pale", "intermediate",
                                "dark", "very dark"])
    # Sun response and hair texture: the internal order (increasing latent
    # score) coincides with the display order.
    tan_p, tan_m = calibrate("tanning", TANNING_WEIGHTS, 4, g, s,
                             list(TANNING_CATEGORIES), list(TANNING_CATEGORIES))
    tex_p, tex_m = calibrate("hairtexture", HAIRTEXTURE_WEIGHTS, 4, g, s,
                             list(HAIRTEXTURE_CATEGORIES),
                             list(HAIRTEXTURE_CATEGORIES))

    model = {"eye": eye_p, "hair": hair_p, "skin": skin_p,
             "tanning": tan_p, "hairtexture": tex_p,
             "height": height_distribution(g), "ancestry": ancestry_model,
             "n_training_samples": int(g.shape[0]),
             "n_markers": int(g.shape[1]),
             "source": "1000 Genomes Project phase 3 (Ensembl REST, EMBL-EBI)"}
    (MODELS / "model.json").write_text(json.dumps(model))

    metrics = {"ancestry": ancestry_metrics, "eye": eye_m, "hair": hair_m,
               "skin": skin_m, "tanning": tan_m, "hairtexture": tex_m}
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\n→ {MODELS/'model.json'}")
    print(f"→ {MODELS/'metrics.json'}")


if __name__ == "__main__":
    main()
