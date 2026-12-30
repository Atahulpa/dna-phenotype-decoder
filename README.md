# DNA Decoder

Reads a raw consumer DNA export (23andMe, AncestryDNA, MyHeritage, FamilyTreeDNA,
LivingDNA, VCF) and predicts **21 physical and physiological traits** plus
continental ancestry, from a panel of **85 documented markers**.

Everything is calibrated against the **2504 real public genomes** of the
1000 Genomes Project. The web app runs entirely in the browser — the DNA file
is never uploaded.

**[Try it in your browser](https://atahulpa.github.io/dna-phenotype-decoder/)** —
seven real genomes from the 1000 Genomes Project are built in, so you can see a
full result without supplying a file of your own. Read the caveat below before
you read anything into the numbers.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m decoder.fetch        # download the real genotypes
.venv/bin/python -m decoder.train        # train and calibrate
.venv/bin/python -m decoder.validate     # 74 checks
.venv/bin/python -m decoder.predict my_dna.txt
```

To run the web app locally instead:

```bash
python3 -m http.server 8000 --directory web
```

---

## Read this before anything else

**The pigmentation models were never validated against individual phenotypes.**

No open database pairs DNA with appearance at the individual level any more:
openSNP, the only one, shut down on 30 April 2025 and deleted its data. So the
pigmentation models here are fitted so that, applied to 2504 real genomes, they
reproduce each population's **published phenotype prevalences**.

That is agreement with *distributions*, not a classification accuracy. A model
that gets the proportion of blue eyes in Finland right can still be wrong about
any given Finn. Nobody has checked these predictions against photographs,
because the data to do so no longer exists in the open.

What *is* a real, out-of-sample number is the **ancestry classifier: 96.5%**
(5-fold cross-validated, 5 super-populations) — there the labels genuinely
exist. And the major-effect traits (earwax, lactose, alcohol flush, bitter
taste) rest on published penetrances, not on any fitting done here.

Treat this as a demonstration of method, not as a measuring instrument.

### What this is not

Not a medical test — no disease-risk marker is in the panel. Not a forensic or
identification tool: you cannot reconstruct a face from a genotype, and systems
claiming otherwise greatly overstate what genetics allows. The inferred blood
group is not blood typing and must never be used for a transfusion. For a
health question, see a doctor or a genetic counsellor.

---

## What it predicts

| Trait | Markers | Tier |
|---|---|---|
| Eye colour | HERC2, OCA2, SLC45A2, SLC24A4, TYR, IRF4 | **A** |
| Earwax type and body odour | ABCC11 | **A** |
| Facial flushing after alcohol | ALDH2, ADH1B | **A** |
| Lactose tolerance | MCM6 / LCT | **A** |
| Bitter taste (PTC) | TAS2R38 ×3 | **A** |
| Secretor status (ABO, norovirus) | FUT2 | **A** |
| EDAR-linked traits (thick hair, shovel incisors, sweat glands) | EDAR | **A** |
| Hair colour, including red | MC1R ×9, KITLG, TPCN2, HERC2, IRF4… | B |
| Hair texture | EDAR, TCHH ×2, WNT10A | B |
| Skin tone | SLC24A5, SLC45A2, OCA2, BNC2, ASIP… | B |
| Sun response | MC1R, IRF4, BNC2, ASIP, TYR | B |
| Freckles | IRF4, ASIP, MC1R, BNC2 | B |
| ABO blood group | ABO ×2 (proxy markers) | B |
| Muscle fibre type | ACTN3 | B |
| Caffeine metabolism | CYP1A2 | B |
| Pain sensitivity | SCN9A | B |
| Coriander, asparagus, photic sneeze | OR6A2, OR2M7, … | B |
| Ancestry (5 super-populations) | 85 markers | **96.5%** |
| Male-pattern baldness | AR/EDA2R | C |
| Chronotype | CLOCK | C |
| Eyebrows | PAX3, FOXL2 | C |
| Height | 6 markers | C |

**Tier A** — a single gene governs; the genotype determines the phenotype with
a published penetrance. **Tier B** — well-characterised polygenic signal.
**Tier C** — real but modest effect; read as a tendency.

### Why "sun response" rather than a finer skin tone

Skin tone predicts poorly *within* Europe, because SLC24A5 and SLC45A2 — which
carry most of the signal — are near fixed there. Almost nothing is left to
read. MC1R, IRF4, BNC2 and ASIP, by contrast, stay strongly polymorphic in
Europe, and they are what governs sun response.

For a European, "do I tan or do I burn" is therefore a far more predictable
question than "what is my skin tone". Widening the panel on the tanning side
buys more than grinding away at skin-tone variance that no longer exists.

---

## How it works

Three families of model, deliberately kept apart because they are not
epistemically equivalent.

### 1. Genotype rules — major-effect genes

For traits where one gene governs, a documented lookup table **is** the right
answer. No learning involved, and a neural network here would be worse: it
would add variance to a relationship already known exactly.

### 2. Supervised learning — ancestry

Multinomial logistic regression, 85 markers → 5 super-populations. The labels
genuinely exist, so the score is a genuine score:

```
super-population   96.4% ± 1.0%   (5-fold cross-validation, 5 classes)
population         39.6% ± 1.5%   (26 classes)
```

40% across 26 populations may look weak: that is expected. This panel is made
of pigmentation and physiology markers, not fine ancestry-informative markers.
Telling a Tuscan from a Spaniard needs tens of thousands of SNPs. The figure is
reported as it is rather than hidden.

### 3. Prevalence calibration — pigmentation

A latent lightness score feeds an ordinal proportional-odds (cumulative logit)
model. Relative weights start from published effect sizes; scale, thresholds
and weights are then fitted with L-BFGS-B so that predictions over the 2504
real genomes reproduce published per-population prevalences.

For eyes, an extra hard constraint: the distribution conditional on rs12913832
must recover the published conditional probabilities (Eiberg 2008, Sturm 2008)
— the best-established result in pigmentation genetics.

**What it achieves.** Mean distance to published prevalences (total variation
distance, 0 = perfect):

```
hair colour     0.024
eyes            0.034
sun response    0.035
skin tone       0.058
hair texture    0.075
```

Part of the residual error comes from the **targets**, not the model:
between-continent contrasts are solid, within-continent ones are estimates.
Those targets are deliberately not retuned to drive the error down — that would
be optimising against your own yardstick.

---

## Three traps that silently break this kind of tool

### Strand orientation

Chips do not all report genotypes on the same DNA strand. Ignore this and the
predictions simply invert — silently, with no error raised anywhere.

The fix: for each SNP the expected alleles are known from Ensembl; if the
observed ones do not match, the complementary strand is tried. But
**palindromic SNPs (A/T, C/G) cannot be resolved this way** — complementing
them yields alleles from the same set. They are settled instead by comparing
against published European allele frequency (`expect_eur` in `panel.py`).

Three inverted alleles were caught this way during development, including
rs16891982, which showed 96% in Africa and 6% in Europe — the exact inverse of
reality.

### Convergent evolution

**Light skin in East Asians does not come from the same genes as in Europeans.**
rs1426654 (SLC24A5) and rs16891982 (SLC45A2), near fixed in Europe, carry the
"dark" allele in East Asia; depigmentation there runs through OCA2 rs1800414
instead.

A model built on European alleles alone therefore classifies East Asians as
dark-skinned. That is exactly what happened here: skin calibration error was
0.267, with the five East Asian populations topping the error table. Adding the
East Asian pathway brought it down to 0.099.

The same trap applies to **hair texture**: EDAR governs thick straight hair in
East Asia, TCHH straight hair in Europe. Two unrelated genes, the same
phenotype twice. The model reads both routes separately.

### Regularisation that punishes a wider panel

The third trap was in my own code. The ridge penalty keeping weights near their
published values was a **sum** over markers. So the more markers you add, the
larger the total penalty grows, and the harder you stop the new ones from doing
anything at all.

Going from 66 to 85 markers, skin error first went *up* (0.099 → 0.111) — right
after adding eight markers chosen specifically to separate Europeans better.
The symptom was visible: the model under-separated nearby populations,
predicting almost the same thing for Finland and Tuscany.

Penalty **averaged** instead of summed:

| | 66 markers | 85, summed | 85, averaged |
|---|---|---|---|
| skin tone | 0.099 | 0.111 | **0.058** |
| sun response | — | 0.121 | **0.035** |
| hair colour | 0.038 | 0.034 | **0.024** |

Without the comparison table the conclusion would have been "skin does not
predict better with more markers". The real conclusion was that the optimiser's
hands were tied.

---

## Validation

`python -m decoder.validate` — 74 checks, all passing.

| # | Check | Result |
|---|---|---|
| 1 | Per-population allele frequencies vs literature | 28/28 |
| 2 | Effect-allele orientation (palindromic included) | 23/23 |
| 3 | Round-trip matrix → 23andMe file → dosages | 4/4 |
| 4 | Robustness: every SNP on the opposite strand | 3/3 |
| 5 | Calibration vs published prevalences | 5/5 |
| 6 | Published rs12913832 conditionals | 3/3 |
| 7 | Python ↔ JavaScript parity | 5/5 |
| 8 | Inferred ABO group vs known frequencies | 3/3 |

Check 8 also measures what it does **not** validate. ABO inference goes through
two linkage-disequilibrium proxies, and that disequilibrium is weaker in
sub-Saharan Africa: the resulting frequencies are poor there (error 0.16,
against 0.02 in Europe and 0.05 in East Asia). The African row is reported as a
**known limitation** rather than counted or buried under a widened threshold —
relaxing the threshold to make it pass would hide precisely what needs to be
known. The same warning appears in the result shown to the user.

Check 1 is the one that would catch a broken pipeline fastest: it asserts
independently known population genetics — that Duffy-null is near fixed in
Africa, that ALDH2*2 is East Asian and absent in Europe, that rs1426654 is
fixed in Europe. If the pipeline silently corrupted the genotype matrix, these
would fail first.

Check 7 runs `web/decoder.js` under Node against the Python implementation and
requires the probabilities to agree to 1e-9, so the browser cannot quietly
drift from the reference engine.

### A check that passed without checking anything

Cloning this repo fresh exposed a bug in the suite itself. Checks 3 and 4 need
`data/cache/`, the raw Ensembl payloads, because they write real genotypes out
to a 23andMe file and read them back. The cache was initially gitignored.

Check 3 failed, correctly. **Check 4 passed** — reporting "0 flipped strands
all recovered, predictions identical". With no cache the written files held no
SNPs at all, so nothing was flipped and two empty prediction sets compared
equal. A green tick for doing no work.

Both are fixed: the checks now refuse to run on an empty cache, and check 4
additionally asserts that strands were actually flipped and traits actually
predicted before it is allowed to pass. The cache is committed so a fresh
clone runs the whole suite offline.

The general lesson is worth more than the bug: **a test that can pass while
doing nothing is not a test.** Assert that the work happened, not just that
the outputs match.

---

## Limits

- **Validated on distributions, not individuals** — see the top of this file.
- **Ancestry bias.** Published effect sizes come overwhelmingly from European
  cohorts. Predictions are least reliable for people of admixed or
  under-studied ancestry.
- **Environment matters.** Freckles depend on childhood sun exposure; hair
  colour changes with age; whether coriander tastes of soap depends on cultural
  familiarity at least as much as on OR6A2.
- **The panel is small** (85 markers) and does not cover the African and Middle
  Eastern lactase-persistence variants (rs145946881, rs41380347), absent from
  consumer chips. A "lactose intolerant" result is therefore less reliable
  outside European ancestry.
- **No facial reconstruction.** You cannot infer a face from a genotype.

---

## Structure

```
decoder/
  panel.py          85 markers: gene, effect allele, tier, reference
  calibration.py    published per-population prevalences, starting weights
  fetch.py          Ensembl REST download + orientation QC
  train.py          ancestry classifier + L-BFGS-B calibration
  models.py         prediction engine (Python)
  parsers.py        23andMe / AncestryDNA / MyHeritage / VCF reader
  predict.py        command-line interface
  validate.py       the 74 checks
  make_testfile.py  generates test files from real genomes
  export_web.py     exports the model for the web app
web/
  index.html        interface
  decoder.js        the same engine in JavaScript, DOM-free
  model.json        exported weights + 7 example genomes
```

`web/decoder.js` is a mirror of `models.py`. Check 7 enforces that they agree,
so the two never drift apart.

---

## Data sources

- **1000 Genomes Project phase 3** — 2504 individuals, 26 populations, public
  domain. Accessed through the **Ensembl REST API** (EMBL-EBI).
- Published effect sizes and prevalences are cited inline in `panel.py` and
  `calibration.py`.

HIrisPlex-S is the reference forensic system for this task. Its coefficients
are not openly available (paywalled supplements, server-side tool), so none of
them are used here — nothing was copied or guessed. The prevalence-calibration
approach exists precisely because of that.

---

## Privacy

The web app does all its work in the browser: the file is read with the
FileReader API and never leaves the machine. No server, no storage, no
analytics. You can disconnect from the network before dropping a file in.

Genetic data is not like other personal data — it identifies relatives who
never consented, and it cannot be rotated once leaked. Think before uploading
a real genome anywhere, including here.

---

## Licence

MIT — see [LICENSE](LICENSE).

The 1000 Genomes data is in the public domain. Ensembl is open access
(EMBL-EBI terms).
