// ===================================================================
// DNA Decoder — prediction engine, with no DOM dependency whatsoever.
//
// This file is the JavaScript counterpart of decoder/models.py. The two
// implementations must give exactly the same probabilities: this is
// verified by decoder/validate.py, which runs this file under Node and
// compares the outputs marker by marker.
//
// Everything runs client-side: the DNA file is never transmitted.
// ===================================================================

export const COMP = { A: 'T', T: 'A', C: 'G', G: 'C' };
export const NOCALL = new Set(['--', '00', '', 'NN', '..', 'DD', 'II']);

export const SUPERPOP = {
  AFR: 'Afrique subsaharienne', EUR: 'Europe', EAS: "Asie de l'Est",
  SAS: 'South Asia', AMR: 'Americas (admixed ancestry)',
};

export const sigmoid = (x) =>
  x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));

/* ---------- reading the DNA file ------------------------------------ */

export function detectFormat(head) {
  const h = head.toLowerCase();
  if (h.includes('##fileformat=vcf')) return 'VCF';
  if (h.includes('23andme')) return '23andMe';
  if (h.includes('ancestrydna')) return 'AncestryDNA';
  if (h.includes('myheritage')) return 'MyHeritage';
  if (h.includes('familytreedna') || h.includes('ftdna')) return 'FamilyTreeDNA';
  if (h.includes('livingdna') || h.includes('living dna')) return 'LivingDNA';
  if (h.includes('tellmegen')) return 'tellmeGen';
  if (/rsid\s+chromosome\s+position\s+allele1/.test(h)) return 'AncestryDNA';
  return 'generic format';
}

export function parseDNA(text) {
  const lines = text.split(/\r?\n/);
  const head = lines.slice(0, 60).join('\n');
  const format = detectFormat(head);
  const build = /grch38|build 38|hg38/i.test(head) ? 'GRCh38' : 'GRCh37';
  const genotypes = new Map();
  let total = 0;

  if (format === 'VCF') {
    for (const line of lines) {
      if (!line || line[0] === '#') continue;
      const f = line.split('\t');
      if (f.length < 10 || !f[2].startsWith('rs')) continue;
      total++;
      const keys = f[8].split(':');
      const gi = keys.indexOf('GT');
      if (gi < 0) continue;
      const gt = f[9].split(':')[gi].replace(/\|/g, '/');
      const alts = f[4].split(',');
      let out = '', ok = true;
      for (const a of gt.split('/')) {
        if (a === '0') out += f[3];
        else if (/^\d+$/.test(a) && +a <= alts.length) out += alts[+a - 1];
        else ok = false;
      }
      if (ok && out && /^[ACGT]+$/.test(out)) genotypes.set(f[2], out);
    }
    return { genotypes, format, build, total };
  }

  for (let line of lines) {
    line = line.trim();
    if (!line || line[0] === '#' || line.startsWith('//')) continue;
    const parts = (line.includes('\t') ? line.split('\t') : line.split(','))
      .map((p) => p.trim().replace(/^"|"$/g, ''));
    if (parts.length < 4 || !/^rs\d+/i.test(parts[0])) continue;
    total++;
    let geno = (parts.length >= 5 && parts[3].length === 1 && parts[4].length === 1)
      ? parts[3] + parts[4] : parts[3];
    geno = geno.toUpperCase();
    if (!NOCALL.has(geno)) genotypes.set(parts[0], geno);
  }
  return { genotypes, format, build, total };
}

/**
 * Convert a genotype into a count of effect-allele copies.
 * Chips do not all report on the same strand: if the alleles read do not
 * match those expected, the complementary strand is tried.
 */
export function callDosage(geno, effect, other) {
  if (!geno) return { dosage: null, status: 'missing', flipped: false };
  const alleles = [...geno].filter((c) => 'ACGT'.includes(c));
  if (!alleles.length) return { dosage: null, status: 'missing', flipped: false };
  const expected = new Set([effect, other]);

  if (alleles.every((a) => expected.has(a))) {
    const n = alleles.filter((a) => a === effect).length;
    return { dosage: (n * 2) / alleles.length, status: 'ok', flipped: false };
  }
  const flip = alleles.map((a) => COMP[a]);
  if (flip.every((a) => expected.has(a))) {
    const n = flip.filter((a) => a === effect).length;
    return { dosage: (n * 2) / alleles.length, status: 'ok', flipped: true };
  }
  return { dosage: null, status: 'mismatch', flipped: false };
}

export function callPanel(genotypes, variants) {
  const calls = new Map();
  for (const [rsid, v] of Object.entries(variants)) {
    const raw = genotypes.get(rsid);
    const g = raw && !NOCALL.has(raw) ? raw : null;
    calls.set(rsid, { ...callDosage(g, v.effect_allele, v.other_allele), genotype: g });
  }
  return calls;
}

/* ---------- ordinal model (proportional odds) ----------------------- */

export function ordinal(dosages, spec) {
  let num = 0, denom = 0, used = 0;
  for (const [rsid, w] of Object.entries(spec.weights)) {
    const d = dosages.get(rsid);
    if (d == null) continue;
    num += w * d;
    denom += Math.abs(w) * 2;
    used++;
  }
  if (!used || !denom) return { probs: null, used: 0 };
  const L = spec.scale * (num / denom);
  const cum = spec.thresholds.map((t) => sigmoid(t - L));
  const probs = [cum[0]];
  for (let i = 1; i < cum.length; i++) probs.push(Math.max(cum[i] - cum[i - 1], 1e-9));
  probs.push(Math.max(1 - cum[cum.length - 1], 1e-9));
  const s = probs.reduce((a, b) => a + b, 0);
  return { probs: probs.map((p) => p / s), used };
}

/** Reorder from internal order (dark -> light) into display order. */
export function reorder(probs, internal, display) {
  return display.map((c) => probs[internal.indexOf(c)] ?? 0);
}

/* ---------- red hair: MC1R, recessive inheritance ------------------- */

export function redHair(dosages, mc1r) {
  let r = 0, weak = 0, used = 0;
  const carried = [];
  for (const rsid of mc1r.strong) {
    const d = dosages.get(rsid);
    if (d == null) continue;
    used++; r += d;
    if (d > 0) carried.push({ rsid, copies: Math.round(d) });
  }
  for (const rsid of mc1r.weak) {
    const d = dosages.get(rsid);
    if (d == null) continue;
    used++; weak += d;
  }
  let p;
  if (r >= 2) p = 0.80;
  else if (r >= 1) p = 0.12 + 0.05 * Math.min(weak, 2);
  else p = 0.01 + 0.015 * Math.min(weak, 2);
  return { p: Math.min(p, 0.95), used, carried };
}

/* ---------- ascendance ---------------------------------------------- */

export function ancestry(dosages, model) {
  const a = model.ancestry;
  if (!a) return [];
  const x = a.snps.map((rs, i) => {
    const d = dosages.get(rs);
    const v = d == null ? a.mean[i] : d;   // missing -> neutral once centred
    return (v - a.mean[i]) / (a.scale[i] || 1);
  });
  const logits = a.coef.map(
    (row, k) => row.reduce((s, c, i) => s + c * x[i], 0) + a.intercept[k]);
  const m = Math.max(...logits);
  const exp = logits.map((v) => Math.exp(v - m));
  const tot = exp.reduce((p, q) => p + q, 0);
  return a.classes
    .map((c, i) => ({ group: c, p: exp[i] / tot }))
    .sort((u, v) => v.p - u.p);
}

/* ---------- predictions ---------------------------------------------- */

function mk(trait, label, tier, categories, probabilities, basis, used, total, note) {
  let top = 0;
  probabilities.forEach((p, i) => { if (p > probabilities[top]) top = i; });
  return { trait, label, tier, categories, probabilities, basis, used, total,
           note, top: categories[top], confidence: probabilities[top] };
}

export function predictAll(dosages, sex, B) {
  const M = B.model;
  const out = [];

  // --- eyes ---
  const eye = ordinal(dosages, M.eye);
  if (eye.probs) {
    const display = ['blue', 'intermediate', 'brown'];
    const vals = reorder(eye.probs, M.eye.categories_dark_to_light, display);
    const basis = [];
    const h = dosages.get('rs12913832');
    if (h != null) {
      basis.push({ mono: 'rs12913832 (HERC2)',
        text: `${({ 2: 'G/G', 1: 'A/G', 0: 'A/A' })[Math.round(h)]} — dominant marker, about 75% of blue/brown variance` });
    }
    out.push(mk('eye', 'Eye colour', 'A', display, vals, basis,
      eye.used, Object.keys(M.eye.weights).length, ''));
  }

  // --- hair colour ---
  const red = redHair(dosages, B.mc1r);
  const hair = ordinal(dosages, M.hair);
  if (hair.probs || red.used) {
    const shadeDisplay = ['blond', 'brown', 'black'];
    const shades = hair.probs
      ? reorder(hair.probs, M.hair.categories_dark_to_light, shadeDisplay)
      : [0.33, 0.34, 0.33];
    const vals = [...shades.map((v) => v * (1 - red.p)), red.p];
    const s = vals.reduce((a, b) => a + b, 0) || 1;
    const basis = red.carried.length
      ? red.carried.map((c) => ({ mono: c.rsid,
          text: `MC1R R variant, ${c.copies} cop${c.copies > 1 ? 'ies' : 'y'}` }))
      : [{ mono: 'MC1R', text: 'no red-hair variant detected' }];
    out.push(mk('hair', 'Hair colour', 'B',
      [...shadeDisplay, 'red'], vals.map((v) => v / s), basis,
      (hair.used || 0) + red.used,
      Object.keys(M.hair.weights).length + B.mc1r.strong.length,
      red.carried.length === 1
        ? 'A single copy of an R variant: rarely red hair, but often very pale skin.'
        : ''));
  }

  // --- hair texture ---
  // Two convergent, independent routes to straight hair:
  // EDAR in East Asia, TCHH in Europe.
  const tex = ordinal(dosages, M.hairtexture);
  if (tex.probs) {
    const cats = M.hairtexture.categories_dark_to_light;
    const basis = [];
    const e = dosages.get('rs3827760');
    if (e != null) {
      basis.push({ mono: 'rs3827760 (EDAR)',
        text: `${Math.round(e)} copy/copies — the East Asian route to thick, straight hair` });
    }
    const t = dosages.get('rs11803731');
    if (t != null) {
      basis.push({ mono: 'rs11803731 (TCHH)',
        text: `${Math.round(t)} copy/copies — the European route to straight hair` });
    }
    out.push(mk('hairtexture', 'Hair texture', 'B', cats, tex.probs,
      basis, tex.used, Object.keys(M.hairtexture.weights).length,
      'Two different genes lead to straight hair depending on ancestry: EDAR in East Asia, TCHH in Europe. The model reads the two routes separately.'));
  }

  // --- skin tone ---
  const skin = ordinal(dosages, M.skin);
  if (skin.probs) {
    const display = ['very pale', 'pale', 'intermediate', 'dark', 'very dark'];
    const vals = reorder(skin.probs, M.skin.categories_dark_to_light, display);
    const basis = [];
    for (const [rsid, gene] of [['rs1426654', 'SLC24A5'], ['rs16891982', 'SLC45A2'],
                                ['rs1800414', 'OCA2, voie est-asiatique']]) {
      const d = dosages.get(rsid);
      if (d != null) basis.push({ mono: `${rsid} (${gene})`,
        text: `${Math.round(d)} copy/copies of the light allele` });
    }
    out.push(mk('skin', 'Skin tone', 'B', display, vals, basis,
      skin.used, Object.keys(M.skin.weights).length,
      'Poorly discriminating within Europe: the major variants are near fixed there.'));
  }

  // --- sun response ---
  // The latent score increases with tanning ability, so the internal order
  // is already the display order, from "always burns" to "tans easily".
  const tan = ordinal(dosages, M.tanning);
  if (tan.probs) {
    const cats = M.tanning.categories_dark_to_light;
    const basis = [];
    let nr = 0;
    for (const rsid of B.mc1r.strong) nr += dosages.get(rsid) ?? 0;
    if (nr) {
      basis.push({ mono: 'MC1R',
        text: `${Math.round(nr)} R variant(s) — skin that reddens without browning` });
    }
    for (const [rsid, gene] of [['rs12203592', 'IRF4'], ['rs12350739', 'BNC2']]) {
      const d = dosages.get(rsid);
      if (d != null) basis.push({ mono: `${rsid} (${gene})`, text: `${Math.round(d)} copie(s)` });
    }
    out.push(mk('tanning', 'Sun response', 'B', cats, tan.probs, basis,
      tan.used, Object.keys(M.tanning.weights).length,
      'Sun response keeps far more genetic variance within Europe than skin tone itself. Sun behaviour remains the primary risk factor, whatever the genotype.'));
  }

  // --- freckles ---
  const fw = { rs12203592: 1.0, rs1015362: 0.5, rs4911414: 0.5, rs1042602: 0.4, rs10756819: 0.3 };
  let fn = 0, fd = 0, fu = 0;
  for (const [rsid, w] of Object.entries(fw)) {
    const d = dosages.get(rsid);
    if (d == null) continue;
    fn += w * d; fd += w * 2; fu++;
  }
  let rc = 0;
  for (const rsid of B.mc1r.strong) rc += dosages.get(rsid) ?? 0;
  if (fu || rc) {
    const score = (fd ? fn / fd : 0.5) + 0.25 * Math.min(rc, 2);
    const p = Math.min(0.95, Math.max(0.03, sigmoid(4.2 * (score - 0.62))));
    out.push(mk('freckles', 'Freckles', 'B',
      ['likely', 'few or none'], [p, 1 - p],
      [{ mono: 'IRF4 / ASIP / MC1R score', text: score.toFixed(2) }],
      fu, Object.keys(fw).length,
      'Heavily dependent on sun exposure during childhood.'));
  }

  // --- male-pattern baldness ---
  const bald = dosages.get('rs6152');
  if (bald != null) {
    if (sex === 'female') {
      out.push(mk('baldness', 'Male-pattern baldness', 'C',
        ['low risk (female profile)'], [1],
        [{ mono: 'rs6152 (AR/EDA2R)', text: `dosage ${bald}` }], 1, 3,
        'This locus is far less predictive in women: male-pattern baldness depends on androgen exposure.'));
    } else {
      const extra = ['rs1160312', 'rs2497938'].map((r) => dosages.get(r)).filter((d) => d != null);
      let risk = bald / 2;
      if (extra.length) {
        risk = 0.7 * risk + 0.3 * (extra.reduce((a, b) => a + b, 0) / (2 * extra.length));
      }
      const cats = ['low risk', 'intermediate risk', 'high risk'];
      const top = risk >= 0.75 ? 2 : risk >= 0.35 ? 1 : 0;
      const conf = [0.60, 0.52, 0.62][top];
      const vals = cats.map((_, i) => (i === top ? conf : (1 - conf) / 2));
      out.push(mk('baldness', 'Male-pattern baldness', 'C', cats, vals,
        [{ mono: 'rs6152 (AR/EDA2R, X chromosome)', text: `dosage ${bald}` }],
        1 + extra.length, 3,
        'The AR/EDA2R locus is the strongest known signal, but baldness is highly polygenic. Being on the X chromosome it comes from the mother — so the folk advice to look at your maternal grandfather is partly true.'));
    }
  }

  // --- rule-based traits (a single gene governs) ---
  for (const [trait, spec] of Object.entries(B.ruleTraits)) {
    const d = dosages.get(spec.rsid);
    if (d == null) continue;
    const o = spec.outcomes[String(Math.round(d))];
    if (!o) continue;
    const [label, conf, note] = o;
    const others = Object.entries(spec.outcomes)
      .filter(([k]) => k !== String(Math.round(d))).map(([, v]) => v[0]);
    const cats = [label, ...[...new Set(others)].filter((x) => x !== label)];
    const vals = cats.map((_, i) =>
      (i === 0 ? conf : (1 - conf) / Math.max(cats.length - 1, 1)));
    const tier = B.markerNotes[spec.rsid]?.confidence ?? 'B';
    out.push(mk(trait, spec.label, tier, cats, vals,
      [{ mono: `${spec.rsid} (${spec.gene})`,
         text: `${Math.round(d)} copy/copies of the effect allele` }], 1, 1, note));
  }

  // --- bitter taste (TAS2R38) ---
  const tas = ['rs713598', 'rs1726866', 'rs10246939']
    .map((r) => dosages.get(r)).filter((d) => d != null);
  if (tas.length) {
    const pav = tas.reduce((a, b) => a + b, 0) / tas.length;
    let label, conf, note;
    if (pav >= 1.5) {
      label = 'Strong taster (PAV/PAV)'; conf = 0.85;
      note = 'Two copies of the PAV haplotype: broccoli, Brussels sprouts, black coffee and tonic water taste far more bitter than average.';
    } else if (pav >= 0.5) {
      label = 'Medium taster (PAV/AVI)'; conf = 0.78;
      note = 'One copy of PAV: intermediate sensitivity, the most common.';
    } else {
      label = 'Non-taster (AVI/AVI)'; conf = 0.82;
      note = 'No copy of PAV: phenylthiocarbamide tastes of nothing. About 25-30% of Europeans.';
    }
    const cats = ['Strong taster (PAV/PAV)', 'Medium taster (PAV/AVI)', 'Non-taster (AVI/AVI)'];
    out.push(mk('bittertaste', "Perception de l'amertume (PTC)", 'A', cats,
      cats.map((c) => (c === label ? conf : (1 - conf) / 2)),
      [{ mono: 'haplotype PAV',
         text: `${pav.toFixed(1)} copie(s) sur 2, ${tas.length}/3 marqueurs TAS2R38 lus` }],
      tas.length, 3, note));
  }

  // --- ABO blood group ---
  // Indirect inference: the O allele comes from a deletion that chips type
  // poorly, so we go through two linkage-disequilibrium proxies.
  const abo_o = dosages.get('rs505922');
  const abo_b = dosages.get('rs8176746');
  if (abo_o != null || abo_b != null) {
    const nO = abo_o != null ? Math.round(abo_o) : 0;
    const nB = abo_b != null ? Math.round(abo_b) : 0;
    const nA = Math.max(0, 2 - nO - nB);
    const inconsistent = nO + nB > 2;
    const group = (nB && nA) ? 'AB' : nB ? 'B' : nA ? 'A' : 'O';
    let conf = 0.72;
    if (abo_o == null || abo_b == null) conf = 0.50;
    if (inconsistent) conf = 0.40;
    const cats = ['O', 'A', 'B', 'AB'];
    const basis = [];
    if (abo_o != null) {
      basis.push({ mono: 'rs505922 (ABO)', text: `${nO} copy/copies of the O-tagging allele` });
    }
    if (abo_b != null) {
      basis.push({ mono: 'rs8176746 (ABO)', text: `${nB} copy/copies of the B allele` });
    }
    let note = 'Indirect inference from linkage-disequilibrium proxies, not blood typing. Verified on the 1000 Genomes: the resulting group frequencies match well in Europe (error 0.02) and East Asia (0.05), but poorly in sub-Saharan Africa (0.16) — linkage disequilibrium is weaker there, the haplotypes being older and more recombined. If your ancestry is African, this result is worth little. Never use it for a transfusion.';
    if (inconsistent) {
      note = 'The two markers give an inconsistent allele count — linkage disequilibrium is not perfect. Unreliable result. ' + note;
    }
    out.push(mk('abo', 'ABO blood group', 'B', cats,
      cats.map((c) => (c === group ? conf : (1 - conf) / 3)), basis,
      (abo_o != null ? 1 : 0) + (abo_b != null ? 1 : 0), 2, note));
  }

  // --- sourcils ---
  const pax = dosages.get('rs2219783');
  const fox = dosages.get('rs1041549');
  if (pax != null || fox != null) {
    let score = 0, wsum = 0;
    if (pax != null) { score += 0.6 * (pax / 2); wsum += 0.6; }
    if (fox != null) { score += 0.4 * (fox / 2); wsum += 0.4; }
    score /= wsum;
    const p = Math.min(0.85, Math.max(0.15, sigmoid(3.0 * (score - 0.55))));
    const cats = ['Fuller eyebrows', 'Thinner eyebrows'];
    out.push(mk('eyebrow', 'Sourcils', 'C', cats, [p, 1 - p],
      [{ mono: 'score PAX3 / FOXL2', text: score.toFixed(2) }],
      (pax != null ? 1 : 0) + (fox != null ? 1 : 0), 2,
      'Weak signal: these loci show up in very large cohorts, but explain only a small part of individual variation.'));
  }

  // --- height ---
  const H = M.height;
  let hn = 0, hd = 0, hu = 0;
  for (const [rsid, w] of Object.entries(H.weights)) {
    const d = dosages.get(rsid);
    if (d == null) continue;
    hn += w * d; hd += Math.abs(w) * 2; hu++;
  }
  if (hu) {
    const score = hn / hd;
    let lo = 0;
    while (lo < H.distribution.length && H.distribution[lo] < score) lo++;
    const p = (100 * lo) / H.distribution.length;
    const cats = ['below average', 'close to average', 'above average'];
    const top = p >= 80 ? 2 : p <= 20 ? 0 : 1;
    const vals = cats.map((_, i) => (i === top ? 0.55 : 0.225));
    out.push(mk('height', 'Height', 'C', cats, vals,
      [{ mono: 'polygenic score',
         text: `${p.toFixed(0)}th percentile of the 1000 Genomes, ${hu} markers` }],
      hu, Object.keys(H.weights).length,
      'WARNING: these few markers explain only about 2% of height variance. Real polygenic scores use hundreds of thousands of them and reach about 40%. Read this as a very weak tendency.'));
  }

  return out;
}

/** Full analysis of a set of genotypes. */
export function analyse(genotypes, meta, B) {
  const calls = callPanel(genotypes, B.variants);
  const dosages = new Map();
  let called = 0, flipped = 0, mismatch = 0;
  for (const [rsid, c] of calls) {
    if (c.dosage != null) { dosages.set(rsid, c.dosage); called++; }
    if (c.flipped) flipped++;
    if (c.status === 'mismatch') mismatch++;
  }
  return {
    ...meta, calls, dosages, called, flipped, mismatch,
    totalPanel: Object.keys(B.variants).length,
    ancestry: ancestry(dosages, B.model),
    predictions: predictAll(dosages, meta.sex, B),
  };
}
