//! SCN5A release scorer: parse variants, look them up in the precomputed table, or recompute from the bundle.
//!
//! The table (`scn5a_scores.csv`) holds all 38,304 missense variants. `Bundle` is the exported model
//! (folded ESM heads, stacker, percentile references, isotonic map) and reproduces a score from the nine member
//! scores. Research use only.

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

pub const MANE_GAP: usize = 1077; // MANE positions >= 1077 are UniProt - 1

const THREE: [(&str, char); 20] = [
    ("Ala", 'A'), ("Arg", 'R'), ("Asn", 'N'), ("Asp", 'D'), ("Cys", 'C'), ("Gln", 'Q'), ("Glu", 'E'), ("Gly", 'G'),
    ("His", 'H'), ("Ile", 'I'), ("Leu", 'L'), ("Lys", 'K'), ("Met", 'M'), ("Phe", 'F'), ("Pro", 'P'), ("Ser", 'S'),
    ("Thr", 'T'), ("Trp", 'W'), ("Tyr", 'Y'), ("Val", 'V'),
];

#[derive(Debug, Clone, PartialEq)]
pub struct Variant {
    pub wt: char,
    pub pos: usize, // UniProt Q14524 numbering
    pub alt: char,
}

impl Variant {
    pub fn key(&self) -> String {
        format!("{}{}{}", self.wt, self.pos, self.alt)
    }
}

fn one(s: &str) -> Option<char> {
    if s.len() == 1 {
        return s.chars().next().filter(|c| c.is_ascii_uppercase());
    }
    THREE.iter().find(|(t, _)| t.eq_ignore_ascii_case(s)).map(|(_, c)| *c)
}

/// Accepts `R1193Q`, `p.R1193Q`, `p.Arg1193Gln`, `SCN5A:p.R1193Q`, `SCN5A R1193Q`. `mane` shifts positions >= 1077 by +1.
pub fn parse_variant(text: &str, mane: bool) -> Result<Variant> {
    let mut s = text.trim();
    if let Some((_, rest)) = s.rsplit_once("p.") {
        s = rest;
    } else if let Some((_, rest)) = s.rsplit_once(' ') {
        s = rest;
    }
    let s = s.trim_matches(|c| c == '(' || c == ')');
    let d0 = s.find(|c: char| c.is_ascii_digit()).with_context(|| format!("no position in '{text}'"))?;
    let d1 = s[d0..].find(|c: char| !c.is_ascii_digit()).map(|i| i + d0).with_context(|| format!("no alt residue in '{text}'"))?;
    let (wt, alt) = (one(&s[..d0]), one(&s[d1..]));
    let (Some(wt), Some(alt)) = (wt, alt) else { bail!("cannot read residues in '{text}'") };
    let mut pos: usize = s[d0..d1].parse()?;
    if mane && pos >= MANE_GAP {
        pos += 1;
    }
    Ok(Variant { wt, pos, alt })
}

#[derive(Debug, Clone)]
pub struct Row {
    pub lof_score: f64,
    pub fraction_normal_current: f64,
}

pub struct Table(HashMap<String, Row>);

impl Table {
    /// Load `scn5a_scores.csv` (columns: variant_id, lof_score, fraction_normal_current, variant).
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
        let mut lines = text.lines();
        let head: Vec<&str> = lines.next().context("empty table")?.split(',').collect();
        let col = |n: &str| head.iter().position(|h| *h == n).with_context(|| format!("column {n} missing"));
        let (iv, il, ifr) = (col("variant")?, col("lof_score")?, col("fraction_normal_current")?);
        let mut m = HashMap::new();
        for l in lines {
            let f: Vec<&str> = l.split(',').collect();
            m.insert(f[iv].to_string(), Row { lof_score: f[il].parse()?, fraction_normal_current: f[ifr].parse()? });
        }
        Ok(Self(m))
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn get(&self, v: &Variant) -> Option<&Row> {
        self.0.get(&v.key())
    }
}

#[derive(Debug, Deserialize)]
pub struct EsmHead {
    pub w: Vec<f64>,
    pub b: f64,
}
#[derive(Debug, Deserialize)]
pub struct Stack {
    pub coef: Vec<f64>,
    pub intercept: f64,
}
#[derive(Debug, Deserialize)]
pub struct Calibration {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}
#[derive(Debug, Deserialize)]
pub struct Bundle {
    pub model_id: String,
    pub members: Vec<String>,
    pub esm_heads: HashMap<String, EsmHead>,
    pub pct_ref: HashMap<String, Vec<f64>>,
    pub stack: Stack,
    pub calibration: Calibration,
    pub window: usize,
    pub context: usize,
}

/// Empirical-CDF percentile of `v` against sorted training values (ties get the mid-rank, like the Python job).
pub fn pct(reference: &[f64], v: f64) -> f64 {
    let lo = reference.partition_point(|&r| r < v);
    let hi = reference.partition_point(|&r| r <= v);
    (lo + hi) as f64 / (2 * reference.len()) as f64
}

/// `np.interp` with clipping, on a sorted x grid.
pub fn interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[xs.len() - 1] {
        return ys[ys.len() - 1];
    }
    let i = xs.partition_point(|&a| a <= x);
    let (x0, x1, y0, y1) = (xs[i - 1], xs[i], ys[i - 1], ys[i]);
    y0 + (y1 - y0) * (x - x0) / (x1 - x0)
}

impl Bundle {
    pub fn load(path: &Path) -> Result<Self> {
        Ok(serde_json::from_str(&std::fs::read_to_string(path).with_context(|| path.display().to_string())?)?)
    }

    /// Raw member scores (esm650, esm3b head scores; am higher = more current; esm1v llr; cons, struct, gnomad, nbr,
    /// tab_gbm) -> (stack prediction where higher = more current, fraction of normal current).
    pub fn score(&self, m: &HashMap<String, f64>) -> Result<(f64, f64)> {
        let mut s = self.stack.intercept;
        for (name, c) in self.members.iter().zip(&self.stack.coef) {
            let v = *m.get(name).with_context(|| format!("member {name} missing"))?;
            s += c * match self.pct_ref.get(name) {
                Some(r) => pct(r, v),
                None => v,
            };
        }
        Ok((s, interp(s, &self.calibration.x, &self.calibration.y)))
    }

    /// Folded ESM head applied to a feature vector from `esm::variant_features`.
    pub fn esm_head(&self, name: &str, feats: &[f32]) -> Result<f64> {
        let h = self.esm_heads.get(name).with_context(|| format!("no head {name}"))?;
        if h.w.len() != feats.len() {
            bail!("{name}: head expects {} features, got {}", h.w.len(), feats.len());
        }
        Ok(h.w.iter().zip(feats).map(|(w, x)| w * *x as f64).sum::<f64>() + h.b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_formats() {
        let want = Variant { wt: 'R', pos: 1193, alt: 'Q' };
        for t in ["R1193Q", "p.R1193Q", "p.Arg1193Gln", "SCN5A:p.R1193Q", "SCN5A R1193Q", "p.(Arg1193Gln)"] {
            assert_eq!(parse_variant(t, false).unwrap(), want, "{t}");
        }
        assert_eq!(parse_variant("R1192Q", true).unwrap().pos, 1193);
        assert_eq!(parse_variant("R1076Q", true).unwrap().pos, 1076);
        assert!(parse_variant("garbage", false).is_err());
    }

    #[test]
    fn pct_and_interp_match_numpy_semantics() {
        let r = [1.0, 2.0, 2.0, 3.0];
        assert!((pct(&r, 2.0) - 0.5).abs() < 1e-12); // (1 + 3) / 8
        assert!((pct(&r, 0.0) - 0.0).abs() < 1e-12 && (pct(&r, 9.0) - 1.0).abs() < 1e-12);
        assert!((interp(1.5, &[1.0, 2.0], &[0.0, 1.0]) - 0.5).abs() < 1e-12);
        assert_eq!(interp(-5.0, &[1.0, 2.0], &[0.2, 1.0]), 0.2);
    }
}
