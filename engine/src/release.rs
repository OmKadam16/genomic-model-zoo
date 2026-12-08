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
        return s.chars().next().filter(|c| c.is_ascii_alphabetic()).map(|c| c.to_ascii_uppercase());
    }
    THREE.iter().find(|(t, _)| t.eq_ignore_ascii_case(s)).map(|(_, c)| *c)
}

/// Accepts `R1193Q`, `p.R1193Q`, `p.Arg1193Gln`, `SCN5A:p.R1193Q`, `SCN5A R1193Q`. `mane` shifts positions >= 1077 by +1.
pub fn parse_variant(text: &str, mane: bool) -> Result<Variant> {
    let mut s = text.trim();
    // "p." prefix in any letter case (SCN5A:P.R1193Q, scn5a:p.r1193q)
    if let Some(i) = s.to_ascii_lowercase().rfind("p.") {
        s = &s[i + 2..];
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
    /// Present only in the annotated table (`scn5a_scores_annotated.csv`): the variant was one of the training rows.
    pub in_training: Option<bool>,
    /// Present only in the annotated table: the variant is one of the 88 locked evaluation variants.
    pub in_locked_holdout: Option<bool>,
}

pub struct Table {
    rows: HashMap<String, Row>,
    sorted_lof: Vec<f64>,
}

impl Table {
    /// Load `scn5a_scores.csv` (columns: variant_id, lof_score, fraction_normal_current, variant) or the annotated table,
    /// which adds the optional columns `in_training` and `in_locked_holdout`. Columns are found by name.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
        let mut lines = text.lines();
        let head: Vec<&str> = lines.next().context("empty table")?.split(',').collect();
        let find = |n: &str| head.iter().position(|h| *h == n);
        let col = |n: &str| find(n).with_context(|| format!("column {n} missing"));
        let (iv, il, ifr) = (col("variant")?, col("lof_score")?, col("fraction_normal_current")?);
        let (it, ih) = (find("in_training"), find("in_locked_holdout"));
        let flag = |f: &[&str], i: Option<usize>| i.and_then(|i| f.get(i)).map(|x| x.eq_ignore_ascii_case("true"));
        let mut rows = HashMap::new();
        for (n, l) in lines.enumerate() {
            if l.trim().is_empty() {
                continue;
            }
            let f: Vec<&str> = l.split(',').collect();
            if f.len() < head.len() {
                bail!("table row {} has {} fields, expected {}", n + 2, f.len(), head.len());
            }
            rows.insert(
                f[iv].to_string(),
                Row {
                    lof_score: f[il].parse()?,
                    fraction_normal_current: f[ifr].parse()?,
                    in_training: flag(&f, it),
                    in_locked_holdout: flag(&f, ih),
                },
            );
        }
        let mut sorted_lof: Vec<f64> = rows.values().map(|r| r.lof_score).collect();
        sorted_lof.sort_by(|a, b| a.total_cmp(b));
        Ok(Self { rows, sorted_lof })
    }
    pub fn len(&self) -> usize {
        self.rows.len()
    }
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
    pub fn get(&self, v: &Variant) -> Option<&Row> {
        self.rows.get(&v.key())
    }
    /// Share of all variants in the table whose lof_score is at or below `score` (1.0 = most loss-of-function-like).
    /// A rank, not a probability.
    pub fn lof_percentile(&self, score: f64) -> f64 {
        self.sorted_lof.partition_point(|&r| r <= score) as f64 / self.sorted_lof.len() as f64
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

    #[test]
    fn accepts_lowercase_and_rejects_bad_tokens_individually() {
        let want = Variant { wt: 'R', pos: 1193, alt: 'Q' };
        for t in ["r1193q", "p.r1193q", "SCN5A:P.R1193Q", "scn5a:p.arg1193gln"] {
            assert_eq!(parse_variant(t, false).unwrap(), want, "{t}");
        }
        for bad in ["R1193*", "R1193", "1193Q", "", "R1193Qx9", "Xyz12Abc"] {
            assert!(parse_variant(bad, false).is_err(), "{bad}");
        }
    }

    #[test]
    fn table_reads_optional_flags_and_percentile() {
        let dir = std::env::temp_dir().join(format!("zoo_tbl_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let old = dir.join("old.csv");
        std::fs::write(&old, "variant_id,lof_score,fraction_normal_current,variant\nSCN5A:p.A1B,0.0,0.9,A1B\nSCN5A:p.C2D,1.0,0.2,C2D\n").unwrap();
        let t = Table::load(&old).unwrap();
        let v = Variant { wt: 'A', pos: 1, alt: 'B' };
        assert_eq!(t.get(&v).unwrap().in_training, None);
        assert!((t.lof_percentile(0.0) - 0.5).abs() < 1e-12 && (t.lof_percentile(1.0) - 1.0).abs() < 1e-12);
        let new = dir.join("new.csv");
        std::fs::write(&new, "variant_id,lof_score,fraction_normal_current,variant,in_training,in_locked_holdout\nSCN5A:p.A1B,0.0,0.9,A1B,True,False\n").unwrap();
        let r = Table::load(&new).unwrap();
        let row = r.get(&v).unwrap();
        assert_eq!((row.in_training, row.in_locked_holdout), (Some(true), Some(false)));
        let short = dir.join("short.csv");
        std::fs::write(&short, "variant_id,lof_score,fraction_normal_current,variant\nSCN5A:p.A1B,0.0\n").unwrap();
        assert!(Table::load(&short).is_err());
    }
}
