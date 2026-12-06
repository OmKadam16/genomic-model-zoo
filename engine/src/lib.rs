//! zoo-engine: the fast path of the Genomic Model Zoo.
//!
//! v0.1 does two jobs:
//! * `windows`: read a VCF and a FASTA, cut the reference and mutated DNA window
//!   around every SNV (the same windows the Python job feeds the DNA model).
//! * `score`: apply a trained disease head (head.json) to precomputed DNA
//!   embeddings, in parallel, and report variants per second.
//!
//! Next milestone: run the backbone DNA model itself in Rust (ONNX via `ort`
//! or Candle), so a VCF goes in and scores come out with no Python at all.

pub mod esm;
pub mod release;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

/// A trained head: standardize features, then logistic regression.
#[derive(Debug, Deserialize)]
pub struct Head {
    pub model_id: String,
    pub kind: String,
    pub mean: Vec<f32>,
    pub scale: Vec<f32>,
    pub coef: Vec<f32>,
    pub intercept: f32,
}

impl Head {
    pub fn load(path: &Path) -> Result<Self> {
        let head: Head = serde_json::from_str(&fs::read_to_string(path)?)
            .with_context(|| format!("reading {}", path.display()))?;
        if head.kind != "standardized_logistic" {
            bail!("unsupported head kind {}", head.kind);
        }
        let d = head.coef.len();
        if head.mean.len() != d || head.scale.len() != d {
            bail!("head.json: mean/scale/coef lengths differ");
        }
        Ok(head)
    }

    pub fn dim(&self) -> usize {
        self.coef.len()
    }

    /// Fold standardization into the weights once: w' = w / scale, b' = b - sum(w * mean / scale).
    pub fn folded(&self) -> (Vec<f32>, f32) {
        let mut b = self.intercept;
        let w: Vec<f32> = (0..self.dim())
            .map(|i| {
                let s = if self.scale[i] == 0.0 { 1.0 } else { self.scale[i] };
                b -= self.coef[i] * self.mean[i] / s;
                self.coef[i] / s
            })
            .collect();
        (w, b)
    }

    /// Score many rows (row-major features) in parallel. Returns probabilities.
    pub fn score_rows(&self, features: &[f32]) -> Result<Vec<f32>> {
        let d = self.dim();
        if features.len() % d != 0 {
            bail!("feature length {} is not a multiple of head dim {}", features.len(), d);
        }
        let (w, b) = self.folded();
        Ok(features
            .par_chunks(d)
            .map(|row| {
                let z: f32 = row.iter().zip(&w).map(|(x, wi)| x * wi).sum::<f32>() + b;
                1.0 / (1.0 + (-z).exp())
            })
            .collect())
    }
}

/// Read a raw little-endian f32 file.
pub fn read_f32(path: &Path) -> Result<Vec<f32>> {
    let mut bytes = Vec::new();
    fs::File::open(path)?.read_to_end(&mut bytes)?;
    if bytes.len() % 4 != 0 {
        bail!("{} is not a whole number of f32 values", path.display());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Load FASTA chromosomes into memory (upper-case). Fine for one or a few chromosomes.
pub fn read_fasta(path: &Path) -> Result<HashMap<String, Vec<u8>>> {
    let reader = BufReader::new(fs::File::open(path)?);
    let mut seqs: HashMap<String, Vec<u8>> = HashMap::new();
    let mut current: Option<String> = None;
    for line in reader.lines() {
        let line = line?;
        if let Some(name) = line.strip_prefix('>') {
            let name = name.split_whitespace().next().unwrap_or("").to_string();
            seqs.entry(name.clone()).or_default();
            current = Some(name);
        } else if let Some(name) = &current {
            seqs.get_mut(name)
                .unwrap()
                .extend(line.trim().bytes().map(|b| b.to_ascii_uppercase()));
        }
    }
    Ok(seqs)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Snv {
    pub chrom: String,
    pub pos: u64, // 1-based
    pub reference: u8,
    pub alt: u8,
}

impl Snv {
    pub fn id(&self) -> String {
        format!("{}:{}:{}:{}", self.chrom, self.pos, self.reference as char, self.alt as char)
    }
}

/// Parse SNVs from a VCF (plain text). Multi-allelic rows are split; non-SNVs skipped.
pub fn read_vcf_snvs(text: &str) -> Vec<Snv> {
    let mut out = Vec::new();
    for line in text.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 5 {
            continue;
        }
        let chrom = if f[0].starts_with("chr") { f[0].to_string() } else { format!("chr{}", f[0]) };
        let Ok(pos) = f[1].parse::<u64>() else { continue };
        let r = f[3].to_ascii_uppercase();
        if r.len() != 1 {
            continue;
        }
        for a in f[4].split(',') {
            let a = a.to_ascii_uppercase();
            if a.len() == 1 && "ACGT".contains(&a) && "ACGT".contains(&r) && a != r {
                out.push(Snv { chrom: chrom.clone(), pos, reference: r.as_bytes()[0], alt: a.as_bytes()[0] });
            }
        }
    }
    out
}

/// Reference and mutated windows centered on the variant, or None if the
/// reference base does not match the genome (wrong build or bad record).
/// Same rule as zoo/data/reference.py::windows.
pub fn windows(genome: &HashMap<String, Vec<u8>>, v: &Snv, width: usize) -> Option<(String, String)> {
    let seq = genome.get(&v.chrom)?;
    let half = width / 2;
    let center = (v.pos as usize).checked_sub(1)?;
    let start = center.checked_sub(half)?;
    let end = start + width;
    if end > seq.len() || seq[center] != v.reference {
        return None;
    }
    let ref_w = seq[start..end].to_vec();
    let mut alt_w = ref_w.clone();
    alt_w[half] = v.alt;
    Some((String::from_utf8(ref_w).ok()?, String::from_utf8(alt_w).ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head() -> Head {
        Head {
            model_id: "t".into(),
            kind: "standardized_logistic".into(),
            mean: vec![1.0, 0.0],
            scale: vec![2.0, 1.0],
            coef: vec![1.0, -1.0],
            intercept: 0.5,
        }
    }

    #[test]
    fn folded_matches_direct_formula() {
        let h = head();
        let x = [3.0f32, 2.0];
        let z = ((3.0 - 1.0) / 2.0) * 1.0 + ((2.0 - 0.0) / 1.0) * -1.0 + 0.5;
        let p = 1.0 / (1.0 + (-z as f32).exp());
        let got = h.score_rows(&x).unwrap()[0];
        assert!((got - p).abs() < 1e-6);
    }

    #[test]
    fn vcf_and_windows() {
        let vcf = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\n1\t6\t.\tC\tT,G,AT\n1\t3\t.\tGG\tA\n";
        let snvs = read_vcf_snvs(vcf);
        assert_eq!(snvs.len(), 2);
        assert_eq!(snvs[0].id(), "chr1:6:C:T");
        let mut genome = HashMap::new();
        genome.insert("chr1".to_string(), b"AAAAACAAAA".to_vec());
        let (r, a) = windows(&genome, &snvs[0], 4).unwrap();
        assert_eq!(r, "AACA");
        assert_eq!(a, "AATA");
        let bad = Snv { chrom: "chr1".into(), pos: 6, reference: b'G', alt: b'T' };
        assert!(windows(&genome, &bad, 4).is_none());
    }
}
