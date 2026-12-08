use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
use zoo_engine::{read_f32, read_fasta, read_vcf_snvs, windows, Head};

#[derive(Parser)]
#[command(name = "zoo-engine", about = "Genomic Model Zoo fast engine (research use only)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Cut reference/mutated DNA windows around every SNV in a VCF.
    Windows {
        #[arg(long)]
        vcf: PathBuf,
        #[arg(long)]
        fasta: PathBuf,
        #[arg(long, default_value_t = 600)]
        width: usize,
        #[arg(long)]
        out: PathBuf,
    },
    /// ESM-2 variant features (the `esm_block` recipe) and/or ESM-1v masked-marginal LLR, in pure Rust.
    Esm {
        /// Directory with config.json + model.safetensors (Hugging Face layout)
        #[arg(long)]
        model_dir: PathBuf,
        /// Plain protein sequence (one line) or FASTA
        #[arg(long)]
        seq: PathBuf,
        /// Comma-separated variants such as R1193Q,D372N
        #[arg(long)]
        variants: String,
        /// features | llr
        #[arg(long, default_value = "features")]
        mode: String,
        #[arg(long, default_value_t = 1000)]
        window: usize,
        #[arg(long, default_value_t = 7)]
        context: usize,
        /// JSON output
        #[arg(long)]
        out: PathBuf,
    },
    /// Recompute the release score from the nine member scores (JSON list of objects) using the exported bundle.
    Scn5aBundle {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        members: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Look up SCN5A missense variants in the release table (fast path).
    Scn5a {
        #[arg(long)]
        table: PathBuf,
        /// Variants, comma separated: R1193Q, p.Arg1193Gln, SCN5A:p.R1193Q
        #[arg(long)]
        variants: String,
        /// Positions are MANE Select numbering (>= 1077 are UniProt - 1)
        #[arg(long)]
        mane: bool,
    },
    /// Score precomputed embeddings with a disease head.
    Score {
        #[arg(long)]
        head: PathBuf,
        /// Raw little-endian f32 file, rows of length = head dim
        #[arg(long)]
        features: PathBuf,
        /// One variant id per line, same order as the feature rows
        #[arg(long)]
        ids: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Windows { vcf, fasta, width, out } => {
            let t = Instant::now();
            let genome = read_fasta(&fasta)?;
            let snvs = read_vcf_snvs(&fs::read_to_string(&vcf)?);
            let mut f = fs::File::create(&out)?;
            writeln!(f, "variant_id\tref_window\talt_window")?;
            let mut kept = 0usize;
            for v in &snvs {
                if let Some((r, a)) = windows(&genome, v, width) {
                    writeln!(f, "{}\t{}\t{}", v.id(), r, a)?;
                    kept += 1;
                }
            }
            eprintln!(
                "{kept}/{} SNVs written to {} in {:.2}s",
                snvs.len(),
                out.display(),
                t.elapsed().as_secs_f64()
            );
        }
        Cmd::Esm { model_dir, seq, variants, mode, window, context, out } => {
            let seq: String = fs::read_to_string(&seq)?.lines().filter(|l| !l.starts_with('>')).collect::<String>().trim().to_string();
            let m = zoo_engine::esm::Esm::load(&model_dir)?;
            let t = Instant::now();
            let mut res = serde_json::Map::new();
            // group by position so each position's shared forward pass runs once
            let mut by_pos: std::collections::BTreeMap<usize, Vec<(String, char)>> = Default::default();
            for v in variants.split(',').map(str::trim).filter(|v| !v.is_empty()) {
                let (alt, pos) = (v.chars().last().unwrap(), v[1..v.len() - 1].parse::<usize>()?);
                if seq.chars().nth(pos - 1) != v.chars().next() {
                    bail!("{v}: wild-type residue does not match the sequence");
                }
                by_pos.entry(pos).or_default().push((v.to_string(), alt));
            }
            for (pos, items) in &by_pos {
                let alts: Vec<char> = items.iter().map(|(_, a)| *a).collect();
                if mode == "llr" {
                    let vals = zoo_engine::esm::position_llr(&m, &seq, *pos, &alts, window)?;
                    for ((name, _), x) in items.iter().zip(vals) {
                        res.insert(name.clone(), serde_json::json!(x));
                    }
                } else {
                    let vals = zoo_engine::esm::position_features(&m, &seq, *pos, &alts, window, context)?;
                    for ((name, _), x) in items.iter().zip(vals) {
                        res.insert(name.clone(), serde_json::json!(x));
                    }
                }
            }
            fs::write(&out, serde_json::to_string(&res)?)?;
            eprintln!("{} variants in {:.1}s ({mode})", res.len(), t.elapsed().as_secs_f64());
        }
        Cmd::Scn5aBundle { bundle, members, out } => {
            let b = zoo_engine::release::Bundle::load(&bundle)?;
            let rows: Vec<std::collections::HashMap<String, f64>> = serde_json::from_str(&fs::read_to_string(&members)?)?;
            let res: Vec<(f64, f64)> = rows.iter().map(|r| b.score(r)).collect::<Result<_>>()?;
            fs::write(&out, serde_json::to_string(&res)?)?;
        }
        Cmd::Scn5a { table, variants, mane } => {
            let t = zoo_engine::release::Table::load(&table)?;
            // One bad token must never stop the batch: each variant gets its own result or error line.
            for v in variants.split(',').map(str::trim).filter(|v| !v.is_empty()) {
                let pv = match zoo_engine::release::parse_variant(v, mane) {
                    Ok(pv) => pv,
                    Err(e) => {
                        println!("{}\t-\terror: {}", v, e);
                        continue;
                    }
                };
                match t.get(&pv) {
                    Some(r) => {
                        let mut line = format!(
                            "{}\t{}\tlof_score={:.4}\tfraction_normal_current={:.3}\tlof_percentile={:.4}",
                            v, pv.key(), r.lof_score, r.fraction_normal_current, t.lof_percentile(r.lof_score)
                        );
                        if let Some(b) = r.in_training {
                            line.push_str(&format!("\tin_training={b}"));
                        }
                        if let Some(b) = r.in_locked_holdout {
                            line.push_str(&format!("\tin_locked_holdout={b}"));
                        }
                        println!("{line}");
                    }
                    None => println!("{}\t{}\terror: not a SCN5A missense variant in the table (wild-type residue mismatch?)", v, pv.key()),
                }
            }
        }
        Cmd::Score { head, features, ids, out } => {
            let head = Head::load(&head)?;
            let x = read_f32(&features)?;
            let ids: Vec<String> = fs::read_to_string(&ids)?.lines().map(str::to_string).collect();
            if ids.len() * head.dim() != x.len() {
                bail!("{} ids but {} feature rows", ids.len(), x.len() / head.dim());
            }
            let t = Instant::now();
            let scores = head.score_rows(&x)?;
            let secs = t.elapsed().as_secs_f64().max(1e-9);
            let mut f = fs::File::create(&out)?;
            writeln!(f, "variant_id,score")?;
            for (id, s) in ids.iter().zip(&scores) {
                writeln!(f, "{id},{s}")?;
            }
            eprintln!(
                "{}: scored {} variants in {:.4}s ({:.0} variants/sec, head only)",
                head.model_id,
                scores.len(),
                secs,
                scores.len() as f64 / secs
            );
        }
    }
    Ok(())
}
