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
