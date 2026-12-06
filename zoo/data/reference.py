"""Reference genome (GRCh38 / hg38) access, one chromosome at a time.

Downloads single chromosomes from UCSC on first use, so a job only pulls what
its genes need (chr2 for SCN1A is ~240 MB unpacked).
"""

from __future__ import annotations

import gzip
import shutil
import time
import urllib.request
from pathlib import Path

# Same GRCh38 sequence from several hosts; the first that answers wins.
# Ensembl names chromosomes "2", not "chr2"; the header is rewritten either way.
MIRRORS = [
    "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr{n}.fa.gz",
    "https://hgdownload.gi.ucsc.edu/goldenPath/hg38/chromosomes/chr{n}.fa.gz",
    "https://ftp.ensembl.org/pub/current_fasta/homo_sapiens/dna/Homo_sapiens.GRCh38.dna.chromosome.{n}.fa.gz",
]

COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def _download(chrom: str, gz: Path) -> None:
    n = chrom.removeprefix("chr")
    errors = []
    for url in MIRRORS:
        for attempt in range(2):
            try:
                print(f"Downloading {chrom} from {url.split('/')[2]} ...")
                urllib.request.urlretrieve(url.format(n=n), gz)
                return
            except Exception as e:  # network errors differ by host; try the next one
                errors.append(f"{url.split('/')[2]}: {e}")
                time.sleep(3)
    raise RuntimeError(f"Could not download {chrom} from any mirror:\n" + "\n".join(errors))


def fetch_chromosome(chrom: str, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    fa = cache / f"{chrom}.fa"
    if fa.exists():
        return fa
    gz = cache / f"{chrom}.fa.gz"
    if not gz.exists():
        _download(chrom, gz)
    write_named_fasta(gz, fa, chrom)
    gz.unlink()
    return fa


def write_named_fasta(gz: Path, fa: Path, chrom: str) -> None:
    """Decompress, naming the sequence `chrom` whatever header the mirror used."""
    with gzip.open(gz, "rt") as src, open(fa, "w") as dst:
        first = src.readline()
        if not first.startswith(">"):
            raise ValueError(f"{gz} is not a FASTA file")
        dst.write(f">{chrom}\n")
        shutil.copyfileobj(src, dst)


def windows(fasta, chrom: str, pos: int, ref: str, alt: str, width: int) -> tuple[str, str] | None:
    """Return (ref_window, alt_window) centered on a 1-based position, or None if the
    reference base does not match (wrong build or bad record)."""
    half = width // 2
    start = pos - 1 - half
    if start < 0:
        return None
    seq = str(fasta[chrom][start:start + width]).upper()
    if len(seq) != width or seq[half] != ref:
        return None
    return seq, seq[:half] + alt + seq[half + 1:]


def reverse_complement(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]
