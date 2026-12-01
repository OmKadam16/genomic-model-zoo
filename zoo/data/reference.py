"""Reference genome (GRCh38 / hg38) access, one chromosome at a time.

Downloads single chromosomes from UCSC on first use, so a job only pulls what
its genes need (chr2 for SCN1A is ~240 MB unpacked).
"""

from __future__ import annotations

import gzip
import shutil
import urllib.request
from pathlib import Path

UCSC = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/{chrom}.fa.gz"

COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def fetch_chromosome(chrom: str, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    fa = cache / f"{chrom}.fa"
    if fa.exists():
        return fa
    gz = cache / f"{chrom}.fa.gz"
    if not gz.exists():
        print(f"Downloading {chrom} from UCSC ...")
        urllib.request.urlretrieve(UCSC.format(chrom=chrom), gz)
    with gzip.open(gz, "rb") as src, open(fa, "wb") as dst:
        shutil.copyfileobj(src, dst)
    gz.unlink()
    return fa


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
