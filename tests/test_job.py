import numpy as np

from zoo.data.reference import reverse_complement, windows
from zoo.jobs.train_head import train_head


def test_windows_centered_and_checks_reference():
    seq = "ACGTACGTAC" * 10
    fasta = {"chr1": seq}
    w = windows(fasta, "chr1", 51, seq[50], "T" if seq[50] != "T" else "A", 10)
    assert w is not None
    ref_w, alt_w = w
    assert len(ref_w) == len(alt_w) == 10 and ref_w[5] == seq[50] and alt_w[5] != ref_w[5]
    assert windows(fasta, "chr1", 51, "N", "A", 10) is None  # wrong reference base


def test_fasta_header_renamed_for_ensembl_style(tmp_path):
    import gzip

    from zoo.data.reference import write_named_fasta

    gz = tmp_path / "x.fa.gz"
    with gzip.open(gz, "wt") as fh:
        fh.write(">2 dna:chromosome chromosome:GRCh38:2:1:10:1 REF\nACGTA\nCGTAC\n")
    write_named_fasta(gz, tmp_path / "x.fa", "chr2")
    assert (tmp_path / "x.fa").read_text() == ">chr2\nACGTA\nCGTAC\n"


def test_reverse_complement():
    assert reverse_complement("AACGT") == "ACGTT"


def test_head_learns_signal():
    rng = np.random.default_rng(0)
    n = 300
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, 8))
    X[:, 0] += 2 * y
    split = np.array(["train"] * 200 + ["val"] * 50 + ["test"] * 50)
    _, _, info = train_head(X, y, split)
    assert info["val_auprc"] > 0.8
