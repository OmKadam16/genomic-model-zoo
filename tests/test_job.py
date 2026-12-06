import numpy as np

from zoo.data.reference import reverse_complement, windows
from zoo.jobs.train_head import build_matrix, fold_linear, train_gb, train_logistic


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
    _, info = train_logistic(X, y, split, [], [None])
    assert info["val_auroc"] > 0.8


def _blocks(n=300, seed=1):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    dna = rng.normal(size=(n, 40))
    dna[:, 3] += 1.5 * y
    am = np.stack([np.where(rng.random(n) < 0.5, 0.0, 0.3 + 0.5 * y), np.zeros(n)], axis=1)
    cons = np.eye(8)[rng.integers(0, 8, n)]
    split = np.array(["train"] * 200 + ["val"] * 50 + ["test"] * 50)
    return {"dna": dna, "am": am, "consequence": cons}, y, split


def test_hybrid_logistic_folds_to_one_linear_head():
    blocks, y, split = _blocks()
    X, dna_idx, cols = build_matrix(blocks, ["dna", "am", "consequence"])
    assert len(cols) == X.shape[1] == 40 + 2 + 8 and dna_idx == list(range(40))
    pipe, info = train_logistic(X, y, split, dna_idx, [4, 16])
    w, b = fold_linear(pipe, X.shape[1])
    assert np.allclose(X @ w + b, pipe.decision_function(X), atol=1e-6)
    assert info["pca_k"] in (4, 16)


def test_gb_head_runs():
    blocks, y, split = _blocks()
    X, dna_idx, _ = build_matrix(blocks, ["dna", "am", "consequence"])
    pipe, info = train_gb(X, y, split, dna_idx, pca_k=8)
    assert pipe.predict_proba(X).shape == (len(y), 2) and info["head"] == "gb"
