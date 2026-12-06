# SCN5A locked holdout for spec 009
`scn5a_holdout_009.csv`: 88 variants (33 LoF, 55 not), whole 20-residue blocks, built by
`scripts/make_holdout_009.py` (seed 20261205). sha256 985e95d6fc24ca5c5b47a1f9129b23f9fdb7af25413240371d402d233cedfd98.
Never train or tune on it. The v6 job refuses to run if the file changes.
Columns: variant_id, aa_pos, aa1, aa2, block, lof (1 = LoF), value (Kroncke peak current fraction or APC Z), label_source.
