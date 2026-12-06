# gnomAD v4.1 SCN5A missense allele counts (vendored)

`scn5a_gnomad_v41_missense.csv`: one row per amino-acid change seen at least once (allele count > 0), summed over
exomes and genomes and over nucleotide changes that give the same protein change.
- Source: gnomAD v4.1 (GRCh38), public GraphQL API (https://gnomad.broadinstitute.org/api), gene SCN5A, fetched 2026-12-06.
- Columns: `variant` (one-letter, MANE Select numbering) and `ac` (allele count). Median allele number about 1.46 million.
- Numbering: MANE Select lacks Gln1077 of the UniProt canonical (Q14524), so positions >= 1077 are UniProt - 1.
  `zoo/data/scn5a_feats.py` shifts them and checks the wild-type residue against the canonical sequence (6 rows dropped).
- Licence: CC0 1.0. Cite Karczewski et al. 2020 Nature and Chen et al. 2024 Nature (gnomAD v4), and link the browser.
