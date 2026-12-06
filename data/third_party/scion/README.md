# SCION data (vendored)

Functionally tested gain-of-function (GOF) and loss-of-function (LOF) missense variants in
voltage-gated sodium channel genes (SCN1A–SCN11A), with the SCN paralog alignment and
UniProt canonical sequences.

- Source: https://github.com/christianbosselmann/SCION at commit `2ac1384f6c3846b087af082a9ac78f39984b92e7`
- License: MIT (see `LICENSE` here)
- Paper: Boßelmann CM, Hedrich UBS, Lerche H, Pfeifer N (2023). Predicting functional effects of ion
  channel variants using new phenotypic machine learning methods. PLoS Comput Biol 19(3): e1010959.
  https://doi.org/10.1371/journal.pcbi.1010959
- The variant table builds on the systematic literature review in Brunklaus et al. (2022), Brain 145:4275,
  https://doi.org/10.1093/brain/awac006

Files: `gof_lof_variants.csv` (= `data/clean_tbl.csv`), `scn_alignment.csv` (alignment index, per-gene
residue at each column, domain; from `data/SCN_Aligment.xlsx`), `SCN*.fasta`.
Cite both papers in any publication that uses this data.
