# Executive summary: independent audit of SCN5A LoF v7

Audit-owned numbers; no model, release or locked file was changed. Inputs were stored per-variant member scores, not a re-run of GPU forward passes.

**Bottom line:** the published results are accurate and honestly hedged, but the evidence is thin: a statistical tie with AlphaMissense on 88 variants.

Key findings
1. Published AUROCs reproduce exactly (0.862 / 0.844 / 0.770).
2. No exact, position or 20-residue-block leakage; hash matches. But 64 of 88 held-out variants have a training residue within 12 A, the holdout was reused for v6 and v7, and it comes from the training labs.
3. Stack vs AlphaMissense: +0.017, DeLong p = 0.61; the test could only detect about 0.10.
4. AlphaMissense carries the model (permutation drop 0.27; AUROC 0.63 without it); six of nine members add nothing measurable.
5. The model's own <= 0.5 LoF call finds 7 of 33 LoF variants (21% sensitivity) at 100% specificity.
6. `fraction_normal_current` is compressed and not a calibrated probability; Spearman 0.52, R2 0.24.
7. On the APC labels AlphaMissense alone (0.921) beats the stack (0.850); the reverse holds on literature labels.
8. Engineering: one malformed token makes the MCP lookup fail for every variant in the batch.
9. No independent external dataset was available; none was invented.

Recommended: fix wording and the binary call, add `in_training`, harden batch errors, then validate on genuinely new data. See RECOMMENDED_NEXT_STEPS.md. Post-ready on LinkedIn with the framing in LINKEDIN_READINESS_REPORT.md.
