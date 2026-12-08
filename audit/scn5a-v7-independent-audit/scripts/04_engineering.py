"""Audit script 4: published-artifact integrity and Python-vs-Rust lookup agreement."""
import json, subprocess, re
from pathlib import Path
import numpy as np, pandas as pd
R = Path("audit/scn5a-v7-independent-audit/results"); out = {}
t = pd.read_csv("release/scn5a_scores.csv"); seq = Path("release/scn5a_seq.txt").read_text().strip()
out["table_rows"] = len(t); out["unique_variant_ids"] = int(t.variant_id.nunique())
out["expected_rows_2016x19"] = len(seq) * 19; out["seq_len"] = len(seq)
m = t.variant.str.extract(r"^([A-Z])(\d+)([A-Z])$"); out["parse_failures"] = int(m.isna().any(axis=1).sum())
out["wt_residue_mismatch"] = int(sum(seq[int(p) - 1] != a for a, p in zip(m[0], m[1])))
out["nan_scores"] = int(t[["lof_score", "fraction_normal_current"]].isna().sum().sum())
out["fraction_range"] = [float(t.fraction_normal_current.min()), float(t.fraction_normal_current.max())]
out["fraction_gt_1_rows"] = int((t.fraction_normal_current > 1).sum())
out["share_called_LoF_by_fraction<=0.5"] = float((t.fraction_normal_current <= .5).mean())
out["distinct_fraction_values"] = int(t.fraction_normal_current.round(8).nunique())
rank_ties = t.lof_score.round(10).nunique(); out["distinct_lof_scores"] = int(rank_ties)
b = json.load(open("release/bundle.json")); out["bundle_keys"] = sorted(b.keys())
out["bundle_members"] = b["members"]; out["bundle_pct_ref_sizes"] = {k: len(v) for k, v in b["pct_ref"].items()}
out["bundle_esm_head_fold_errors"] = {k: v["fold_check_max_abs_err"] for k, v in b["esm_heads"].items()}
# Rust lookup vs the CSV for 2,000 random + the 88 holdout variants, normal and p.Xxx3 spellings
E = "engine/target/release/zoo-engine"; ho = pd.read_csv("data/external/scn5a_holdout_009.csv")
ids = list(t.variant.sample(1500, random_state=1)) + [v.split("p.")[1] for v in ho.variant_id]
bad = 0; checked = 0; tt = t.set_index("variant")
for i in range(0, len(ids), 300):
    chunk = ids[i:i + 300]
    r = subprocess.run([E, "scn5a", "--table", "release/scn5a_scores.csv", "--variants", ",".join(chunk)], capture_output=True, text=True)
    for line in r.stdout.strip().splitlines():
        mm = re.match(r"^(.*?)\t(\S+)\tlof_score=(-?[\d.eE+-]+)\tfraction_normal_current=([\d.eE+-]+)$", line)
        if not mm: bad += 1; continue
        k = mm[2].split("p.")[-1]; row = tt.loc[k]; checked += 1
        if abs(float(mm[3]) - row.lof_score) > 6e-5 or abs(float(mm[4]) - row.fraction_normal_current) > 6e-4: bad += 1
out["rust_vs_csv_checked"], out["rust_vs_csv_mismatch"] = checked, bad
# invalid input handling
beh = {}
for v in ["R1193Q", "X1Z", "K5000A", "A1193Q", "R1193*", "r1193q", "p.Arg1193Gln", "SCN5A:p.R1193Q", "R1193Q ", ""]:
    r = subprocess.run([E, "scn5a", "--table", "release/scn5a_scores.csv", "--variants", v], capture_output=True, text=True)
    beh[repr(v)] = {"exit": r.returncode, "stdout": r.stdout.strip()[:120], "stderr_first_line": r.stderr.strip().splitlines()[0] if r.stderr.strip() else ""}
out["per_input_behaviour"] = beh
mix = subprocess.run([E, "scn5a", "--table", "release/scn5a_scores.csv", "--variants", "R1193Q,R1193*,D372N"], capture_output=True, text=True)
out["one_bad_token_in_a_batch"] = {"exit": mix.returncode, "valid_results_printed": mix.stdout.strip().count("lof_score="), "valid_inputs": 2}
out["output_precision"] = "lof_score printed to 4 decimals, fraction_normal_current to 3 decimals by the Rust CLI (CSV keeps full precision)"
out["note"] = "Rust here is the table lookup (trivially equal). The Rust ESM forward pass was checked separately against stored scores on Kaggle CPU: ESM-2 650M worst 0.0011/0.0007, ESM-1v #1 worst 0.0187/0.0078, 6 and 4 variants (not re-run in this audit)."
json.dump(out, open(R / "engineering_checks.json", "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
