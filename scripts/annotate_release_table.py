"""Write release/scn5a_scores_annotated.csv: the unchanged v7 scores plus transparency columns.

Adds `in_training` (variant is one of the 385 rows the v7 stack was fitted on, taken from the real training list built by
zoo.jobs.train_v6.training_table, never inferred from a score) and `in_locked_holdout` (one of the 88 evaluation variants
that were used to judge and, for v7, to design the model). The original release/scn5a_scores.csv is not touched.
Run from the repo root: python scripts/annotate_release_table.py
"""
import hashlib, json
from pathlib import Path
import pandas as pd
from zoo.jobs.train_v6 import training_table

hp = Path("data/external/scn5a_holdout_009.csv")
bundle = json.load(open("release/bundle.json"))
assert hashlib.sha256(hp.read_bytes()).hexdigest() == bundle["holdout_sha256"], "holdout file changed"
ho = pd.read_csv(hp)
tr = training_table(Path("cache"), ho)
assert len(tr) == bundle["n_train"] == 385, (len(tr), bundle["n_train"])
t = pd.read_csv("release/scn5a_scores.csv", dtype=str)  # keep original number text byte-for-byte
train_ids, ho_ids = set(tr["variant_id"]), set(ho["variant_id"])
assert train_ids <= set(t.variant_id) and ho_ids <= set(t.variant_id) and not (train_ids & ho_ids)
t["in_training"] = t.variant_id.isin(train_ids)
t["in_locked_holdout"] = t.variant_id.isin(ho_ids)
t.to_csv("release/scn5a_scores_annotated.csv", index=False)
print(len(t), int(t.in_training.sum()), int(t.in_locked_holdout.sum()))
