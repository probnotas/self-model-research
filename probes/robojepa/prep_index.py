"""The official holdout filter (app/robo_jepa/datasets/droid.py) reads a `metadata` column of dataset_index.csv,
which convert_droid.py does not write. Add it (= the episode path) so eval_droid_holdout.ensure_metadata and the
REAL / "setup room" filter work unchanged. Data prep only; no robo_jepa code is modified."""
import sys
import pandas as pd

path = sys.argv[1] + "/dataset_index.csv"
df = pd.read_csv(path)
if "metadata" not in df.columns:
    df["metadata"] = df["path"]
    df.to_csv(path, index=False)
print(f"{path}: {len(df)} episodes, columns {list(df.columns)}")
