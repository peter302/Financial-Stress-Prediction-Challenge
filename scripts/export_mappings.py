import json
from pathlib import Path

from config.config import TRAIN_PATH, TEST_PATH, CATEGORICAL_COLS
from src.data import load_and_clean_data

train_df, _ = load_and_clean_data(TRAIN_PATH, TEST_PATH)

mappings = {}
for col in CATEGORICAL_COLS:
    if col in train_df.columns:
        values = train_df[col].astype(str).unique()
        mappings[col] = {v: i for i, v in enumerate(values)}

out = Path("artifacts")
out.mkdir(exist_ok=True)
(out / "category_mappings.json").write_text(json.dumps(mappings, indent=2))
print({col: len(m) for col, m in mappings.items()})
