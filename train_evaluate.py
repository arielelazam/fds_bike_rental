"""Offline pipeline: split -> fit -> validate -> freeze -> replay val/test -> save (spec §2, §8).

Owner: Member C

Usage:
    python train_evaluate.py --config config.json

Writes to config["output_dir"] (default: artifacts/):
    predictions.csv, metrics.csv, validation_results.csv, data_audit.csv,
    config.json (frozen: input config + fitted choices + default model),
    models/ (frozen models, preprocessor, baseline table, Bayesian m and S,
             Lasso coefficient path, histogram bins/proportions)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    # 1. data.load_hourly + data.audit                      -> data_audit.csv
    # 2. features.build_raw_features for every observed hour
    # 3. Preprocessor.fit on train rows only, transform all
    # 4. For each model family x grid: fit on train, score MAE on validation
    # 5. Pick best per family, then default model (lowest val MAE, documented tie-break)
    # 6. Lasso path + Ridge history experiment             -> validation_results.csv
    # 7. Freeze & save models/preprocessor                 -> models/
    # 8. Replay validation + test with frozen models       -> predictions.csv, metrics.csv
    raise NotImplementedError(f"pipeline not implemented yet (config keys: {list(config)})")


if __name__ == "__main__":
    main()
