"""Детерминированное выделение потока белых вин и подготовка данных LR4."""

import argparse
import urllib.request
from pathlib import Path

import pandas as pd

from src.schema import validate_raw
from src.utils import ensure_parent, load_params


def read_uci(url: str, path: Path) -> pd.DataFrame:
    if not path.exists():
        urllib.request.urlretrieve(url, ensure_parent(path))
    frame = pd.read_csv(path, sep=";")
    frame.columns = frame.columns.str.strip().str.lower().str.replace(" ", "_")
    return validate_raw(frame)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()
    params = load_params()
    cfg = params["monitor"]
    white = read_uci(cfg["white_url"], Path("data/external/winequality-white.csv"))
    # Все совпадающие наборы признаков исключаются до разбиения.
    white = white.drop_duplicates(subset=white.columns.drop("quality").tolist())
    white = white.sample(frac=1, random_state=cfg["holdout_seed"])
    edge = int(len(white) * (1 - cfg["holdout_fraction"]))
    train, stream = white.iloc[:edge], white.iloc[edge:]
    stream.to_csv(ensure_parent("data/stream/white.csv"), index=False)
    print(f"Белые вина: поток {len(stream)}, резерв обучения {len(train)}")
    if args.augment:
        ingest = params["ingest"]
        red = read_uci(ingest["url"], Path(ingest["source"]))
        combined = pd.concat([red, train], ignore_index=True)
        combined = combined.sample(frac=1, random_state=cfg["holdout_seed"])
        combined.to_csv(ensure_parent(params["data"]["raw"]), index=False)
        print(f"Объединённый исходный набор: {len(combined)} строк")


if __name__ == "__main__":
    main()
