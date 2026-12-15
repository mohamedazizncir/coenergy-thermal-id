"""Convertit les batchs .pt en cache NumPy memory-mappé (une seule fois, ≈ 2 min).

Usage :
    uv run python scripts/build_cache.py \
        --raw data/raw/RT2012ITElourd_2Z_m03d02_h08_dur8h_dt2min --cache data/cache
"""

from __future__ import annotations

import argparse
from pathlib import Path

from thermid.data import build_cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, default=Path("data/raw/RT2012ITElourd_2Z_m03d02_h08_dur8h_dt2min")
    )
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    args = parser.parse_args()
    print(f"cache écrit dans {build_cache(args.raw, args.cache)}")


if __name__ == "__main__":
    main()
