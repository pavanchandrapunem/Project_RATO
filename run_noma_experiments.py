#!/usr/bin/env python3
"""Generate paper Figs. 3-5 from Monte-Carlo NOMA/OMA simulations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
for path in (str(ROOT), str(PKG)):
    if path not in sys.path:
        sys.path.insert(0, path)

from paper_reproduction.config import PaperConfig
from paper_reproduction.noma_studies import run_noma_studies


def main() -> None:
    parser = argparse.ArgumentParser(description="NOMA/OMA experiments for paper Figs. 3-5")
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--config-json", default=None)
    parser.add_argument("--output", default=str(PKG / "paper_results" / "noma_studies"))
    args = parser.parse_args()

    cfg = PaperConfig.from_json(args.config_json) if args.config_json else PaperConfig()
    if args.seed is not None:
        cfg.seed = args.seed
    artifacts = run_noma_studies(cfg, args.output, monte_carlo_trials=args.trials)
    serialisable = {key: str(value) for key, value in artifacts.items()}
    manifest = Path(args.output) / "noma_manifest.json"
    with manifest.open("w", encoding="utf-8") as handle:
        json.dump(serialisable, handle, indent=2)
    print(f"NOMA study manifest: {manifest}")


if __name__ == "__main__":
    main()
