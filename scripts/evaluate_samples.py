"""Run manifest-driven DSen2-CR evaluation on a small local sample subset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluation.multisample import evaluate_manifest
from src.inference.dsen2_cr_adapter import DEFAULT_DSEN2_CR_CHECKPOINT


def main() -> int:
    """Parse options and execute evaluation without downloading data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="CSV declaring paired sample paths and IDs")
    parser.add_argument("--output-dir", required=True, type=Path, help="Fresh ignored output directory")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_DSEN2_CR_CHECKPOINT)
    parser.add_argument("--device", default="cpu", help="Torch device; defaults to CPU")
    parser.add_argument("--data-range", type=float, default=10000.0)
    parser.add_argument("--visual-samples", type=int, default=3)
    args = parser.parse_args()
    summary = evaluate_manifest(
        args.manifest,
        args.output_dir,
        checkpoint_path=args.checkpoint,
        device=args.device,
        data_range=args.data_range,
        visual_sample_count=args.visual_samples,
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if summary["failed_samples"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
