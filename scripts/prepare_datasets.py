"""Dataset preparation script for ADAPTIVE-REASON experimental laboratory.

Downloads ONLY compact official benchmarks (MNIST ~11 MB, CIFAR-100 ~169 MB) into
`datasets/` and logs provenance metadata. Intentionally does NOT auto-download
multi-gigabyte datasets such as full DomainNet (~18 GB) to respect storage and
computational constraints; provides explicit manual staging instructions instead.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from adaptive_reason.data.datasets import load_torchvision_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage compact official vision benchmarks.")
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["mnist", "cifar100"],
        choices=["mnist", "cifar100"],
    )
    args = parser.parse_args()
    args.data_root.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, dict] = {}
    for ds_name in args.datasets:
        print(f"Preparing {ds_name} in {args.data_root} ...")
        train_ds = load_torchvision_dataset(ds_name, root=args.data_root, train=True, download=True)
        test_ds = load_torchvision_dataset(ds_name, root=args.data_root, train=False, download=True)
        manifest[ds_name] = {
            "train_samples": len(train_ds),  # type: ignore[arg-type]
            "test_samples": len(test_ds),  # type: ignore[arg-type]
            "staged_utc": datetime.now(timezone.utc).isoformat(),
            "license": (
                "CC BY-SA 3.0 (LeCun, Cortes, Burges)"
                if ds_name == "mnist"
                else "Academic research terms / CC BY 4.0 mirrors (Krizhevsky, 2009)"
            ),
        }
        print(f"  -> OK: train={manifest[ds_name]['train_samples']}, test={manifest[ds_name]['test_samples']}")

    manifest["domainnet_mini"] = {
        "status": "not_downloaded_by_default",
        "reason": "Full DomainNet archives exceed 18 GB; omitted from automated CPU staging. "
        "Stage manually from http://ai.bu.edu/M3SDA/ under datasets/domainnet/ for GPU runs.",
        "license": "Non-profit academic research and educational use only (Peng et al., ICCV 2019).",
    }

    manifest_path = args.data_root / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote dataset manifest to {manifest_path}")


if __name__ == "__main__":
    main()
