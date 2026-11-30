#!/usr/bin/env python3
"""Generate the fixed non-radar synthetic condition-monitoring fallback."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from radardistill.research_pivot.benchmark import (  # noqa: E402
    CYCLES_PER_RUN,
    DATA_SEED,
    LABEL_NAMES,
    N_RUNS,
    SAMPLES_PER_CYCLE,
    SENSOR_NAMES,
    SENSOR_RATES_HZ,
    generate_synthetic_cycles,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/RadarDistill-phase-b/E001/raw/synthetic_sensor_cycles.npz"),
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = generate_synthetic_cycles(DATA_SEED)
    np.savez_compressed(
        args.output,
        signals=data.signals,
        labels=data.labels,
        groups=data.groups,
        sample_ids=data.sample_ids,
    )
    metadata = {
        "source_type": "synthetic_sensor_fallback",
        "generator": "src/radardistill/research_pivot/benchmark.py::generate_synthetic_cycles",
        "seed": DATA_SEED,
        "cycles": int(len(data.labels)),
        "runs": N_RUNS,
        "cycles_per_run": CYCLES_PER_RUN,
        "samples_per_cycle": SAMPLES_PER_CYCLE,
        "sensors": list(SENSOR_NAMES),
        "sampling_rate_hz": SENSOR_RATES_HZ,
        "label_order": LABEL_NAMES,
        "public_uci_result": "NOT_RUN",
    }
    args.output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"generated synthetic raw cycles: {args.output} ({args.output.stat().st_size} bytes)")
    print(f"synthetic metadata: {args.output.with_suffix('.metadata.json')}")


if __name__ == "__main__":
    main()
