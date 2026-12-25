"""Compare the two strategies: one PNG (single seed) and a CSV (many seeds)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np

from lob.sim import SimConfig, run

NAMES = {"naive": "NaiveSymmetricMM", "skew": "InventorySkewMM"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="plotted seed")
    parser.add_argument("--seeds", type=int, default=20, help="seeds in the CSV")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.seeds <= 0:
        parser.error("--seeds must be positive")
    args.out.mkdir(parents=True, exist_ok=True)

    figure, (pnl_axis, inventory_axis) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True
    )
    rows = []
    for seed in range(args.seed, args.seed + args.seeds):
        config = SimConfig(seed=seed, steps=args.steps)
        for key, label in NAMES.items():
            result = run(config, key)
            rows.append({"seed": seed, "strategy": label, **result.summary()})
            if seed == args.seed:
                pnl_axis.plot(result.pnl, label=label, linewidth=1)
                inventory_axis.plot(result.inventory, label=label, linewidth=0.8)

    pnl_axis.set_title(f"Seed {args.seed}: mark-to-fair PnL and inventory")
    pnl_axis.set_ylabel("PnL (ticks)")
    inventory_axis.set_ylabel("inventory (units)")
    inventory_axis.set_xlabel("step")
    for axis in (pnl_axis, inventory_axis):
        axis.grid(alpha=0.3)
        axis.legend(loc="upper left")
    figure.tight_layout()
    figure.savefig(args.out / "comparison.png", dpi=160)

    with open(args.out / "metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"mean +/- std over {args.seeds} seeds")
    for label in NAMES.values():
        print(label)
        for metric in ("final_pnl", "max_drawdown", "mean_abs_inventory"):
            values = np.array([r[metric] for r in rows if r["strategy"] == label])
            print(f"  {metric:<20}{values.mean():>12,.1f} +/- {values.std():,.1f}")
    print(f"wrote {args.out / 'comparison.png'} and {args.out / 'metrics.csv'}")


if __name__ == "__main__":
    main()
