"""Run every simulation block and regenerate all figures and data tables.

Usage:  python scripts/make_all_figures.py --legacy-unvalidated
The recommended order (cheap analytic blocks first, PINN last) follows the plan
of simulation; intermediate ``.npz`` snapshots are written to ``tmp/`` so a run
can be resumed after an interruption.
"""
from __future__ import annotations

import time

import _common as cm
import block1_qmap
import block2_traj
import block3_portraits
import block4_spectrum
import block5_chi
import block6_pinn
import block7_design

ORDER = [
    ("Block 5  (chi vs a0)", block5_chi),
    ("Block 2  (trajectories)", block2_traj),
    ("Block 3  (phase portraits)", block3_portraits),
    ("Block 4  (spectrum)", block4_spectrum),
    ("Block 1  (Q map)", block1_qmap),
    ("Block 7  (design curve)", block7_design),
    ("Block 6  (PINN, slowest)", block6_pinn),
]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Historical, unvalidated reduced-model outputs")
    parser.add_argument("--legacy-unvalidated", action="store_true", help="explicitly run the withdrawn legacy workflow")
    args = parser.parse_args()
    if not args.legacy_unvalidated:
        parser.error("Historical outputs are unvalidated. Use the focused workflow in README.md; pass --legacy-unvalidated only for historical use.")
    print("WARNING: historical unvalidated reduced-model results")
    params = cm.load_params()
    t0 = time.time()
    for name, mod in ORDER:
        print(f"\n=== {name} ===")
        t1 = time.time()
        mod.run(params)
        print(f"    ({time.time() - t1:.1f} s)")
    print(f"\nAll blocks complete in {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
