#!/usr/bin/env python3
"""Select one globally locked backend from validated profile bake-off logs."""

from __future__ import annotations

import argparse
import csv
import math
import re
from datetime import datetime, timezone
from pathlib import Path


PROFILE_LINE = re.compile(
    r"^\[(?:CANS-PROFILE|PROFILE)\]\s+(.*?)\s+"
    r"([+\-0-9.EeDd]+)\s+([+\-0-9.EeDd]+)\s+([+\-0-9.EeDd]+)\s*$"
)


def number(value: str) -> float:
    return float(value.replace("D", "E").replace("d", "e"))


def transpose_rankmax(log: Path) -> float:
    total = 0.0
    hits = 0
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        match = PROFILE_LINE.match(line)
        if not match:
            continue
        label = match.group(1).lower()
        if "cudecomp" not in label or "transpose" not in label and "xtoy" not in label and "ytox" not in label:
            continue
        value = number(match.group(4))
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"invalid profile time in {log}")
        total += value
        hits += 1
    if hits == 0:
        raise ValueError(f"no cuDecomp transpose rank-max phases in {log}")
    return total


def geometric_mean(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot score an empty value list")
    return math.exp(sum(math.log(max(value, 1.0e-15)) for value in values) / len(values))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--points", required=True)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    points = [int(item) for item in args.points.replace(",", " ").split()]
    candidates = args.candidates.replace(",", " ").split()
    rows: list[dict[str, object]] = []
    scores: dict[str, list[float]] = {candidate: [] for candidate in candidates}
    valid: dict[str, bool] = {candidate: True for candidate in candidates}

    for np in points:
        for backend in candidates:
            case = args.root / f"np{np}" / "backend" / backend
            row: dict[str, object] = {"np": np, "backend": backend}
            try:
                if not (case / "PROFILE_COMPLETED").is_file():
                    raise ValueError("PROFILE_COMPLETED missing")
                cans = transpose_rankmax(case / "cans/profile/solver.log")
                pascal = transpose_rankmax(case / "pascal/profile/solver.log")
                combined = cans + pascal
                scores[backend].append(combined)
                row.update(
                    status="PASS",
                    cans_transpose_rankmax_sum_s=cans,
                    pascal_transpose_rankmax_sum_s=pascal,
                    combined_transpose_rankmax_sum_s=combined,
                    detail="",
                )
            except (OSError, ValueError) as exc:
                valid[backend] = False
                row.update(
                    status="FAIL",
                    cans_transpose_rankmax_sum_s="",
                    pascal_transpose_rankmax_sum_s="",
                    combined_transpose_rankmax_sum_s="",
                    detail=str(exc),
                )
            rows.append(row)

    eligible = [candidate for candidate in candidates if valid[candidate] and len(scores[candidate]) == len(points)]
    if not eligible:
        print("[FAIL] No backend passed correctness and profile parsing at every representative point.")
        return 1
    aggregate = {candidate: geometric_mean(scores[candidate]) for candidate in eligible}
    selected = min(eligible, key=lambda candidate: (aggregate[candidate], candidates.index(candidate)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "status=LOCKED\n"
        f"backend={selected}\n"
        f"representative_points={','.join(map(str, points))}\n"
        f"candidates={','.join(candidates)}\n"
        "selection_metric=geometric_mean_of_combined_CaNS_and_PaScaL_rankmax_cuDecomp_transpose_phase_sums\n"
        f"score_seconds={aggregate[selected]:.16e}\n"
        f"selected_utc={datetime.now(timezone.utc).isoformat()}\n"
        f"bakeoff_root={args.root.resolve()}\n",
        encoding="utf-8",
    )
    csv_path = args.root / "backend_bakeoff.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[PASS] backend locked: {selected} (score={aggregate[selected]:.6e} s)")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
