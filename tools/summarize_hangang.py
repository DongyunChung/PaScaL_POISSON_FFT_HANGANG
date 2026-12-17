#!/usr/bin/env python3
"""Summarize Hangang strong/weak scaling results with minimum-fit baselines."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path


CANS_PERF = re.compile(
    r"\[CANS-PERF\]\s+Steady-state average\s+"
    r"([+\-0-9.EeDd]+)\s+([+\-0-9.EeDd]+)\s+([+\-0-9.EeDd]+)"
)
PASCAL_PERF = re.compile(
    r"\[PERF\]\s+Steady-state average\s+"
    r"([+\-0-9.EeDd]+)\s+([+\-0-9.EeDd]+)\s+([+\-0-9.EeDd]+)"
)
CANS_RMS = re.compile(
    r"\[CANS-CORRECTNESS\] RMS error against analytic solution:\s*([+\-0-9.EeDd]+)"
)
PASCAL_RMS = re.compile(r"RMS error against analytic solution:\s*([+\-0-9.EeDd]+)")

CORE_PROBLEMS = ("strong512", "strong1024", "weak256", "weak512")
OPTIONAL_PROBLEMS = ("strong2048",)
STRONG_FIELDS = [
    "problem",
    "NP",
    "nodes",
    "np2",
    "np3",
    "global_grid",
    "local_grid",
    "backend",
    "CaNS_repeat1_rankmax_avg",
    "CaNS_repeat2_rankmax_avg",
    "CaNS_repeat3_rankmax_avg",
    "CaNS_median_sec",
    "CaNS_speedup",
    "CaNS_efficiency",
    "PaScaL_repeat1_rankmax_avg",
    "PaScaL_repeat2_rankmax_avg",
    "PaScaL_repeat3_rankmax_avg",
    "PaScaL_median_sec",
    "PaScaL_speedup",
    "PaScaL_efficiency",
    "PaScaL_over_CaNS_speed_ratio",
    "CaNS_RMS",
    "PaScaL_RMS",
    "validation",
]
WEAK_FIELDS = STRONG_FIELDS[:8] + [
    "global_cells",
    "local_cells_per_gpu",
] + STRONG_FIELDS[8:14] + ["CaNS_weak_efficiency"] + STRONG_FIELDS[14:20] + [
    "PaScaL_weak_efficiency"
] + STRONG_FIELDS[20:]


def number(value: str) -> float:
    return float(value.replace("D", "E").replace("d", "e"))


def final_match(path: Path, pattern: re.Pattern[str]) -> tuple[float, ...]:
    text = path.read_text(encoding="utf-8", errors="replace")
    matches = pattern.findall(text)
    if not matches:
        raise ValueError(f"marker missing: {path}")
    match = matches[-1]
    if isinstance(match, str):
        return (number(match),)
    return tuple(number(item) for item in match)


def repeats(case_dir: Path, solver: str, pattern: re.Pattern[str]) -> list[float]:
    values = []
    for log in sorted((case_dir / solver / "perf").glob("repeat_*/solver.log")):
        values.append(final_match(log, pattern)[2])
    return values


def blank_row(config: dict[str, object], validation: str) -> dict[str, object]:
    row: dict[str, object] = {
        "problem": config["problem"],
        "NP": config["np"],
        "nodes": config["nodes"],
        "np2": config["np2"],
        "np3": config["np3"],
        "global_grid": config["global_grid"],
        "local_grid": config["local_grid"],
        "backend": config["backend"],
        "global_cells": config["global_cells"],
        "local_cells_per_gpu": config["local_cells_per_gpu"],
        "validation": validation,
    }
    for field in set(WEAK_FIELDS) - set(row):
        row[field] = ""
    return row


def collect_problem(problem_dir: Path, problem: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for case_dir in sorted(problem_dir.glob("np*"), key=lambda path: int(path.name[2:])):
        config_path = case_dir / "case_config.json"
        if not config_path.is_file():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if (case_dir / "CASE_NOT_FIT").is_file():
            rows.append(blank_row(config, "NOT_FIT"))
            continue
        if not (case_dir / "CASE_COMPLETED").is_file():
            rows.append(blank_row(config, "INCOMPLETE"))
            continue
        try:
            cans = repeats(case_dir, "cans", CANS_PERF)
            pascal = repeats(case_dir, "pascal", PASCAL_PERF)
            if len(cans) != 3 or len(pascal) != 3:
                raise ValueError("official result requires exactly three repeats")
            cans_rms = final_match(case_dir / "cans/perf/repeat_3/solver.log", CANS_RMS)[0]
            pascal_rms = final_match(case_dir / "pascal/perf/repeat_3/solver.log", PASCAL_RMS)[0]
            if any(not math.isfinite(value) or value <= 0.0 for value in cans + pascal):
                raise ValueError("non-finite or non-positive timing")
            if not math.isfinite(cans_rms) or not math.isfinite(pascal_rms):
                raise ValueError("non-finite RMS")
            row = blank_row(config, "PASS")
            for index, value in enumerate(cans, start=1):
                row[f"CaNS_repeat{index}_rankmax_avg"] = value
            for index, value in enumerate(pascal, start=1):
                row[f"PaScaL_repeat{index}_rankmax_avg"] = value
            row["CaNS_median_sec"] = statistics.median(cans)
            row["PaScaL_median_sec"] = statistics.median(pascal)
            row["PaScaL_over_CaNS_speed_ratio"] = (
                float(row["PaScaL_median_sec"]) / float(row["CaNS_median_sec"])
            )
            row["CaNS_RMS"] = cans_rms
            row["PaScaL_RMS"] = pascal_rms
            rows.append(row)
        except (OSError, ValueError, IndexError) as exc:
            row = blank_row(config, f"FAIL: {exc}")
            rows.append(row)

    passing = [row for row in rows if row["validation"] == "PASS"]
    if passing:
        baseline = min(passing, key=lambda row: int(row["NP"]))
        np0 = int(baseline["NP"])
        cans0 = float(baseline["CaNS_median_sec"])
        pascal0 = float(baseline["PaScaL_median_sec"])
        for row in passing:
            np = int(row["NP"])
            cans_speedup = cans0 / float(row["CaNS_median_sec"])
            pascal_speedup = pascal0 / float(row["PaScaL_median_sec"])
            row["CaNS_speedup"] = cans_speedup
            row["PaScaL_speedup"] = pascal_speedup
            row["CaNS_efficiency"] = cans_speedup / (np / np0)
            row["PaScaL_efficiency"] = pascal_speedup / (np / np0)
            if problem.startswith("weak"):
                row["CaNS_weak_efficiency"] = cans0 / float(row["CaNS_median_sec"])
                row["PaScaL_weak_efficiency"] = pascal0 / float(row["PaScaL_median_sec"])
    return rows


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def format_value(value: object) -> str:
    if value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.6e}"
    return str(value)


def write_markdown(path: Path, sweep_id: str, all_rows: dict[str, list[dict[str, object]]]) -> None:
    lines = [
        f"# Hangang CaNS vs PaScaL summary — `{sweep_id}`",
        "",
        "Official time: median of three independent rank-max steady-state averages; each repeat uses 5 warm-ups and 20 timed solves.",
        "",
    ]
    for problem in all_rows:
        rows = all_rows[problem]
        passing = [row for row in rows if row["validation"] == "PASS"]
        np0 = min((int(row["NP"]) for row in passing), default=None)
        lines.extend([f"## {problem}", "", f"Common minimum-fit baseline NP0: {np0 if np0 is not None else 'none'}", ""])
        lines.extend(
            [
                "| NP | Global grid | Local grid/GPU | CaNS (s) | PaScaL (s) | PaScaL/CaNS | Validation |",
                "|---:|:---|:---|---:|---:|---:|:---|",
            ]
        )
        for row in rows:
            lines.append(
                "| {NP} | {global_grid} | {local_grid} | {cans} | {pascal} | {ratio} | {validation} |".format(
                    NP=row["NP"],
                    global_grid=row["global_grid"],
                    local_grid=row["local_grid"],
                    cans=format_value(row["CaNS_median_sec"]),
                    pascal=format_value(row["PaScaL_median_sec"]),
                    ratio=format_value(row["PaScaL_over_CaNS_speed_ratio"]),
                    validation=row["validation"],
                )
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize(root: Path, sweep_id: str) -> Path:
    result_root = root / "results_hangang" / sweep_id
    result_root.mkdir(parents=True, exist_ok=True)
    all_rows: dict[str, list[dict[str, object]]] = {}
    # Include every generated strong/weak case family. The prior hard-coded
    # 4+1 problem list silently omitted strong256, weak128 and weak192 from
    # the NP256 campaign summaries.
    problems = sorted(
        (path.name for path in result_root.iterdir()
         if path.is_dir() and re.fullmatch(r"(?:strong|weak)[0-9]+", path.name)),
        key=lambda problem: (not problem.startswith("strong"), int(re.search(r"[0-9]+$", problem).group())),
    )
    for problem in problems:
        rows = collect_problem(result_root / problem, problem)
        all_rows[problem] = rows
        fields = STRONG_FIELDS if problem.startswith("strong") else WEAK_FIELDS
        write_csv(result_root / f"summary_{problem}.csv", fields, rows)
    write_markdown(result_root / "summary_all.md", sweep_id, all_rows)
    return result_root


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--sweep-id", required=True)
    args = parser.parse_args()
    result_root = summarize(args.root.resolve(), args.sweep_id)
    print(f"[PASS] summaries written under {result_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
