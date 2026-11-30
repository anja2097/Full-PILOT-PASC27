#!/usr/bin/env python3
"""Full-PILOT artifact result parser.

Scans a results directory produced by reproduce.sh, extracts per-benchmark and
per-stage metrics from each .log file, writes two CSV files and prints a speedup
table with geometric means.

Usage:
    python artifact/parse_results.py <results_directory>

Output:
    <results_directory>/summary.csv  — one row per benchmark
    <results_directory>/stages.csv   — one row per benchmark and pipeline stage
    Console tables and statistics

Requires only the Python standard library (no external dependencies).
"""
from __future__ import annotations

import csv
import math
import re
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Regex patterns matching the exact logger output of translator/
# ---------------------------------------------------------------------------
_RE_MODE         = re.compile(r"Pipeline mode:\s+(\S+)\s+→\s+(\S+)")
_RE_MODEL        = re.compile(r"^\s+Model:\s+(\S+)")
_RE_STAGE        = re.compile(r"^\s+Stage\s+\d+/\d+:\s+(\S+)\s+\[profile:")
_RE_TIMES        = re.compile(r"^\s+Execution times — (\S+) \(median of \d+ runs\)")
_RE_ITERATION    = re.compile(r"Compiled(?: and verified)? successfully on iteration (\d+)")
_RE_KERNEL_MS    = re.compile(r"^\s+Kernel:\s+([\d.]+) ms")
_RE_NOT_ACCEPTED = re.compile(r"^\s+Kernel:\s+n\.d\.")
_RE_PROCESS_MS   = re.compile(r"^\s+Process time \(startup, init and communication\):\s+([\d.]+) ms")
_RE_VS_SERIAL    = re.compile(r"^\s+Speedup vs serial:\s+([\d.]+)x\s*$")
_RE_VS_PREVIOUS  = re.compile(r"^\s+Speedup vs previous stage \(\S+\):\s+([\d.]+)x\s*$")
_RE_PIPE_FAILED  = re.compile(r"\[ERROR\] Pipeline '.*' failed at stage \d+ \(([^)]+)\)")
_RE_ERROR        = re.compile(r"^\[ERROR\] ")
_RE_TIMEOUT      = re.compile(r"\[ERROR\] Benchmark time limit reached")
_RE_FINAL        = re.compile(r"^\s+Correctness check\s*$")
_RE_VERIFIED_OK   = re.compile(r"within tolerance|Identical output")
_RE_VERIFIED_FAIL = re.compile(r"outside tolerance|stdout differs")
_RE_SPEEDUP      = re.compile(r"^\s+Speedup:\s+([\d.]+)x")
_RE_MEDIAN       = re.compile(r"^\s+(\S+)\s+\(median of \d+\):\s+([\d.]+) ms")
_RE_TOTAL_COST   = re.compile(r"^\s+Total cost:\s+(?:N/A\s+\(known partial: )?\$([\d.]+)")

SUMMARY_FIELDS = [
    "benchmark", "pipeline", "model", "status", "completed", "verified",
    "failed_stage", "opt_stages_accepted", "opt_stages_run",
    "speedup_kernel", "speedup_wall", "cost_usd", "cost_is_partial",
]
STAGE_FIELDS = [
    "benchmark", "pipeline", "stage", "accepted", "iterations",
    "kernel_ms", "process_ms", "speedup_vs_serial", "speedup_vs_previous",
]


def _parse_final_section(lines: list[str]) -> tuple[bool | None, float | None, float | None]:
    """Return (verified, kernel speedup, process speedup) of the final binary."""
    verified: bool | None = None
    speedup_kernel: float | None = None
    medians: list[float] = []
    section = ""

    for line in lines:
        title = line.strip()
        if title == "Kernel":
            section = "kernel"
            continue
        if title.startswith("Process time (startup"):
            section = "process"
            continue
        if title.startswith(("Timing evolution", "LLM metrics")):
            break
        if _RE_VERIFIED_FAIL.search(line):
            verified = False
        elif verified is None and _RE_VERIFIED_OK.search(line):
            verified = True
        if section == "kernel":
            match = _RE_SPEEDUP.match(line)
            if match:
                speedup_kernel = float(match.group(1))
        elif section == "process":
            match = _RE_MEDIAN.match(line)
            if match:
                medians.append(float(match.group(2)))

    # The process section lists the serial median first, then the translated one.
    speedup_wall = None
    if len(medians) >= 2 and medians[1] > 0:
        speedup_wall = round(medians[0] / medians[1], 2)
    return verified, speedup_kernel, speedup_wall


def parse_log(log_path: Path) -> tuple[dict, list[dict]]:
    """Parse a single .log file into (benchmark summary, stage rows)."""
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()

    summary: dict = dict.fromkeys(SUMMARY_FIELDS)
    summary.update(benchmark=log_path.stem, completed=False, status="error")

    stages: dict[str, dict] = {}
    current: str | None = None     # stage being translated or optimised
    timing: str | None = None      # stage whose timing block is being read
    final_start: int | None = None
    timed_out = False

    def stage(name: str) -> dict:
        if name not in stages:
            row = dict.fromkeys(STAGE_FIELDS)
            row.update(benchmark=log_path.stem, stage=name)
            stages[name] = row
        return stages[name]

    for index, line in enumerate(lines):
        if match := _RE_MODE.search(line):
            summary["pipeline"] = match.group(2)
        elif summary["model"] is None and (match := _RE_MODEL.match(line)):
            summary["model"] = match.group(1)
        elif match := _RE_STAGE.match(line):
            current, timing = match.group(1), None
            stage(current)
        elif match := _RE_TIMES.match(line):
            timing = match.group(1)
            stage(timing)["accepted"] = True
        elif current and (match := _RE_ITERATION.search(line)):
            stage(current)["iterations"] = int(match.group(1))
        elif match := _RE_PIPE_FAILED.search(line):
            summary["failed_stage"] = match.group(1)
        elif _RE_TIMEOUT.search(line):
            timed_out = True
        elif _RE_ERROR.match(line):
            timing = None
        elif _RE_FINAL.match(line):
            final_start, timing = index, None
        elif match := _RE_TOTAL_COST.match(line):
            summary["cost_usd"] = float(match.group(1))
            summary["cost_is_partial"] = "partial" in line
        elif timing:
            row = stage(timing)
            if _RE_NOT_ACCEPTED.match(line):
                row["accepted"] = False
            for field, pattern in (
                ("kernel_ms", _RE_KERNEL_MS),
                ("process_ms", _RE_PROCESS_MS),
                ("speedup_vs_serial", _RE_VS_SERIAL),
                ("speedup_vs_previous", _RE_VS_PREVIOUS),
            ):
                if match := pattern.match(line):
                    row[field] = float(match.group(1))
            if "finished. Continuing with the next stage" in line or "Verification: serial vs" in line:
                timing = None

    rows = list(stages.values())
    for row in rows:
        row["pipeline"] = summary["pipeline"]

    opt_rows = [r for r in rows if r["stage"].lower().startswith("opt") and r["accepted"] is not None]
    summary["opt_stages_run"] = len(opt_rows)
    summary["opt_stages_accepted"] = sum(1 for r in opt_rows if r["accepted"])

    if final_start is not None:
        verified, kernel, wall = _parse_final_section(lines[final_start:])
        if verified is not None:
            summary.update(
                completed=True, verified=verified,
                speedup_kernel=kernel, speedup_wall=wall,
                status="ok" if verified else "verify_fail",
            )

    if not summary["completed"]:
        if timed_out:
            summary["status"] = "timeout"
        elif summary["failed_stage"]:
            summary["status"] = "stage_fail"

    return summary, rows


def scan_directory(results_dir: Path) -> tuple[list[dict], list[dict]]:
    """Find all .log files and parse them."""
    summaries: list[dict] = []
    stage_rows: list[dict] = []
    for log_path in sorted(results_dir.rglob("*.log")):
        try:
            summary, rows = parse_log(log_path)
        except Exception as exc:
            print(f"[WARN] Could not parse {log_path}: {exc}", file=sys.stderr)
            continue
        summaries.append(summary)
        stage_rows.extend(rows)
    return summaries, stage_rows


def write_csv(rows: list[dict], fieldnames: list[str], out_path: Path) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _geomean(values: list[float]) -> float | None:
    positive = [v for v in values if v and v > 0]
    if not positive:
        return None
    return math.exp(sum(math.log(v) for v in positive) / len(positive))


def _final_cell(summary: dict) -> str:
    if summary["status"] == "stage_fail":
        return "F"
    if summary["status"] == "timeout":
        return "T"
    if summary["status"] == "error":
        return "E"
    if summary["status"] == "verify_fail":
        return "X"
    if summary["speedup_kernel"] is not None:
        return f"{summary['speedup_kernel']:.2f}"
    return "done"


def print_pipeline_table(summaries: list[dict], stage_rows: list[dict], pipeline: str) -> None:
    """Print speedup vs serial per benchmark and stage for one pipeline."""
    subset = [s for s in summaries if (s["pipeline"] or "unknown") == pipeline]
    stage_names = pipeline.split("-") if pipeline != "unknown" else []
    lookup = {(r["benchmark"], r["pipeline"], r["stage"]): r for r in stage_rows}

    bw = max(len(s["benchmark"]) for s in subset) + 2
    widths = [max(len(n), 7) + 2 for n in stage_names + ["Final"]]
    header = f"  {'Benchmark':<{bw}}" + "".join(
        f"{n:>{w}}" for n, w in zip(stage_names + ["Final"], widths)
    )
    sep = "  " + "-" * (len(header) - 2)

    print(f"\n  Pipeline: {pipeline}   (speedup vs serial, kernel time)")
    print(header)
    print(sep)
    for summary in subset:
        text = f"  {summary['benchmark']:<{bw}}"
        for name, width in zip(stage_names, widths):
            row = lookup.get((summary["benchmark"], summary["pipeline"], name))
            if row is None or row["accepted"] is None:
                cell = "-"
            elif not row["accepted"]:
                cell = "n.d."
            elif row["speedup_vs_serial"] is not None:
                cell = f"{row['speedup_vs_serial']:.2f}"
            else:
                cell = "?"
            text += f"{cell:>{width}}"
        print(text + f"{_final_cell(summary):>{widths[-1]}}")
    print(sep)
    print("  Legend: n.d. = Opt* stage kept its input  |  - = not reached")
    print("          F = stage fail  |  X = verify fail  |  T = time limit  |  E = other error")


def print_overall(summaries: list[dict]) -> None:
    total = len(summaries)
    completed = sum(1 for s in summaries if s["completed"])
    verified = sum(1 for s in summaries if s["verified"])
    speedups = [s["speedup_kernel"] for s in summaries if s["verified"] and s["speedup_kernel"]]
    geomean = _geomean(speedups)

    print(f"\n\n  Overall: {completed}/{total} completed  |  {verified}/{total} verified", end="")
    if geomean:
        print(f"  |  geometric mean final kernel speedup: {geomean:.2f}x")
    else:
        print()

    costs = [s["cost_usd"] for s in summaries if s["cost_usd"] is not None]
    if costs:
        partial = len(costs) < total or any(s["cost_is_partial"] for s in summaries)
        note = "  (lower bound: some runs did not report their full cost)" if partial else ""
        print(f"  Reported LLM cost: ${sum(costs):.4f}{note}")


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python artifact/parse_results.py <results_directory>")
        sys.exit(0 if sys.argv[1:] and sys.argv[1] in ("-h", "--help") else 1)

    results_dir = Path(sys.argv[1])
    if not results_dir.is_dir():
        print(f"[ERROR] Not a directory: {results_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Scanning {results_dir} ...")
    summaries, stage_rows = scan_directory(results_dir)

    if not summaries:
        print("[WARN] No .log files found.", file=sys.stderr)
        sys.exit(0)

    summary_path = results_dir / "summary.csv"
    write_csv(summaries, SUMMARY_FIELDS, summary_path)
    print(f"Summary CSV written: {summary_path}  ({len(summaries)} benchmarks)")
    stages_path = results_dir / "stages.csv"
    write_csv(stage_rows, STAGE_FIELDS, stages_path)
    print(f"Stage CSV written:   {stages_path}  ({len(stage_rows)} stages)")

    for pipeline in sorted({s["pipeline"] or "unknown" for s in summaries}):
        print_pipeline_table(summaries, stage_rows, pipeline)

    print_overall(summaries)


if __name__ == "__main__":
    main()
