"""Convert the RICC-2010-2 SWF trace into the simulator task-trace schema.

Reads the gzipped Standard Workload Format trace published by the Parallel
Workloads Archive for the RIKEN Integrated Cluster of Clusters, applies
documented cleaning rules, and emits a CSV matching the schema consumed by
``src/workload.py`` (``arrival_time,length,cpus``).

SWF field layout (1-indexed, whitespace-delimited, comment lines start with ``;``):

    1  Job Number
    2  Submit Time              -> arrival_time (seconds from trace start)
    3  Wait Time
    4  Run Time                 -> length (wall-clock seconds)
    5  Number of Allocated Processors
    6  Average CPU Time Used
    7  Used Memory
    8  Requested Number of Processors -> cpus (preferred; fall back to field 5)
    9  Requested Time
    10 Requested Memory
    11 Status (-1 unknown, 0 failed, 1 completed, 2/3 partial, 4 cancelled, 5 other)
    12 User ID
    13 Group ID
    14 Executable (Application) Number
    15 Queue Number
    16 Partition Number
    17 Preceding Job Number
    18 Think Time from Preceding Job

Cleaning rules applied:

* Drop comment lines (``;`` prefix).
* Derive ``cpus = field_8 if field_8 > 0 else field_5``.
* Drop rows with ``run_time <= 0`` (unusable duration).
* Drop rows with ``cpus <= 0`` (no recoverable processor count).
* Drop rows with ``submit_time < 0`` (malformed arrival).
* Stable-sort by ``arrival_time`` to guarantee monotonic arrivals.

Status codes are reported but not filtered in this pass. The simulator's
own short-task filter (``MIN_DURATION_TICKS = 60`` ticks == 300 s) is not
duplicated here; raw trace durations are preserved so downstream
experiments can re-tune the threshold.
"""

from __future__ import annotations

import argparse
import gzip
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


DEFAULT_INPUT = Path("data/raw/ricc/RICC-2010-2.swf.gz")
DEFAULT_OUTPUT = Path("data/ricc-input.csv")


@dataclass
class CleaningReport:
    """Summary of what the converter did, for provenance logging."""

    rows_read: int = 0
    rows_comment: int = 0
    rows_malformed: int = 0
    rows_dropped_nonpositive_runtime: int = 0
    rows_dropped_nonpositive_cpus: int = 0
    rows_dropped_negative_submit: int = 0
    rows_written: int = 0
    status_counts: Counter[int] = None  # type: ignore[assignment]
    max_arrival: float = 0.0
    max_length: float = 0.0
    max_cpus: int = 0
    min_cpus: int = 0
    cpus_from_requested: int = 0
    cpus_from_allocated: int = 0

    def __post_init__(self) -> None:
        if self.status_counts is None:
            self.status_counts = Counter()

    def render(self) -> str:
        lines = [
            "RICC conversion report",
            "----------------------",
            f"Rows read (non-comment):        {self.rows_read}",
            f"Comment lines skipped:          {self.rows_comment}",
            f"Malformed rows skipped:         {self.rows_malformed}",
            f"Dropped (runtime <= 0):         {self.rows_dropped_nonpositive_runtime}",
            f"Dropped (cpus <= 0):            {self.rows_dropped_nonpositive_cpus}",
            f"Dropped (submit < 0):           {self.rows_dropped_negative_submit}",
            f"Rows written:                   {self.rows_written}",
            "",
            f"cpus sourced from field 8 (requested):  {self.cpus_from_requested}",
            f"cpus sourced from field 5 (allocated):  {self.cpus_from_allocated}",
            "",
            f"max arrival_time (s): {self.max_arrival:.0f}",
            f"max length (s):       {self.max_length:.0f}",
            f"cpus range:           {self.min_cpus} .. {self.max_cpus}",
            "",
            "Status code distribution (field 11):",
        ]
        for code, count in sorted(self.status_counts.items()):
            lines.append(f"  status={code:>3}  count={count}")
        return "\n".join(lines)


def _iter_swf_rows(path: Path, report: CleaningReport) -> Iterator[list[str]]:
    """Yield whitespace-split fields for each data row in a gzipped SWF file."""
    with gzip.open(path, mode="rt", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(";"):
                report.rows_comment += 1
                continue
            parts = line.split()
            if len(parts) < 11:
                report.rows_malformed += 1
                continue
            report.rows_read += 1
            yield parts


def convert(input_path: Path, output_path: Path) -> CleaningReport:
    """Convert the RICC SWF file at ``input_path`` to a 3-column CSV at ``output_path``.

    Args:
        input_path: Path to ``RICC-2010-2.swf.gz``.
        output_path: Destination for the cleaned ``arrival_time,length,cpus`` CSV.

    Returns:
        A populated ``CleaningReport`` describing the pass.
    """
    report = CleaningReport()
    cleaned: list[tuple[float, float, int]] = []

    min_cpus_seen: int | None = None
    max_cpus_seen = 0

    for parts in _iter_swf_rows(input_path, report):
        try:
            submit = float(parts[1])
            runtime = float(parts[3])
            alloc = int(float(parts[4]))
            requested = int(float(parts[7]))
            status = int(float(parts[10]))
        except (ValueError, IndexError):
            report.rows_malformed += 1
            continue

        report.status_counts[status] += 1

        if submit < 0:
            report.rows_dropped_negative_submit += 1
            continue
        if runtime <= 0:
            report.rows_dropped_nonpositive_runtime += 1
            continue

        if requested > 0:
            cpus = requested
            report.cpus_from_requested += 1
        elif alloc > 0:
            cpus = alloc
            report.cpus_from_allocated += 1
        else:
            report.rows_dropped_nonpositive_cpus += 1
            continue

        cleaned.append((submit, runtime, cpus))

        if submit > report.max_arrival:
            report.max_arrival = submit
        if runtime > report.max_length:
            report.max_length = runtime
        if cpus > max_cpus_seen:
            max_cpus_seen = cpus
        if min_cpus_seen is None or cpus < min_cpus_seen:
            min_cpus_seen = cpus

    cleaned.sort(key=lambda row: row[0])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out:
        out.write("arrival_time,length,cpus\n")
        for arrival, length, cpus in cleaned:
            out.write(f"{arrival},{length},{cpus}\n")

    report.rows_written = len(cleaned)
    report.max_cpus = max_cpus_seen
    report.min_cpus = 0 if min_cpus_seen is None else min_cpus_seen
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Path to gzipped SWF trace (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Destination CSV (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()

    report = convert(args.input, args.output)
    print(report.render())
    print(f"\nWrote: {args.output}")


if __name__ == "__main__":
    main()
