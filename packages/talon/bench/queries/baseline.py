# /// script
# requires-python = "==3.13.*"
# dependencies = ["duckdb==1.5.6", "numpy==2.5.3", "polars==1.44.2", "pyarrow==25.0.1"]
# [tool.uv]
# exclude-newer = "2026-10-01T00:00:00Z"
# ///
"""Print DuckDB and Polars timings for comparison with talon on this machine.

WORKLOAD is h2o (its group-by and join questions, SIZE 1e7 or 1e8) or decision
(SIZE is the scale factor, 1 or 10), read from the data generated under DATA.
The CI sizes, 1e6 and 0.1, also run, as a smoke test of the harness.
Each question runs once to warm up, then five times by default.
The run exits nonzero if the machine swapped during a case or the spread
(max - min) / median exceeded 5%.
"""

import argparse
import os
import platform
import re
import statistics
import subprocess
from pathlib import Path

import duckdb
import numpy as np

import decision
import h2o
import h2o_data
from workload import ENGINES, check_engines, check_tables, timed, versions


def swapped_pages() -> int:
    """[swapped_pages ()] is the number of pages the system has swapped in or
    out since it booted."""
    system = platform.system()
    if system == "Darwin":
        vm_stat = subprocess.run(
            ["vm_stat"], capture_output=True, text=True, check=True
        ).stdout
        counts = re.findall(r"^Swap(?:ins|outs):\s+(\d+)", vm_stat, re.MULTILINE)
        return sum(map(int, counts))
    if system == "Linux":
        with open("/proc/vmstat") as vmstat:
            return sum(
                int(value)
                for name, value in map(str.split, vmstat)
                if name in ("pswpin", "pswpout")
            )
    raise SystemExit(f"cannot read swap activity on {system}")


def measure(workload, runs: int) -> list[str]:
    """Print each timing and return the cases rejected for swap or spread."""
    rejected = []
    for engine_class in ENGINES:
        engine = engine_class(workload)
        for question in workload.questions:
            id = f"{workload.id}/{question.name}/{engine.name}"
            before = swapped_pages()
            timed(engine, question)
            times = [timed(engine, question) for _ in range(runs)]
            median = statistics.median(times)
            spread = (max(times) - min(times)) / median
            flag = ""
            if swapped_pages() > before:
                flag = "  swapped"
            elif spread > 0.05:
                flag = "  spread over 5%"
            if flag:
                rejected.append(id + flag)
            print(
                f"{id:<28} median {median:.9g} s  spread {spread:6.1%}{flag}"
                f"  samples (s) {times}",
                flush=True,
            )
        # Free this engine's tables before the next one loads its own.
        del engine
    return rejected


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("workload", choices=["h2o", "decision"])
    parser.add_argument("size")
    parser.add_argument("data", type=Path)
    parser.add_argument("--runs", type=int, default=5, help="samples per case (at least 3)")
    parser.add_argument(
        "--allow-load", action="store_true", help="ignore load for exploratory runs"
    )
    args = parser.parse_args()
    if args.runs < 3:
        raise SystemExit("--runs must be at least 3")
    if args.workload == "h2o":
        workloads = h2o.workloads(args.data, args.size)
        data = f"numpy {np.__version__} · seed {h2o_data.SEED}"
    else:
        workloads = [decision.workload(args.data, args.size)]
        data = f"dbgen of duckdb {duckdb.__version__}"
    for workload in workloads:
        check_tables(workload)
    check_engines()
    cores, average = os.cpu_count(), os.getloadavg()[0]
    if args.allow_load:
        print("--allow-load makes this run ineligible for the release gate.")
    elif average / cores >= 0.5:
        raise SystemExit(
            f"the machine is loaded (1-minute load {average:.1f} on {cores} cores)"
        )
    memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    print(
        f"{platform.node()} · {platform.system()} {platform.release()} · "
        f"{platform.machine()} · {cores} threads · {memory / 2**30:.0f} GiB"
    )
    print(f"Python {platform.python_version()} · {versions()} (engine auto) · {data}")
    rejected = []
    for workload in workloads:
        rejected.extend(measure(workload, args.runs))
    if rejected:
        raise SystemExit("Rejected cases for the release gate\n" + "\n".join(rejected))


if __name__ == "__main__":
    main()
