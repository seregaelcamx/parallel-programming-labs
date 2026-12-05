"""Run the Stanford sqrt experiments and save measurements, plots and host details."""

import argparse
import csv
import io
import os
import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CASES = ("random", "best", "worst")


def positive(value: str) -> int:
    """Parse a positive CLI integer."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def measure(n: int, case: str, repeat: int) -> dict[str, str]:
    """Run all kernels on identical values and read their verified summary."""
    command = [str(ROOT / "sqrt"), "--size", str(n), "--case", case,
               "--repeat", str(repeat), "--csv"]
    result = subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE)
    row, = csv.DictReader(io.StringIO(result.stdout))
    if row["verification"] != "OK":
        raise RuntimeError(f"Verification failed for {case}, N={n}")
    return row


def save_plot(rows: list[dict[str, str]], dest: Path) -> None:
    """Show scaling on random input and separate SIMD and multicore speedups."""
    fig, (times, speedups) = plt.subplots(1, 2, figsize=(12.5, 5.4),
                                          constrained_layout=True)
    random_rows = [row for row in rows if row["case"] == "random"]
    sizes = [int(row["n"]) for row in random_rows]
    for key, label in (("serial", "C++"), ("ispc", "ISPC"),
                       ("tasks", "ISPC + tasks"), ("avx2", "AVX2 вручную")):
        times.plot(sizes, [float(row[f"{key}_min_ms"]) for row in random_rows],
                   marker="o", label=label)
    times.set(xscale="log", yscale="log", title="Случайный вход",
              xlabel="Размер массива N", ylabel="Минимальное время, мс")
    times.set_xticks(sizes, [f"{size:,}".replace(",", " ") for size in sizes],
                     rotation=15)
    times.grid(alpha=0.25)
    times.legend()

    largest = max(sizes)
    full_rows = [row for row in rows if int(row["n"]) == largest]
    labels = [row["case"] for row in full_rows]
    for shift, key, label in ((-0.26, "s_simd", "SIMD"), (0, "s_cores", "Ядра"),
                              (0.26, "s_total", "Общее")):
        speedups.bar([i + shift for i in range(len(labels))],
                     [float(row[key]) for row in full_rows], 0.25, label=label)
    speedups.axhline(1, linestyle="--", color="gray", linewidth=0.9)
    speedups.set_xticks(range(len(labels)), labels)
    speedups.set(title=f"Состав ускорения при N = {largest:,}".replace(",", " "),
                 ylabel="Ускорение, раз")
    speedups.grid(axis="y", alpha=0.25)
    speedups.legend()
    fig.savefig(dest, dpi=160)
    plt.close(fig)


def host_info() -> str:
    """Record host details and versions of the default build tools."""
    lines = [platform.platform(), platform.freedesktop_os_release()["PRETTY_NAME"],
             f"Available logical CPUs (affinity): {len(os.sched_getaffinity(0))}"]
    for command in (["lscpu"], ["g++", "--version"], ["ispc", "--version"],
                    ["make", "--version"]):
        info = subprocess.run(command, capture_output=True, text=True, check=False)
        lines.extend(["", "$ " + " ".join(command), (info.stdout or info.stderr).strip()])
        if command == ["lscpu"] and info.returncode:
            cpu = Path("/proc/cpuinfo").read_text().partition("\n\n")[0]
            lines.extend(["/proc/cpuinfo (first logical CPU)", cpu])
    return "\n".join(lines) + "\n"


def main() -> None:
    """Generate all files from a single series of runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=positive,
                        default=[1_000_000, 5_000_000, 20_000_000])
    parser.add_argument("--repeat", type=positive, default=3)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if not (ROOT / "sqrt").is_file():
        parser.error("build ./sqrt with make first")

    rows = []
    for size in sorted(set(args.sizes)):
        for case in CASES:
            print(f"Running {case}, N={size:,} ...", flush=True)
            row = measure(size, case, args.repeat)
            rows.append(row)
            print(f"  OK   SIMD {float(row['s_simd']):.2f}x   "
                  f"cores {float(row['s_cores']):.2f}x   "
                  f"total {float(row['s_total']):.2f}x", flush=True)

    dest = args.out_dir.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as temp:
        staging = Path(temp)
        with (staging / "bench.csv").open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        save_plot(rows, staging / "bench.png")
        (staging / "environment.txt").write_text(host_info(), encoding="utf-8")
        for name in ("bench.csv", "bench.png", "environment.txt"):
            (staging / name).replace(dest / name)
    print(f"Saved bench.csv, bench.png and environment.txt in {dest}")


if __name__ == "__main__":
    main()
