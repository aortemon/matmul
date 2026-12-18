#!/usr/bin/env python3

from __future__ import annotations

import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

IMPL_ORDER = [
    "naive",
    "omp",
    "omp_vec",
    "cuda_naive",
    "cuda_shared",
    "cuda_regblock",
]

SCALES = [(512, "small"), (1024, "medium"), (2048, "large")]
PHYSICAL_CORES = 6

def save_figure(fig: plt.Figure, filename: str, dirs: list[str]) -> None:
    for directory in dirs:
        os.makedirs(directory, exist_ok=True)
        fig.savefig(os.path.join(directory, filename), dpi=300)

def pow2_label(n: int) -> str:
    return rf"$2^{{{int(round(math.log2(n)))}}}$"

def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    results_dir = os.path.join(project_dir, "results")
    csv_path = os.path.join(results_dir, "matmul_bench.csv")
    plot_dirs = [
        os.path.join(results_dir, "plots"),
        os.path.join(project_dir, "report", "images"),
    ]

    if not os.path.exists(csv_path):
        raise SystemExit(
            f"{csv_path} not found; run ./build/benchmark first"
        )

    df = pd.read_csv(csv_path)
    df["threads"] = df["threads"].fillna(0).astype(int)
    sizes = sorted(int(n) for n in df["N"].unique())

    present = [impl for impl in IMPL_ORDER if impl in set(df["impl"])]
    present += sorted(set(df["impl"]) - set(present))

    baseline = df.drop_duplicates(subset=["impl", "N"], keep="first")

    def plot_series(column: str, ylabel: str, title: str, filename: str,
                    log_y: bool) -> None:
        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        for impl in present:
            sub = baseline[baseline["impl"] == impl].sort_values("N")
            if sub.empty:
                continue
            ax.plot(sub["N"], sub[column], marker="o", markersize=5,
                    linewidth=1.8, label=impl)
        ax.set_xlabel("N (matrix size, N x N x N)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes)
        ax.set_xticklabels([pow2_label(n) for n in sizes])
        ax.minorticks_off()
        if log_y:
            ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        save_figure(fig, filename, plot_dirs)
        plt.close(fig)

    plot_series(
        "gflops",
        "GFLOPS",
        "matmul: GFLOPS vs N",
        "plot1_gflops_vs_N.png",
        log_y=True,
    )
    plot_series(
        "gbs",
        "GB/s",
        "matmul: GB/s vs N",
        "plot2_gbs_vs_N.png",
        log_y=True,
    )
    plot_series(
        "time_ms",
        "time (ms)",
        "matmul: time vs N",
        "plot3_time_vs_N.png",
        log_y=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for ax, impl in zip(axes, ["omp", "omp_vec"]):
        sub_impl = df[df["impl"] == impl]
        if sub_impl.empty:
            ax.set_visible(False)
            continue
        for n, label in SCALES:
            sub = sub_impl[(sub_impl["N"] == n)
                           & (sub_impl["threads"] >= 1)
                           & (sub_impl["threads"] <= 4)]

            sub = sub.sort_index().drop_duplicates(
                subset=["threads"], keep="last"
            ).sort_values("threads")
            if sub.empty or (sub["threads"] == 1).sum() == 0:
                continue
            t1 = float(sub.loc[sub["threads"] == 1, "time_ms"].iloc[0])
            speedup = t1 / sub["time_ms"]
            ax.plot(sub["threads"], speedup, marker="o", markersize=5,
                    linewidth=1.8, label=f"N={n} ({label})")

        ax.plot([1, PHYSICAL_CORES], [1, PHYSICAL_CORES],
                linestyle="--", color="gray", linewidth=1.2, label="ideal")
        ax.set_xlabel("OMP threads")
        ax.set_ylabel("Speedup vs 1 thread")
        ax.set_title(f"{impl}: OpenMP scaling")
        ax.set_xlim(1, PHYSICAL_CORES)
        ax.set_xticks(range(1, PHYSICAL_CORES + 1))
        ax.set_ylim(bottom=0.9)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("matmul: OpenMP speedup vs threads")
    fig.tight_layout()
    save_figure(fig, "plot4_omp_speedup.png", plot_dirs)
    plt.close(fig)

    print("plots written to: " + ", ".join(plot_dirs))

if __name__ == "__main__":
    main()
