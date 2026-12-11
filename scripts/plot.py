#!/usr/bin/env python3
"""Построение графиков по results/matmul_bench.csv.

Создаёт в results/plots/:
  plot1_gflops_vs_N.png  — GFLOPS vs N
  plot2_gbs_vs_N.png     — GB/s vs N
  plot3_time_vs_N.png    — time_ms vs N (log Y)
  plot4_omp_speedup.png  — speedup относительно 1 потока vs threads

Запуск: python3 scripts/plot.py
"""

from __future__ import annotations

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

OMP_COLORS = {"omp": "#1f77b4", "omp_vec": "#ff7f0e"}
SCALES = [(512, "small"), (1024, "medium"), (2048, "large")]


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    results_dir = os.path.join(project_dir, "results")
    csv_path = os.path.join(results_dir, "matmul_bench.csv")
    plots_dir = os.path.join(results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    if not os.path.exists(csv_path):
        raise SystemExit(
            f"{csv_path} not found; run ./build/benchmark first"
        )

    df = pd.read_csv(csv_path)
    df["threads"] = df["threads"].fillna(0).astype(int)

    present = [impl for impl in IMPL_ORDER if impl in set(df["impl"])]
    present += sorted(set(df["impl"]) - set(present))

    # Основная сетка записана в CSV раньше, чем строки OMP-масштабируемости,
    # поэтому первая строка для пары (impl, N) — это базовый замер.
    baseline = df.drop_duplicates(subset=["impl", "N"], keep="first")

    def plot_series(column: str, ylabel: str, title: str, path: str,
                    log_y: bool) -> None:
        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        for impl in present:
            sub = baseline[baseline["impl"] == impl].sort_values("N")
            if sub.empty:
                continue
            ax.plot(sub["N"], sub[column], marker="o", linewidth=1.8,
                    label=impl)
        ax.set_xlabel("N (matrix size, N x N x N)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xscale("log", base=2)
        if log_y:
            ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        plt.close(fig)

    plot_series(
        "gflops",
        "Performance (GFLOPS)",
        "Matrix multiplication: GFLOPS vs N",
        os.path.join(plots_dir, "plot1_gflops_vs_N.png"),
        log_y=True,
    )
    plot_series(
        "gbs",
        "Memory bandwidth (GB/s)",
        "Matrix multiplication: GB/s vs N",
        os.path.join(plots_dir, "plot2_gbs_vs_N.png"),
        log_y=True,
    )
    plot_series(
        "time_ms",
        "Time (ms, median of 10 runs)",
        "Matrix multiplication: time vs N",
        os.path.join(plots_dir, "plot3_time_vs_N.png"),
        log_y=True,
    )

    # ------------------------------------------------------------------
    # OMP scaling: speedup относительно 1 потока.
    # ------------------------------------------------------------------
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
            # Если базовый замер выполнен с threads=1, строка
            # масштабируемости для t=1 записана позже — берём последнюю.
            sub = sub.sort_index().drop_duplicates(
                subset=["threads"], keep="last"
            ).sort_values("threads")
            if sub.empty or (sub["threads"] == 1).sum() == 0:
                continue
            t1 = float(sub.loc[sub["threads"] == 1, "time_ms"].iloc[0])
            speedup = t1 / sub["time_ms"]
            ax.plot(sub["threads"], speedup, marker="o", linewidth=1.8,
                    label=f"N={n} ({label})")

        ax.plot([1, 4], [1, 4], linestyle="--", color="gray", linewidth=1,
                label="ideal")
        ax.set_xlabel("OMP threads")
        ax.set_ylabel("Speedup vs 1 thread")
        ax.set_title(f"{impl}: OMP scaling")
        ax.set_xticks([1, 2, 4])
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("OpenMP scaling (relative to 1 thread)")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "plot4_omp_speedup.png"), dpi=300)
    plt.close(fig)

    print(f"plots written to {plots_dir}")


if __name__ == "__main__":
    main()
