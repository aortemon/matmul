#!/usr/bin/env python3
"""Генерация эталонных данных для functional-тестов.

Для каждого случая (M, K, N) создаются:
  tests/data/A_<M>_<K>_<N>.bin      — A (M x K), float32, row-major
  tests/data/B_<M>_<K>_<N>.bin      — B (K x N), float32, row-major
  tests/data/C_ref_<M>_<K>_<N>.bin  — C = A @ B, float32, row-major
и общий tests/data/manifest.json.

Запуск: python3 scripts/make_ref.py
"""

from __future__ import annotations

import json
import os

import numpy as np

CASES = [
    (128, 128, 128),
    (256, 256, 256),
    (512, 512, 512),
    (1024, 1024, 1024),
    (127, 129, 131),
    (1, 1, 1),
    (1, 1024, 1024),
    (1024, 1024, 1),
]

SEED = 42
SCALE = 0.01


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_dir = os.path.join(project_dir, "tests", "data")
    os.makedirs(data_dir, exist_ok=True)

    rng = np.random.default_rng(SEED)
    manifest = []

    for M, K, N in CASES:
        # np.random.randn(...) * 0.01 эквивалентно normal(0, 0.01), но
        # используем default_rng для воспроизводимости.
        A = (rng.standard_normal((M, K)).astype(np.float32) * SCALE).astype(
            np.float32
        )
        B = (rng.standard_normal((K, N)).astype(np.float32) * SCALE).astype(
            np.float32
        )
        C = np.ascontiguousarray(A @ B, dtype=np.float32)

        tag = f"{M}_{K}_{N}"
        names = {
            "A": f"A_{tag}.bin",
            "B": f"B_{tag}.bin",
            "C": f"C_ref_{tag}.bin",
        }
        A.tofile(os.path.join(data_dir, names["A"]))
        B.tofile(os.path.join(data_dir, names["B"]))
        C.tofile(os.path.join(data_dir, names["C"]))

        manifest.append(
            {
                "M": M,
                "K": K,
                "N": N,
                "A": names["A"],
                "B": names["B"],
                "C_ref": names["C"],
            }
        )
        print(f"generated {tag}: A {A.shape}, B {B.shape}, C {C.shape}")

    with open(os.path.join(data_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(f"reference data written to {data_dir}")


if __name__ == "__main__":
    main()
