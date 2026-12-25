import argparse
import json
from pathlib import Path

import numpy as np


def full_weights(result_dir):
    result_dir = Path(result_dir)
    meta = json.loads((result_dir / "chunks" / "chunk_meta.json").read_text(encoding="utf-8"))
    sigma = np.load(result_dir / "svd_results" / "singular_values.npy", allow_pickle=False)
    denominator = int(meta["M_3"]) * int(meta["N"])
    if denominator <= 0:
        raise ValueError("Snapshot dimensions must be positive.")
    weights = np.asarray(sigma, dtype=np.float64)**2 / denominator
    if not np.isfinite(weights).all() or weights.sum() > 1.00001:
        raise ValueError("Invalid snapshot dimensions or weights for the component-normalized ensemble.")
    return weights


def main():
    parser = argparse.ArgumentParser(description="Compute full-ensemble EMT weights from an RMS-normalized snapshot SVD.")
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    weights = full_weights(args.result_dir)
    output = args.result_dir / "svd_results" / "full_weights.npy"
    np.save(output, weights)
    print(f"Saved {output}; retained coverage = {weights.sum():.12g}")


if __name__ == "__main__":
    main()
