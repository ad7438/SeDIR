"""Evaluate saved SeDIR masks against a ground-truth directory."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from utils.eval import measure_pair


def png_paths(directory):
    if not directory.is_dir():
        raise ValueError(f"Directory does not exist: {directory}")
    paths = {p.name: p for p in directory.iterdir() if p.is_file() and p.suffix == ".png"}
    if not paths:
        raise ValueError(f"No PNG files in {directory}")
    return paths


def format_names(names):
    preview = ", ".join(sorted(names)[:5])
    return f"{len(names)} ({preview})"


def matching_pairs(pred_dir, gt_dir):
    predictions = png_paths(pred_dir)
    ground_truth = png_paths(gt_dir)
    missing = ground_truth.keys() - predictions.keys()
    extra = predictions.keys() - ground_truth.keys()
    if missing or extra:
        raise ValueError(
            f"Filename mismatch. Missing predictions: {format_names(missing)}. "
            f"Extra predictions: {format_names(extra)}."
        )
    return [(ground_truth[name], predictions[name]) for name in sorted(ground_truth)]


def score(paths):
    gt_path, pred_path = paths
    gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    pred = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)
    if gt is None or pred is None:
        raise ValueError(f"Could not decode mask pair: {gt_path} and {pred_path}")
    if gt.shape != pred.shape:
        raise ValueError(f"Mask size mismatch for {gt_path.name}: GT {gt.shape}, prediction {pred.shape}")
    if np.any((pred != 0) & (pred != 255)):
        raise ValueError(f"Expected a binary 0/255 prediction: {pred_path}")
    return measure_pair(gt, pred)


def evaluate(pairs, workers):
    cv2.setNumThreads(1)
    if workers == 1:
        scores = list(map(score, pairs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            scores = list(pool.map(score, pairs, chunksize=4))
    s_measure, e_curves, weighted_f, mae = zip(*scores)
    return {
        "images": len(scores),
        "Smeasure": float(np.mean(s_measure, dtype=np.float64)),
        "meanEm": float(np.asarray(e_curves, dtype=np.float64).mean(axis=0).mean()),
        "wFmeasure": float(np.mean(weighted_f, dtype=np.float64)),
        "MAE": float(np.mean(mae, dtype=np.float64)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    try:
        result = evaluate(matching_pairs(args.pred_dir, args.gt_dir), args.workers)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
