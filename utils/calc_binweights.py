#!/usr/bin/env python3
"""Calculate canopy-cover bin weights from NPZ training labels.

Only pixels marked as forest are included in the canopy-cover histogram.
The resulting inverse-square-root frequency weights are intended for a
pixel-wise weighted training loss. Nonforest pixels remain controlled by the
separate nonforest weight in the training script.
"""

import csv
import json
from pathlib import Path

import numpy as np


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
TRAIN_ROOT = Path(
    "/data/ahsoka/eocp/wengler/height_database/DE_chips/train"
)

LABEL_SUBDIR = "canopygap"
FOREST_MASK_SUBDIR = "forest_mask"

LABEL_KEY = "label"

# Set this to the exact forest-mask key if known, for example "forest_mask".
# If it is None, the script tries the keys listed in DEFAULT_MASK_KEYS.
FOREST_MASK_KEY = None
DEFAULT_MASK_KEYS = ("forest_mask", "mask", "label", "data")

# Labels are stored as percentages from 0 to 100.
LABEL_DIVISOR = 100.0

BIN_WIDTH_PERCENT = 5.0
MIN_BIN_WEIGHT = 0.5
MAX_BIN_WEIGHT = 3.0

# Use "error" to stop when a corresponding mask is missing, or "skip" to
# continue and report the number of skipped label files.
MISSING_MASK_ACTION = "error"

# The script adds .csv and .json to this path.
OUTPUT_PREFIX = Path(
    "/data/ahsoka/eocp/wengler/canopy_cover/canopygap_net/utils/cc_binweights"
)


def read_npz_array(path, requested_key=None, fallback_keys=()):
    with np.load(path, allow_pickle=False) as archive:
        if requested_key is not None:
            if requested_key not in archive:
                raise KeyError(
                    f"Key '{requested_key}' not found in {path}; "
                    f"available keys: {list(archive.keys())}"
                )
            key = requested_key
        else:
            key = next((candidate for candidate in fallback_keys if candidate in archive), None)
            if key is None:
                if len(archive.files) == 1:
                    key = archive.files[0]
                else:
                    raise KeyError(
                        f"Could not identify an array in {path}; "
                        f"available keys: {list(archive.keys())}"
                    )
        return np.asarray(archive[key])


def squeeze_singleton_channel(array, path):
    array = np.asarray(array)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    elif array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]

    if array.ndim != 2:
        raise ValueError(f"Expected a 2-D or single-channel array in {path}, got {array.shape}")
    return array


def normalized_clipped_weights(counts, min_weight, max_weight):
    """Return inverse-sqrt weights with a pixel-weighted mean of one.

    A scalar multiplier is found by bisection, with clipping applied during
    the search. This keeps the final weights inside the requested limits while
    preserving an average forest-pixel weight of approximately one.
    """
    counts = counts.astype(np.float64)
    present = counts > 0
    if not np.any(present):
        raise RuntimeError("No forest pixels were found.")

    mean_count = counts[present].mean()
    raw = np.empty_like(counts)
    raw[present] = np.sqrt(mean_count / counts[present])
    raw[~present] = max_weight

    def weighted_mean(scale):
        candidate = np.clip(scale * raw[present], min_weight, max_weight)
        return np.sum(candidate * counts[present]) / np.sum(counts[present])

    low, high = 0.0, 1.0
    while weighted_mean(high) < 1.0:
        high *= 2.0

    for _ in range(100):
        middle = 0.5 * (low + high)
        if weighted_mean(middle) < 1.0:
            low = middle
        else:
            high = middle

    weights = np.clip(high * raw, min_weight, max_weight)
    weights[~present] = max_weight
    return weights


def main():
    if LABEL_DIVISOR <= 0:
        raise ValueError("LABEL_DIVISOR must be greater than zero.")
    if BIN_WIDTH_PERCENT <= 0 or not np.isclose(
        100.0 % BIN_WIDTH_PERCENT,
        0.0,
    ):
        raise ValueError("BIN_WIDTH_PERCENT must be positive and divide 100 exactly.")
    if not (0 < MIN_BIN_WEIGHT <= 1.0 <= MAX_BIN_WEIGHT):
        raise ValueError("Weights must satisfy 0 < min_weight <= 1 <= max_weight.")
    if MISSING_MASK_ACTION not in {"error", "skip"}:
        raise ValueError('MISSING_MASK_ACTION must be either "error" or "skip".')

    label_dir = TRAIN_ROOT / LABEL_SUBDIR
    mask_dir = TRAIN_ROOT / FOREST_MASK_SUBDIR

    if not label_dir.is_dir():
        raise FileNotFoundError(f"Label directory does not exist: {label_dir}")
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"Forest-mask directory does not exist: {mask_dir}")

    label_paths = sorted(label_dir.rglob("*.npz"))
    if not label_paths:
        raise RuntimeError(f"No NPZ label files found below {label_dir}")

    edges = np.arange(
        0.0,
        100.0 + BIN_WIDTH_PERCENT,
        BIN_WIDTH_PERCENT,
    )
    counts = np.zeros(len(edges) - 1, dtype=np.int64)

    used_files = 0
    skipped_missing_masks = 0
    invalid_label_pixels = 0
    nonforest_pixels = 0

    for file_number, label_path in enumerate(label_paths, start=1):
        relative_path = label_path.relative_to(label_dir)
        mask_path = mask_dir / relative_path

        if not mask_path.is_file():
            if MISSING_MASK_ACTION == "skip":
                skipped_missing_masks += 1
                continue
            raise FileNotFoundError(
                f"Missing forest mask for {relative_path}: expected {mask_path}"
            )

        label = squeeze_singleton_channel(
            read_npz_array(label_path, requested_key=LABEL_KEY),
            label_path,
        ).astype(np.float32, copy=False)
        forest_mask = squeeze_singleton_channel(
            read_npz_array(
                mask_path,
                requested_key=FOREST_MASK_KEY,
                fallback_keys=DEFAULT_MASK_KEYS,
            ),
            mask_path,
        )

        if label.shape != forest_mask.shape:
            raise ValueError(
                f"Shape mismatch for {relative_path}: "
                f"label={label.shape}, forest_mask={forest_mask.shape}"
            )

        finite_label = np.isfinite(label)
        finite_mask = np.isfinite(forest_mask)
        is_forest = finite_mask & (forest_mask > 0.5)
        valid = finite_label & is_forest

        invalid_label_pixels += int((~finite_label & is_forest).sum())
        nonforest_pixels += int((finite_mask & ~is_forest).sum())

        # Convert the stored 0-100 labels to percentage values after applying
        # the same divisor used by the Dataset class.
        cover_percent = (
            np.clip(label[valid] / LABEL_DIVISOR, 0.0, 1.0)
            * 100.0
        )
        file_counts, _ = np.histogram(cover_percent, bins=edges)
        counts += file_counts.astype(np.int64)
        used_files += 1

        if file_number % 1000 == 0 or file_number == len(label_paths):
            print(f"Processed {file_number}/{len(label_paths)} label files")

    if counts.sum() == 0:
        raise RuntimeError("No valid forest pixels were found in the matched files.")

    weights = normalized_clipped_weights(
        counts,
        min_weight=MIN_BIN_WEIGHT,
        max_weight=MAX_BIN_WEIGHT,
    )
    total_forest_pixels = int(counts.sum())
    frequencies = counts / total_forest_pixels
    weighted_mean = float(np.sum(weights * counts) / total_forest_pixels)

    output_prefix = OUTPUT_PREFIX
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output_prefix.with_suffix(".csv")
    json_path = output_prefix.with_suffix(".json")

    rows = []
    for index, (lower, upper, count, frequency, weight) in enumerate(
        zip(edges[:-1], edges[1:], counts, frequencies, weights)
    ):
        rows.append(
            {
                "bin_index": index,
                "lower_percent": float(lower),
                "upper_percent": float(upper),
                "pixel_count": int(count),
                "frequency": float(frequency),
                "weight": float(weight),
            }
        )

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    output = {
        "method": "inverse_square_root_frequency",
        "train_root": str(TRAIN_ROOT),
        "label_subdir": LABEL_SUBDIR,
        "mask_subdir": FOREST_MASK_SUBDIR,
        "label_key": LABEL_KEY,
        "mask_key": FOREST_MASK_KEY,
        "label_divisor": LABEL_DIVISOR,
        "bin_width_percent": BIN_WIDTH_PERCENT,
        "min_weight": MIN_BIN_WEIGHT,
        "max_weight": MAX_BIN_WEIGHT,
        "total_label_files": len(label_paths),
        "used_label_files": used_files,
        "skipped_missing_masks": skipped_missing_masks,
        "total_forest_pixels": total_forest_pixels,
        "nonforest_pixels_seen": nonforest_pixels,
        "invalid_forest_label_pixels": invalid_label_pixels,
        "forest_pixel_weighted_mean": weighted_mean,
        "bins": rows,
    }

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)
        file.write("\n")

    print("\nFinished")
    print("--------")
    print(f"Label files found:       {len(label_paths)}")
    print(f"Label files used:        {used_files}")
    print(f"Missing masks skipped:   {skipped_missing_masks}")
    print(f"Valid forest pixels:     {total_forest_pixels:,}")
    print(f"Invalid forest labels:   {invalid_label_pixels:,}")
    print(f"Weighted mean:           {weighted_mean:.6f}")
    print(f"CSV output:              {csv_path}")
    print(f"JSON output:             {json_path}")
    print("\nBin weights")
    for row in rows:
        print(
            f"{row['lower_percent']:>5.1f}-{row['upper_percent']:>5.1f}%  "
            f"pixels={row['pixel_count']:>12,}  "
            f"frequency={row['frequency']:>8.4%}  "
            f"weight={row['weight']:.4f}"
        )


if __name__ == "__main__":
    main()
