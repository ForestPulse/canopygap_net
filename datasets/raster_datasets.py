from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class S2S1GapFractionNPZDataset(Dataset):
    """Load paired S2, S1, canopy-gap labels, and binary forest masks."""

    def __init__(
        self,
        root_dir,
        s2_subdir="spline",
        s1_subdir="S1",
        label_subdir="canopygap",
        forest_mask_subdir="forest_mask",
        s2_divisor=10000.0,
        s2_clamp01=True,
        s1_nodata=-32768.0,
        s1_scale_factor=100.0,
        add_s1_ratio=True,
        label_divisor=100.0,
        transforms=None,
    ):
        self.root = Path(root_dir)
        self.s2_dir = self.root / s2_subdir
        self.s1_dir = self.root / s1_subdir
        self.label_dir = self.root / label_subdir
        self.forest_mask_dir = self.root / forest_mask_subdir

        for name, directory in (
            ("S2", self.s2_dir),
            ("S1", self.s1_dir),
            ("label", self.label_dir),
            ("forest mask", self.forest_mask_dir),
        ):
            if not directory.is_dir():
                raise FileNotFoundError(
                    f"Missing {name} directory: {directory}"
                )

        self.s2_divisor = float(s2_divisor)
        self.s2_clamp01 = bool(s2_clamp01)
        self.s1_nodata = s1_nodata
        self.s1_scale_factor = float(s1_scale_factor)
        self.add_s1_ratio = bool(add_s1_ratio)
        self.label_divisor = float(label_divisor)
        self.transforms = transforms

        # Labels remain the authority for deciding which samples are retained.
        self.samples = []

        for label_path in sorted(self.label_dir.rglob("*.npz")):
            relative_path = label_path.relative_to(self.label_dir)

            s2_path = self.s2_dir / relative_path
            s1_path = self.s1_dir / relative_path
            forest_mask_path = self.forest_mask_dir / relative_path

            missing = [
                ("S2", s2_path),
                ("S1", s1_path),
                ("forest mask", forest_mask_path),
            ]
            missing = [
                f"{name}: {path}"
                for name, path in missing
                if not path.is_file()
            ]

            if missing:
                raise FileNotFoundError(
                    f"Missing paired input(s) for {relative_path}:\n  "
                    + "\n  ".join(missing)
                )

            self.samples.append(
                (s2_path, s1_path, label_path, forest_mask_path)
            )

        if not self.samples:
            raise RuntimeError(
                f"No paired NPZ samples found under {self.root}"
            )

        print(f"Paired samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _read_npz(path, key, dtype=np.float32):
        with np.load(path, allow_pickle=False) as archive:
            if key not in archive:
                raise KeyError(
                    f"Missing key {key!r} in NPZ file: {path}"
                )
            return np.asarray(archive[key], dtype=dtype)

    def __getitem__(self, idx):
        s2_path, s1_path, label_path, forest_mask_path = self.samples[idx]

        # Sentinel-2 spline coefficients
        s2 = torch.from_numpy(
            self._read_npz(s2_path, "data")
        ).float()
        s2 = s2 / self.s2_divisor

        if self.s2_clamp01:
            s2 = torch.clamp(s2, 0.0, 1.0)

        # Sentinel-1
        s1 = torch.from_numpy(
            self._read_npz(s1_path, "data")
        ).float()

        if self.s1_nodata is not None:
            nodata_mask = s1 == float(self.s1_nodata)
        else:
            nodata_mask = torch.zeros_like(s1, dtype=torch.bool)

        s1 = s1 / self.s1_scale_factor
        s1 = torch.where(nodata_mask, torch.zeros_like(s1), s1)

        if self.add_s1_ratio:
            if s1.shape[0] != 2:
                raise ValueError(
                    f"Expected two S1 bands [VH, VV], got "
                    f"{tuple(s1.shape)} for {s1_path}"
                )
            vh = s1[0:1]
            vv = s1[1:2]
            s1 = torch.cat([s1, vh - vv], dim=0)

        # Canopy-gap label
        label = torch.from_numpy(
            self._read_npz(label_path, "label")
        ).float()

        if label.ndim == 2:
            label = label.unsqueeze(0)

        label = label / self.label_divisor
        label = torch.clamp(label, 0.0, 1.0)

        # Binary forest mask: 1/True = forest, 0/False = non-forest.
        forest_mask_array = self._read_npz(
            forest_mask_path,
            "forest_mask",
            dtype=np.uint8,
        )

        invalid_values = ~np.isin(forest_mask_array, (0, 1))
        if np.any(invalid_values):
            invalid = np.unique(forest_mask_array[invalid_values]).tolist()
            raise ValueError(
                f"Forest mask is not binary in {forest_mask_path}; "
                f"unexpected values: {invalid}"
            )

        forest_mask = torch.from_numpy(forest_mask_array).bool()

        if forest_mask.ndim == 2:
            forest_mask = forest_mask.unsqueeze(0)

        # All spatial inputs and targets must describe the same chip.
        spatial_shape = label.shape[-2:]

        if s2.shape[-2:] != spatial_shape:
            raise ValueError(
                f"S2/label shape mismatch for {label_path.name}: "
                f"s2={tuple(s2.shape)}, label={tuple(label.shape)}"
            )

        if s1.shape[-2:] != spatial_shape:
            raise ValueError(
                f"S1/label shape mismatch for {label_path.name}: "
                f"s1={tuple(s1.shape)}, label={tuple(label.shape)}"
            )

        if forest_mask.shape != label.shape:
            raise ValueError(
                f"Forest-mask/label shape mismatch for {label_path.name}: "
                f"mask={tuple(forest_mask.shape)}, "
                f"label={tuple(label.shape)}"
            )

        sample = {
            "s2": s2,
            "s1": s1,
            "label": label,
            "forest_mask": forest_mask,
            "name": label_path.stem,
        }

        if self.transforms:
            sample = self.transforms(sample)

        return sample
