# src/dataset.py

import os
import torch
import logging
import numpy as np
import nibabel as nib
from glob import glob
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def remap_brats_labels(seg: np.ndarray) -> np.ndarray:
    """
    Remap BraTS labels:
        0 -> 0 (background)
        1 -> 1 (NCR/NET)
        2 -> 2 (ED)
        4 -> 3 (ET) # this is intended.
    """
    out = np.zeros_like(seg, dtype=np.int64)
    out[seg == 1] = 1
    out[seg == 2] = 2
    out[seg == 4] = 3
    return out


def normalize_volume(volume: np.ndarray) -> np.ndarray:
    """
    Z-score normalization over non-zero voxels. Volume is (D, H, W).
    """
    mask = volume > 0
    if not np.any(mask):
        return volume.astype(np.float32)
    vals = volume[mask].astype(np.float32)
    mean = vals.mean()
    std = vals.std()
    if std < 1e-6:
        std = 1.0
    volume_norm = (volume.astype(np.float32) - mean) / std
    return volume_norm


class BraTSDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        normalize_per_channel: bool = True,
        patch_size: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        super().__init__()
        self.root_dir = root_dir
        self.modalities = ['flair', 't1ce', 't1', 't2']
        self.normalize_per_channel = normalize_per_channel
        self.patch_size = patch_size

        self.samples: List[Dict] = []
        self.complexities: List[float] = []

        self._discover_cases()

    def _discover_cases(self) -> None:
        # Dataset load and preprocessing
        pattern = os.path.join(self.root_dir, 'BraTS20_Training_*')
        case_dirs = sorted(glob(pattern))

        if not case_dirs:
            logger.warning(f"No cases found under {self.root_dir}")

        for case_dir in case_dirs:
            case_id = os.path.basename(case_dir)
            paths: Dict[str, str] = {}
            incomplete = False

            for mod in self.modalities + ["seg"]:
                fname = f"{case_id}_{mod}.nii"
                fpath = os.path.join(case_dir, fname)
                if not os.path.exists(fpath):
                    incomplete = True
                    break
                paths[mod] = fpath

            if incomplete:
                logger.warning(f"Skipping incomplete case: {case_id}")
                continue

            # Compute complexity once using segmentation
            seg_nii = nib.load(paths["seg"])
            seg = seg_nii.get_fdata()
            if seg.ndim == 4:
                seg = seg[..., 0]
            seg = seg.astype(np.int32)
            tumor_voxels = np.count_nonzero(seg)  # labels > 0
            total_voxels = seg.size
            complexity = float(tumor_voxels) / float(total_voxels + 1e-6)

            self.samples.append({"id": case_id, "paths": paths})
            self.complexities.append(complexity)

        logger.info(f"Found {len(self.samples)} valid cases after file checking.")

    def _load_case_to_numpy(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load a case from disk as numpy arrays.

        Returns:
            image: (C, D, H, W)
            label: (D, H, W)
        """
        sample = self.samples[index]
        paths = sample["paths"]

        channels = []
        for mod in self.modalities:
            nii = nib.load(paths[mod])
            vol = nii.get_fdata().astype(np.float32)  # shape: (H, W, D)
            vol = np.transpose(vol, (2, 0, 1))       # -> (D, H, W)
            if self.normalize_per_channel:
                vol = normalize_volume(vol)
            channels.append(vol)

        image = np.stack(channels, axis=0)  # (C, D, H, W)

        seg_nii = nib.load(paths["seg"])
        seg = seg_nii.get_fdata()
        if seg.ndim == 4:
            seg = seg[..., 0]
        seg = np.transpose(seg, (2, 0, 1)).astype(np.int64)  # (D, H, W)
        label = remap_brats_labels(seg)

        if self.patch_size is not None:
            image, label = self._center_crop_or_pad(image, label, self.patch_size)

        return image, label

    @staticmethod
    def _center_crop_or_pad(
        image: np.ndarray,
        label: np.ndarray,
        target_shape: Tuple[int, int, int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Center crop or pad (D, H, W) volumes to target_shape for both image and label.
        Image shape is (C, D, H, W); label is (D, H, W).
        """
        _, d, h, w = image.shape
        td, th, tw = target_shape

        def _crop_or_pad(arr: np.ndarray, is_label: bool) -> np.ndarray:
            if arr.ndim == 4:  # (C, D, H, W)
                prefix = arr.shape[0]
                spatial = arr.shape[1:]
            else:              # (D, H, W)
                prefix = None
                spatial = arr.shape

            out_spatial = []
            pads = []
            for dim_size, target_size in zip(spatial, target_shape):
                if dim_size >= target_size:
                    start = (dim_size - target_size) // 2
                    end = start + target_size
                    out_spatial.append(slice(start, end))
                    pads.append((0, 0))
                else:
                    start = 0
                    end = dim_size
                    out_spatial.append(slice(start, end))
                    total_pad = target_size - dim_size
                    pad_before = total_pad // 2
                    pad_after = total_pad - pad_before
                    pads.append((pad_before, pad_after))

            if arr.ndim == 4:
                slicing = (slice(0, prefix),) + tuple(out_spatial)
            else:
                slicing = tuple(out_spatial)

            cropped = arr[slicing]

            # pad
            if any(p != (0, 0) for p in pads):
                if arr.ndim == 4:
                    pad_width = [(0, 0)]  # channels
                    pad_width += pads
                else:
                    pad_width = pads
                mode = "constant"
                constant_values = 0
                cropped = np.pad(
                    cropped,
                    pad_width=pad_width,
                    mode=mode,
                    constant_values=constant_values,
                )
            return cropped

        image_out = _crop_or_pad(image, is_label=False)
        label_out = _crop_or_pad(label, is_label=True)
        return image_out, label_out

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image, label = self._load_case_to_numpy(index)

        image_t = torch.from_numpy(image).float()        # (C, D, H, W)
        label_t = torch.from_numpy(label).long()         # (D, H, W)

        return {
            "image": image_t,
            "label": label_t,
            "id": self.samples[index]["id"],
        }
