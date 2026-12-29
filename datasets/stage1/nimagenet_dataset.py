import os
import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils import data
from PIL import Image

from . import transform as mytrans
from .data_utils import events_to_voxel_grid, load_rgb

from pycocotools import mask as mask_utils


@dataclass(frozen=True)
class NImagenetSample:
    ann_path: str
    event_path: str
    name: str


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_join(root: str, rel_path: str) -> str:
    rel_path = rel_path.lstrip("/\\")
    return os.path.join(root, rel_path)


def _decode_rle_to_mask(segmentation: Dict[str, Any]) -> np.ndarray:
    rle = {"size": segmentation["size"], "counts": segmentation["counts"]}
    if isinstance(rle["counts"], str):
        rle["counts"] = rle["counts"].encode("utf-8")
    return mask_utils.decode(rle).astype(np.uint8)


def _events_from_dict(data: Any) -> np.ndarray:
    def has_key(key: str) -> bool:
        if isinstance(data, dict):
            return key in data
        if hasattr(data, "dtype") and getattr(data.dtype, "names", None):
            return key in data.dtype.names
        try:
            return key in data
        except TypeError:
            return False

    def pick(*keys):
        for key in keys:
            if has_key(key):
                return np.asarray(data[key])
        if isinstance(data, dict):
            keys = list(data.keys())
        elif hasattr(data, "dtype") and getattr(data.dtype, "names", None):
            keys = list(data.dtype.names)
        else:
            keys = []
        raise KeyError(f"Missing keys in events dict. Found: {keys}")

    x = pick("x", "xs").astype(np.int64)
    y = pick("y", "ys").astype(np.int64)
    t = pick("t", "ts").astype(np.float64)
    p = pick("p", "ps", "polarity").astype(np.float32)
    if p.size > 0 and 0.0 <= float(p.min()) and float(p.max()) <= 1.0:
        p = 2.0 * p - 1.0
    return np.stack([t, x, y, p], axis=1)


def load_event_array(path: str) -> Union[np.ndarray, Dict[str, Any]]:
    if path.endswith(".npy"):
        arr = np.load(path, allow_pickle=True)
        if isinstance(arr, np.ndarray) and arr.dtype == object and arr.shape == ():
            arr = arr.item()
        if isinstance(arr, dict):
            return _events_from_dict(arr)
        return arr
    if path.endswith(".npz"):
        data = np.load(path, allow_pickle=False)
        if "event_data" in data:
            data = data["event_data"]
        try:
            return _events_from_dict(data)
        except Exception:
            if hasattr(data, "files") and len(data.files) == 1:
                return data[data.files[0]]
            raise
    raise ValueError(f"Unsupported event file extension: {path}")


class NImagenetDataset(data.Dataset):
    """
    N-ImageNet dataset adapter for ECOS.

    Returns a 1-frame clip (T=1) with voxel input and one-hot mask output.
    """

    def __init__(self, *, ann_root, event_root, rgb_root, split, output_size, dim, max_obj_n):
        self.ann_root = ann_root
        self.event_root = event_root
        self.rgb_root = rgb_root
        self.split = split
        self.output_size = output_size
        self.dim = dim
        self.max_obj_n = max_obj_n
        self.logger = logging.getLogger(__name__)

        self.random_affine = (
            mytrans.RandomAffine(
                degrees=5,
                translate=(0.02, 0.02),
                scale=(0.98, 1.02),
                shear=2
            )
            if split == "train"
            else mytrans.IdentityAffine()
        )
        self.resize = mytrans.Resize(self.output_size)
        self.to_onehot = mytrans.ToOnehot(self.max_obj_n)

        self._json_paths = self._scan_for_jsons(os.path.join(self.ann_root, split))

        self._samples: List[NImagenetSample] = []
        missing_count = 0
        for ann_path in self._json_paths:
            try:
                ann = load_json(ann_path)
            except Exception as e:
                self.logger.warning("[n-imagenet] failed to load JSON: %s (%s)", ann_path, e)
                continue

            event_path = self._resolve_event_path(ann_path, ann)
            if event_path is None or not os.path.exists(event_path):
                missing_count += 1
                continue

            rel_name = os.path.relpath(ann_path, self.ann_root)

            masks = ann.get("masks") or ann.get("annotations") or []
            if not isinstance(masks, list) or len(masks) == 0:
                continue
            self._samples.append(NImagenetSample(ann_path=ann_path, event_path=event_path, name=f"n-imagenet:{rel_name}:0"))

        self.logger.info("NImagenetDataset: samples=%d missing=%d", len(self._samples), missing_count)

    def _resolve_rgb_path(self, ann: Dict[str, Any], ann_path: str) -> Optional[str]:
        if isinstance(ann, dict):
            for key in ("image_path", "image", "img_path", "img"):
                val = ann.get(key)
                if isinstance(val, str) and val:
                    rgb_path = val
                    if not os.path.isabs(rgb_path):
                        if self.split == 'val':
                            rgb_path = os.path.join('val', rgb_path.split("/")[1])

                        rgb_path = os.path.join(self.rgb_root, rgb_path)
                    if os.path.exists(rgb_path):
                        return rgb_path

        rel = os.path.relpath(ann_path, self.ann_root)
        stem, _ = os.path.splitext(rel)
        for ext in (".JPEG", ".jpg", ".png"):
            cand = os.path.join(self.rgb_root, stem + ext)
            if os.path.exists(cand):
                return cand
        return None

    def __len__(self) -> int:
        return len(self._samples)

    def _scan_for_jsons(self, split_dir: str) -> List[str]:
        found: List[str] = []
        for dirpath, _dirnames, filenames in os.walk(split_dir):
            for fn in filenames:
                if fn.lower().endswith(".json"):
                    found.append(os.path.join(dirpath, fn))
        found.sort()
        return found

    def _resolve_event_path(self, ann_path: str, ann: Dict[str, Any]) -> Optional[str]:
        event_path = ann.get("event_path") if isinstance(ann, dict) else None
        if isinstance(event_path, str) and len(event_path) > 0:
            if not os.path.isabs(event_path):
                event_path = _safe_join(self.event_root, event_path)
            return event_path

        rel = os.path.relpath(ann_path, self.ann_root)
        base, _ = os.path.splitext(rel)
        cand_npz = os.path.join(self.event_root, base + ".npz")
        if os.path.exists(cand_npz):
            return cand_npz

        image_rel = ann.get("image_path", "") if isinstance(ann, dict) else ""
        stem = os.path.splitext(os.path.basename(image_rel))[0]
        ev_dir = os.path.dirname(ann_path)
        cand = os.path.join(ev_dir, f"{stem}.npz")
        if os.path.exists(cand):
            return cand
        cand_npy = os.path.join(ev_dir, f"{stem}.npy")
        return cand_npy if os.path.exists(cand_npy) else cand

    def _select_mask(self, ann: Dict[str, Any]) -> Optional[np.ndarray]:
        chosen = (ann.get("masks") or ann.get("annotations"))[0]

        seg = chosen.get("segmentation") if isinstance(chosen, dict) else None
        if seg is None and isinstance(chosen, dict) and ("size" in chosen and "counts" in chosen):
            seg = chosen
        if seg is None:
            return None
        return _decode_rle_to_mask(seg)

    def _events_to_voxel(self, events: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
        arr = events
        if isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.shape[1] == 4:
            voxel = events_to_voxel_grid(arr, num_bins=self.dim, width=640, height=480)
            return voxel, (480, 640)

        arr = np.asarray(arr)
        if arr.ndim == 3:
            if arr.shape[0] == self.dim:
                voxel = arr
            elif arr.shape[2] == self.dim:
                voxel = np.transpose(arr, (2, 0, 1))
            else:
                raise ValueError(
                    f"Pre-voxelized array has shape {arr.shape}, expected channels={self.dim}."
                )
            return voxel, (voxel.shape[1], voxel.shape[2])

        raise ValueError(f"Unsupported event array shape: {arr.shape}")

    def __getitem__(self, idx: int):
        sample = self._samples[idx]
        ann = load_json(sample.ann_path)

        mask = self._select_mask(ann)

        events = load_event_array(sample.event_path)
        voxel, (h, w) = self._events_to_voxel(events)

        if mask is None:
            mask = np.zeros((h, w), dtype=np.uint8)
        else:
            mask = (mask > 0).astype(np.uint8)

        voxel = torch.from_numpy(voxel).float()
        mask_pil = Image.fromarray(mask).convert("P")

        voxel, mask_pil = self.resize(voxel, mask_pil)

        rgb_path = self._resolve_rgb_path(ann, sample.ann_path)
        if not rgb_path:
            raise FileNotFoundError(f"No RGB image found for {sample.ann_path}")
        rgb = load_rgb(rgb_path, self.resize)

        voxel, mask_pil, rgb, _ = self.random_affine(voxel, mask_pil, rgb)
        mask_onehot = self.to_onehot(np.array(mask_pil, dtype=np.uint8), [1])

        voxels = torch.zeros((1, self.dim, *self.output_size), dtype=torch.float)
        masks = torch.zeros((1, self.max_obj_n, *self.output_size), dtype=torch.float)
        voxels[0] = voxel
        masks[0] = mask_onehot

        valid_obj_mask = torch.zeros((1, self.max_obj_n), dtype=torch.float)
        valid_obj_mask[:, :2] = 1.0

        info = {
            "name": sample.name,
            "idx_list": [0],
            "original_size": (h, w),
            "valid_obj_mask": valid_obj_mask,
            "ann_path": sample.ann_path,
            "event_path": sample.event_path,
            "rgb": rgb,
            "rgb_path": rgb_path,
        }
        return voxels, masks, 2, info
