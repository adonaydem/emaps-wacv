import os
import json
import numpy as np
import torch
import logging
from torch.utils import data
from PIL import Image
from pycocotools import mask as mask_utils

from . import transform as mytrans
from .data_utils import events_to_voxel_grid, load_rgb
from utils.dsec_h5_slicer import slice_events_window, read_timestamps_txt


class DSECClipDataset(data.Dataset):
    def __init__(self, root, ann_file, output_size, max_obj_n, dim, timestamps_root, rgb_root, split="train", window_us=50000):
        self.root = root
        self.output_size = output_size
        self.max_obj_n = max_obj_n
        self.split = split
        self.window_us = window_us
        self.dim = dim
        self.timestamps_root = timestamps_root
        self.rgb_root = rgb_root

        self.logger = logging.getLogger(__name__)

        with open(ann_file, "r") as f:
            ann = json.load(f)

        self._video_by_id = {int(v["id"]): v for v in ann.get("videos", [])}

        self._frame_tracks = {}
        for a in ann.get("annotations", []):
            vid = a.get("video_id", None)
            if vid is None:
                continue
            vid = int(vid)

            track_id = int(a.get("extra", {}).get("track_id", -1))
            frame_ids = a.get("frame_ids", []) or []
            segs = a.get("segmentations", []) or []

            for j, frame_id in enumerate(frame_ids):
                if j >= len(segs):
                    continue
                frame_id = int(frame_id)
                seg = segs[j]

                is_empty = (
                    seg is None
                    or (isinstance(seg, list) and (len(seg) == 0 or seg == [[]] or (len(seg) == 1 and seg[0] == [])))
                )
                seg = None if is_empty else seg

                key = (vid, frame_id)
                d = self._frame_tracks.setdefault(key, {})
                if track_id not in d or (d[track_id] is None and seg is not None):
                    d[track_id] = seg

        self.samples = []
        for vid_id, video in self._video_by_id.items():
            meta_split = (video.get("meta") or {}).get("split", None)
            if meta_split is not None and meta_split != split:
                continue

            for frame_idx in range(len(video.get("file_names", []) or [])):
                fmap = self._frame_tracks.get((vid_id, frame_idx), {})
                present = sorted([tid for tid, seg in fmap.items() if tid != -1 and seg is not None])
                if present:
                    self.samples.append((vid_id, frame_idx, present[0]))

        self.logger.info(f"DSECClipDataset: split={split} samples={len(self.samples)}")

        self.random_affine = mytrans.RandomAffine(
                degrees=5,
                translate=(0.02, 0.02),
                scale=(0.98, 1.02),
                shear=2
            )
        self.resize = mytrans.Resize(output_size)

        self._ts_cache = {}

    def __len__(self):
        return len(self.samples)

    def _parse_file_path(self, path):
        parts = path.replace("\\", "/").split("/")
        split = parts[0]
        sequence = parts[1]
        camera = "left"
        if "images" in parts:
            idx = parts.index("images")
            if idx + 1 < len(parts):
                camera = parts[idx + 1]
        return split, sequence, camera

    def _get_timestamps(self, split, sequence, camera):
        ts_path = os.path.join(self.timestamps_root, split, sequence, "timestamps.txt")
        if not os.path.exists(ts_path):
            ts_path = os.path.join(self.timestamps_root, split, sequence, "images", camera, "timestamps.txt")

        if ts_path not in self._ts_cache:
            self._ts_cache[ts_path] = read_timestamps_txt(ts_path)
        return self._ts_cache[ts_path]

    def _decode_label_image(self, vid_id, frame_idx, h, w, track_id):
        label = np.zeros((h, w), dtype=np.uint8)
        fmap = self._frame_tracks.get((vid_id, frame_idx), {})
        for tid, seg in fmap.items():
            if seg is None or tid != track_id:
                continue
            rle = {"size": seg["size"], "counts": seg["counts"]}
            if isinstance(rle["counts"], str):
                rle["counts"] = rle["counts"].encode("utf-8")
            label[mask_utils.decode(rle) > 0] = 1
        return label

    def __getitem__(self, idx):
        vid_id, frame_idx, track_id = self.samples[idx]
        file_names = self._video_by_id[vid_id]["file_names"]

        rgb_path = os.path.join(self.rgb_root, file_names[frame_idx])
        rgb = load_rgb(rgb_path, self.resize)

        split, sequence, camera = self._parse_file_path(file_names[0])
        ts = self._get_timestamps(split, sequence, camera)
        events_h5_path = os.path.join(self.root, split, sequence, "events", camera, "events.h5")

        ev_dict = slice_events_window(events_h5_path=events_h5_path, t_end_us=ts[frame_idx], window_us=self.window_us)
        if ev_dict and len(ev_dict["t"]) > 0:
            events_np = np.stack([ev_dict["t"], ev_dict["x"], ev_dict["y"], ev_dict["p"]], axis=1)
        else:
            events_np = np.zeros((0, 4), dtype=np.int64)
        voxel = torch.from_numpy(events_to_voxel_grid(events_np, num_bins=self.dim, width=640, height=480))

        label_pil = Image.fromarray(self._decode_label_image(vid_id, frame_idx, h=480, w=640, track_id=track_id))
        voxel, label_pil = self.resize(voxel, label_pil)
        voxel, label_pil, rgb, _ = self.random_affine(voxel, label_pil, rgb)
        label_np = np.array(label_pil, dtype=np.uint8)

        onehot = np.zeros((self.max_obj_n, *label_np.shape), dtype=np.float32)
        onehot[1] = (label_np == 1).astype(np.float32)
        onehot[0] = 1.0 - np.clip(np.sum(onehot[1:2], axis=0), 0.0, 1.0)
        onehot[0] = np.clip(onehot[0], 0.0, 1.0)

        voxels = torch.zeros((1, self.dim, *self.output_size), dtype=torch.float32)
        masks = torch.zeros((1, self.max_obj_n, *self.output_size), dtype=torch.float32)
        voxels[0] = voxel
        masks[0] = torch.from_numpy(onehot)

        valid_obj_mask = torch.zeros((1, self.max_obj_n), dtype=torch.float32)
        valid_obj_mask[0, :2] = 1.0

        info = {
            "name": f"dsec_{sequence}_{frame_idx}",
            "idx_list": [frame_idx],
            "track_ids": [track_id],
            "valid_obj_mask": valid_obj_mask,
            "original_size": (480, 640),
            "rgb": rgb,
            "rgb_path": rgb_path,
        }
        return voxels, masks, 2, info


class DSECTestDataset(DSECClipDataset):
    def __init__(self, root, ann_file, output_size, max_obj_n, dim, timestamps_root, rgb_root):
        super().__init__(root, ann_file, output_size, max_obj_n, dim, timestamps_root, rgb_root, split="test")
        self.random_affine = mytrans.IdentityAffine()
