import os
import json
import random as pyrandom
import numpy as np
import torch
import logging
from dataclasses import dataclass
from torch.utils import data
from PIL import Image
from pycocotools import mask as mask_utils

import datasets.transform as mytrans
from datasets.data_utils import events_to_voxel_grid_exp
from utils.dsec_h5_slicer import slice_events_window, read_timestamps_txt


@dataclass(frozen=True)
class ClipSpec:
    vid_id: int
    start_idx: int
    idx_list: tuple
    track_ids: tuple
    valid_obj_mask: np.ndarray


class IdentityAffine:
    def __call__(self, voxel, mask=None):
        return voxel, mask, None


class DSECClipDataset(data.Dataset):
    """
    Deterministic tracker-style dataset:
      - clip frames are contiguous windows precomputed in __init__
      - objects are ONLY those track_ids present (non-empty) in first frame
      - valid_obj_mask indicates which (frame, object-channel) has GT (for loss masking)
    """

    def __init__(self, root, ann_file, output_size, clip_n, stride, max_obj_n, dim, timestamps_root,
                 split="train", window_us=50000, start_offset=0):
        self.root = root
        self.output_size = output_size
        self.clip_n = int(clip_n)
        self.max_obj_n = int(max_obj_n)
        self.split = split
        self.window_us = int(window_us)
        self.dim = int(dim)
        self.timestamps_root = timestamps_root
        self.stride = stride
        self.occlusion_dup_prob = 0.7
        self.occlusion_dup_repeats = 2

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

        self.clips = []
        total_occ = 0
        dup_true_occ_total = 0
        for vid_id, video in self._video_by_id.items():
            meta_split = (video.get("meta") or {}).get("split", None)
            if meta_split is not None and meta_split != split:
                continue

            file_names = video.get("file_names", []) or []
            n = len(file_names)
            if n < self.clip_n:
                continue
            offset = start_offset if n >= self.clip_n + start_offset else 0

            for start_idx in range(offset, n - self.clip_n + 1, self.stride):
                first_map = self._frame_tracks.get((vid_id, start_idx), {})
                candidates = [tid for tid, seg in first_map.items() if tid != -1 and seg is not None]

                present = []
                for tid in candidates:
                    exist_count = 0
                    for t in range(self.clip_n):
                        fmap = self._frame_tracks.get((vid_id, start_idx + t), {})
                        if tid in fmap:
                            exist_count += 1

                    if exist_count >= (self.clip_n / 2.0):
                        present.append(tid)

                present.sort()

                if len(present) == 0:
                    continue

                capacity = self.max_obj_n - 1
                track_chunks = [tuple(present[i:i+capacity]) for i in range(0, len(present), capacity)]

                for track_ids_subset in track_chunks:
                    idx_list = tuple(range(start_idx, start_idx + self.clip_n))
                    valid = np.zeros((self.clip_n, self.max_obj_n), dtype=np.uint8)
                    valid[:, 0] = 1

                    has_true_occlusion = False

                    for i, tid in enumerate(track_ids_subset):
                        ch_idx = i + 1
                        for t in range(self.clip_n):
                            frame_idx = start_idx + t
                            fmap = self._frame_tracks.get((vid_id, frame_idx), {})

                            if tid in fmap:
                                seg = fmap[tid]
                                valid[t, ch_idx] = 1 if seg is not None else 0
                            else:
                                valid[t, ch_idx] = 1
                                has_true_occlusion = True

                    clip_spec = ClipSpec(
                        vid_id=vid_id,
                        start_idx=start_idx,
                        idx_list=idx_list,
                        track_ids=track_ids_subset,
                        valid_obj_mask=valid,
                    )
                    self.clips.append(clip_spec)

                    if has_true_occlusion and self.split == "train":
                        total_occ += 1
                        for _ in range(self.occlusion_dup_repeats):
                            if pyrandom.random() < self.occlusion_dup_prob:
                                self.clips.append(clip_spec)
                                dup_true_occ_total += 1

        self.obj_counts = [len(c.track_ids) for c in self.clips]
        self.logger.info(f"DSECClipDataset: split={split} clips={len(self.clips)} (stride={self.stride}, start_offset={start_offset})")
        if self.split == "train":
            self.logger.info(
                f"DSECClipDataset: true-occlusion dup enabled prob={self.occlusion_dup_prob} repeats={self.occlusion_dup_repeats} "
                f"added={dup_true_occ_total}"
                f" total_occ_clips={total_occ} dup_ratio={dup_true_occ_total / total_occ if total_occ > 0 else 0:.2f}"
            )

        self.random_affine = mytrans.RandomAffine(
                degrees=15,
                translate=(0.05, 0.05),
                scale=(0.98, 1.02),
                shear=7
            )
        self.resize = mytrans.Resize(output_size)

        self._ts_cache = {}

    def __len__(self):
        return len(self.clips)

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
        if self.timestamps_root:
            ts_path = os.path.join(self.timestamps_root, split, sequence, "timestamps.txt")
            if not os.path.exists(ts_path):
                ts_path = os.path.join(self.timestamps_root, split, sequence, "images", camera, "timestamps.txt")
        else:
            ts_path = os.path.join(self.root, split, sequence, "images", camera, "timestamps.txt")
            if not os.path.exists(ts_path):
                ts_path = os.path.join(self.root, split, sequence, "timestamps.txt")

        if ts_path not in self._ts_cache:
            self._ts_cache[ts_path] = read_timestamps_txt(ts_path)
        return self._ts_cache[ts_path]

    def _decode_label_image(self, vid_id, frame_idx, h, w, active_track_map):
        """
        Returns label image (H,W) with values:
          0 = background
          k = local_id for track_ids[k-1]
        """
        label = np.zeros((h, w), dtype=np.uint8)
        fmap = self._frame_tracks.get((vid_id, frame_idx), {})
        for tid, seg in fmap.items():
            if seg is None:
                continue
            local_id = active_track_map.get(tid, None)
            if local_id is None:
                continue

            rle = {"size": seg["size"], "counts": seg["counts"]}
            if isinstance(rle["counts"], str):
                rle["counts"] = rle["counts"].encode("utf-8")
            m = mask_utils.decode(rle)
            label[m > 0] = local_id
        return label

    def __getitem__(self, idx):
        clip = self.clips[idx]
        video = self._video_by_id[clip.vid_id]
        file_names = video.get("file_names", []) or []

        track_ids = list(clip.track_ids)
        obj_n = len(track_ids) + 1
        active_track_map = {tid: i + 1 for i, tid in enumerate(track_ids)}

        split, sequence, camera = self._parse_file_path(file_names[0])
        ts = self._get_timestamps(split, sequence, camera)

        events_h5_path = os.path.join(self.root, split, sequence, "events", camera, "events.h5")

        voxels = torch.zeros((self.clip_n, self.dim, *self.output_size), dtype=torch.float32)
        masks = torch.zeros((self.clip_n, self.max_obj_n, *self.output_size), dtype=torch.float32)

        valid_obj_mask = torch.from_numpy(clip.valid_obj_mask.astype(np.float32))

        t_end_list = [int(ts[int(frame_idx)]) for frame_idx in clip.idx_list]
        clip_end = int(max(t_end_list))
        clip_start = int(min(t_end_list) - int(self.window_us))
        clip_window = int(max(1, clip_end - clip_start))
        ev_dict_all = slice_events_window(events_h5_path=events_h5_path, t_end_us=clip_end, window_us=clip_window)
        ev_t_all = ev_dict_all["t"]
        ev_x_all = ev_dict_all["x"]
        ev_y_all = ev_dict_all["y"]
        ev_p_all = ev_dict_all["p"]

        for t, frame_idx in enumerate(clip.idx_list):
            t_end = t_end_list[t]
            t_start = t_end - int(self.window_us)
            if ev_t_all.size > 0:
                i0 = np.searchsorted(ev_t_all, t_start, side="left")
                i1 = np.searchsorted(ev_t_all, t_end, side="left")
                if i1 > i0:
                    events_np = np.stack(
                        [ev_t_all[i0:i1], ev_x_all[i0:i1], ev_y_all[i0:i1], ev_p_all[i0:i1]],
                        axis=1,
                    )
                else:
                    events_np = np.zeros((0, 4), dtype=np.int64)
            else:
                events_np = np.zeros((0, 4), dtype=np.int64)
            voxel = torch.from_numpy(events_to_voxel_grid_exp(events_np, num_bins=self.dim, width=640, height=480))

            label_np = self._decode_label_image(
                clip.vid_id, int(frame_idx), h=480, w=640, active_track_map=active_track_map
            )
            label_pil = Image.fromarray(label_np)

            voxel, label_pil = self.resize(voxel, label_pil)
            voxel, label_pil, _ = self.random_affine(voxel, label_pil)
            label_np = np.array(label_pil, dtype=np.uint8)

            onehot = np.zeros((self.max_obj_n, *label_np.shape), dtype=np.float32)
            for local_id in range(1, obj_n):
                onehot[local_id] = (label_np == local_id).astype(np.float32)
                if valid_obj_mask[t, local_id].item() < 0.5:
                    onehot[local_id].fill(0.0)

            onehot[0] = 1.0 - np.clip(np.sum(onehot[1:obj_n], axis=0), 0.0, 1.0)
            onehot[0] = np.clip(onehot[0], 0.0, 1.0)

            voxels[t] = voxel
            masks[t] = torch.from_numpy(onehot)

        info = {
            "name": f"dsec_{sequence}_{clip.start_idx}",
            "idx_list": list(clip.idx_list),
            "track_ids": track_ids,
            "valid_obj_mask": valid_obj_mask,
            "original_size": (480, 640)
        }
        return voxels, masks, obj_n, info


class DSECTestDataset(DSECClipDataset):
    """
    Test dataset for DSEC that returns clips of fixed length (clip_n).
    - Stride = clip_n (no overlap)
    - No random augmentations (Resize only)
    - Objects identified from the first frame of the clip
    """

    def __init__(self, root, ann_file, output_size, clip_n, max_obj_n, dim, timestamps_root, split="test", window_us=50000):
        super().__init__(
            root,
            ann_file,
            output_size,
            clip_n=clip_n,
            stride=clip_n,
            max_obj_n=max_obj_n,
            dim=dim,
            timestamps_root=timestamps_root,
            split=split,
            window_us=window_us,
            start_offset=1,
        )
        self.random_affine = IdentityAffine()
