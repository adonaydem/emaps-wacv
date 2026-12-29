import os
import numpy as np
import json
import torch
from torch.utils import data
from typing import List

from . import transform as mytrans
import logging
from PIL import Image
from .mixed_dataset import MixedDataset
from .dsec_dataset import DSECClipDataset, DSECTestDataset
from .nimagenet_dataset import NImagenetDataset
from .data_utils import load_rgb


def _extract_obj_ids(mask: np.ndarray) -> List[int]:
    labels = np.unique(mask)
    return [int(v) for v in labels if v != 0]


def _select_single_obj_id(mask: np.ndarray) -> int | None:
    labels, counts = np.unique(mask, return_counts=True)
    fg = labels != 0
    if not np.any(fg):
        return None
    labels = labels[fg]
    counts = counts[fg]
    max_count = counts.max()
    candidates = labels[counts == max_count]
    return int(candidates.min())


class DataTrain(data.Dataset):
    r'''
    - root: data root path, str
    - output_size: output size of image and mask, tuple
    - imset: train sequence txt, str
    - max_obj_n: maximum number of objects in a image for training, int
    '''

    def __init__(self, root, output_size, imset, max_obj_n, data_mode, label_mode, dim, rgb_key, rgb_root):
        self.root = root
        self.output_size = output_size
        self.dim = dim
        self.data_mode = data_mode
        self.len_str = 'event_len'
        self.label_mode = label_mode
        self.rgb_key = rgb_key
        self.rgb_root = rgb_root

        with open(os.path.join(root, 'data.json')) as f:
            self.data = json.load(f)

        self.video_name_list = list()
        self.samples = []
        with open(os.path.join(root, imset), 'r') as lines:
            for line in lines:
                video_name = line.strip()
                if len(video_name) > 0:
                    length = self.data[video_name][self.len_str]
                    if length >= 1:
                        self.video_name_list.append(video_name)
                        image_list = self.data[video_name][self.label_mode]
                        for frame_idx in range(length):
                            mask = Image.open(os.path.join(self.root, image_list[frame_idx])).convert('P')
                            obj_ids = _extract_obj_ids(np.array(mask, np.uint8))
                            self.samples.append((video_name, frame_idx, obj_ids[0] if obj_ids else 1))

        self.logger = logging.getLogger(__name__)
        self.logger.info(f'load : {len(self.video_name_list)} videos, {len(self.samples)} samples.')

        self.random_affine = mytrans.RandomAffine(
                degrees=5,
                translate=(0.02, 0.02),
                scale=(0.98, 1.02),
                shear=2
            )
        self.resize = mytrans.Resize(output_size)
        self.to_onehot = mytrans.ToOnehot(max_obj_n)
        self.max_obj_n = max_obj_n

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_name, frame_idx, obj_id = self.samples[idx]
        video = self.data[video_name]

        rgb_path = os.path.join(self.rgb_root, video[self.rgb_key][frame_idx])
        rgb = load_rgb(rgb_path, self.resize)

        mask = Image.open(os.path.join(self.root, video[self.label_mode][frame_idx])).convert('P')
        voxel = torch.from_numpy(np.load(os.path.join(self.root, video[self.data_mode][frame_idx])))
        voxel, mask = self.resize(voxel, mask)
        voxel, mask, rgb, _ = self.random_affine(voxel, mask, rgb)
        mask = self.to_onehot(np.array(mask, np.uint8), [obj_id])

        voxels = torch.zeros((1, self.dim, *self.output_size), dtype=torch.float)
        masks = torch.zeros((1, self.max_obj_n, *self.output_size), dtype=torch.float)
        voxels[0] = voxel
        masks[0] = mask

        valid_obj_mask = torch.zeros((1, self.max_obj_n), dtype=torch.float)
        valid_obj_mask[0, 0] = 1.0
        if masks[0, 1].sum() > 0:
            valid_obj_mask[0, 1] = 1.0

        info = {
            'name': video_name,
            'idx_list': [frame_idx],
            'valid_obj_mask': valid_obj_mask,
            'rgb': rgb,
            'rgb_path': rgb_path,
        }

        return voxels, masks, 2, info


class DataTest(data.Dataset):
    r'''
    - root: data root path, str
    - output_size: output size of image and mask, tuple
    - imset: test sequence txt, str
    - max_obj_n: maximum number of objects in a image for testing, int
    '''

    def __init__(self, root, output_size, imset, max_obj_n, data_mode, label_mode, dim, rgb_key, rgb_root):
        self.root = root
        self.output_size = output_size
        self.data_mode = data_mode
        self.len_str = 'event_len'
        self.label_mode = label_mode
        self.dim = dim
        self.rgb_key = rgb_key
        self.rgb_root = rgb_root

        with open(os.path.join(root, 'data.json')) as f:
            self.data = json.load(f)

        self.to_onehot = mytrans.ToOnehot(max_obj_n)
        self.max_obj_n = max_obj_n
        self.resize = mytrans.Resize(self.output_size)

        self.samples = []
        with open(os.path.join(root, imset), 'r') as lines:
            for line in lines:
                video_name = line.strip()
                if len(video_name) > 0:
                    length = self.data[video_name][self.len_str]
                    if length > 1:
                        for frame_idx in range(length):
                            mask = Image.open(os.path.join(self.root, self._mask_path(video_name, frame_idx))).convert('P')
                            for _ in _extract_obj_ids(np.array(mask, np.uint8)) or [1]:
                                self.samples.append((video_name, frame_idx))

    def _mask_path(self, video_name, frame_idx):
        mask_list = self.data[video_name][self.label_mode]
        return mask_list[frame_idx] if frame_idx < len(mask_list) else mask_list[0]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_name, frame_idx = self.samples[idx]
        video = self.data[video_name]

        voxel = np.load(os.path.join(self.root, video[self.data_mode][frame_idx]))
        _, h, w = voxel.shape

        rgb_path = os.path.join(self.rgb_root, video[self.rgb_key][frame_idx])
        rgb = load_rgb(rgb_path, self.resize)

        mask = Image.open(os.path.join(self.root, self._mask_path(video_name, frame_idx))).convert('P')
        voxel, mask = self.resize(torch.from_numpy(voxel), mask)
        mask = np.array(mask, np.uint8)
        obj_id = _select_single_obj_id(mask)
        mask = self.to_onehot(mask, [1] if obj_id is None else [obj_id])

        voxels = torch.zeros((1, self.dim, *self.output_size), dtype=torch.float)
        masks = torch.zeros((1, self.max_obj_n, *self.output_size), dtype=torch.float)
        voxels[0] = voxel
        masks[0] = mask

        valid_obj_mask = torch.zeros((1, self.max_obj_n), dtype=torch.float)
        valid_obj_mask[0, 0] = 1.0
        if masks[0, 1].sum() > 0:
            valid_obj_mask[0, 1] = 1.0

        info = {
            'name': f"{video_name}_{frame_idx}",
            'original_size': (h, w),
            'valid_obj_mask': valid_obj_mask,
            'rgb': rgb,
            'rgb_path': rgb_path,
        }
        return voxels, masks, 2, info


def build_dataset(cfg, mode):
    train = mode == 'train'
    datasets_list = []
    weights = []
    for ds_cfg in cfg.DATA.DATASETS:
        dtype = ds_cfg['type']
        if dtype == 'eos':
            ds = (DataTrain if train else DataTest)(
                root=ds_cfg['event_root'],
                output_size=cfg.DATA.SIZE,
                imset='event_train.txt' if train else 'event_test.txt',
                max_obj_n=cfg.DATA.TRAIN.MAX_OBJECTS,
                data_mode=cfg.DATA.TRAIN.DATA_MODE,
                label_mode=cfg.DATA.TRAIN.LABEL_MODE,
                dim=cfg.MODEL.INPUT_DIM,
                rgb_key=ds_cfg['rgb_key'],
                rgb_root=ds_cfg['rgb_root'],
            )
        elif dtype == 'dsec':
            ds = (DSECClipDataset if train else DSECTestDataset)(
                root=ds_cfg['event_root'],
                ann_file=ds_cfg['ann_json'],
                output_size=cfg.DATA.SIZE,
                max_obj_n=cfg.DATA.TRAIN.MAX_OBJECTS,
                dim=cfg.MODEL.INPUT_DIM,
                timestamps_root=ds_cfg['timestamps_root'],
                rgb_root=ds_cfg['rgb_root'],
            )
        elif dtype == 'n-imagenet':
            ds = NImagenetDataset(
                ann_root=ds_cfg['ann_root'],
                event_root=ds_cfg['event_root'],
                rgb_root=ds_cfg['rgb_root'],
                split='train' if train else 'val',
                output_size=cfg.DATA.SIZE,
                dim=cfg.MODEL.INPUT_DIM,
                max_obj_n=cfg.DATA.TRAIN.MAX_OBJECTS,
            )
        else:
            raise ValueError(f"Unknown dataset type: {dtype}")
        datasets_list.append(ds)
        weights.append(ds_cfg['weight'])

    if train:
        return MixedDataset(datasets_list, weights)
    print(f"Mixed Validation: Concatenating {len(datasets_list)} datasets.")
    return data.ConcatDataset(datasets_list)
