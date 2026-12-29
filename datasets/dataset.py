import os
import numpy as np
import json
import torch
from torch.utils import data
from typing import List

import datasets.transform as mytrans
import logging
from PIL import Image
from datasets.dsec_dataset import DSECClipDataset, DSECTestDataset
from datasets.data_utils import events_to_voxel_grid_exp


def _extract_obj_ids(mask: np.ndarray) -> List[int]:
    labels = np.unique(mask)
    return [int(v) for v in labels if v != 0]


class DataTrain(data.Dataset):
    r'''
    - root: data root path, str
    - output_size: output size of image and mask, tuple
    - imset: train sequence txt, str
    - clip_n: number of video clip for training, int
    - max_obj_n: maximum number of objects in a image for training, int
    '''

    def __init__(self, root, output_size, imset, max_obj_n, clip_n, stride, data_mode, label_mode, dim):
        self.root = root
        self.clip_n = clip_n
        self.stride = max(1, int(stride))
        self.output_size = output_size
        self.dim = dim
        self.data_mode = data_mode
        self.len_str = 'event_len'
        self.label_mode = label_mode

        with open(os.path.join(root, 'data.json')) as f:
            self.data = json.load(f)

        self.video_name_list = list()
        self.samples = []
        self.obj_counts = []
        with open(os.path.join(root, imset), 'r') as lines:
            for line in lines:
                video_name = line.strip()
                if len(video_name) > 0:
                    length = self.data[video_name][self.len_str]
                    if length >= self.clip_n:
                        self.video_name_list.append(video_name)
                        image_list = self.data[video_name][self.label_mode]
                        for start_idx in range(0, length - self.clip_n + 1, self.stride):
                            mask_path = os.path.join(self.root, image_list[start_idx])
                            mask = Image.open(mask_path).convert('P')
                            obj_ids = _extract_obj_ids(np.array(mask, np.uint8))

                            if len(obj_ids) == 0:
                                continue

                            capacity = max_obj_n - 1
                            track_chunks = [obj_ids[i:i+capacity] for i in range(0, len(obj_ids), capacity)]

                            for chunk in track_chunks:
                                self.samples.append((video_name, start_idx, chunk))
                                self.obj_counts.append(len(chunk))
                                self.samples.append((video_name, start_idx, chunk))
                                self.obj_counts.append(len(chunk))

        self.logger = logging.getLogger(__name__)
        self.logger.info(f'load : {len(self.video_name_list)} videos, {len(self.samples)} samples.')

        self.random_affine = mytrans.RandomAffine(
                degrees=15,
                translate=(0.05, 0.05),
                scale=(0.98, 1.02),
                shear=7
            )
        self.resize = mytrans.Resize(output_size)

        self.to_onehot = mytrans.ToOnehot(max_obj_n, shuffle=True)
        self.max_obj_n = max_obj_n

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_name, start_idx, obj_ids = self.samples[idx]

        voxel_list = self.data[video_name][self.data_mode]
        image_list = self.data[video_name][self.label_mode]

        img_n = self.data[video_name][self.len_str]

        idx_list = list(range(start_idx, start_idx + min(self.clip_n, img_n)))

        voxels = torch.zeros((self.clip_n, self.dim, *self.output_size), dtype=torch.float)
        masks = torch.zeros((self.clip_n, self.max_obj_n, *self.output_size), dtype=torch.float)

        obj_list = obj_ids
        obj_n = len(obj_list) + 1
        for i, frame_idx in enumerate(idx_list):
            mask = Image.open(os.path.join(self.root, image_list[frame_idx])).convert('P')
            voxel_path = os.path.join(self.root, voxel_list[frame_idx])
            events_np = np.load(voxel_path).astype(np.float64)
            w0, h0 = mask.size
            voxel = events_to_voxel_grid_exp(events_np, num_bins=self.dim, width=w0, height=h0)
            voxel = torch.from_numpy(voxel)
            voxel, mask = self.resize(voxel, mask)

            voxel, mask, _ = self.random_affine(voxel, mask)
            mask = np.array(mask, np.uint8)

            mask, _ = self.to_onehot(mask, obj_list)

            voxels[i] = voxel
            masks[i] = mask

        valid_obj_mask = torch.zeros((self.clip_n, self.max_obj_n), dtype=torch.float)
        valid_obj_mask[:, 0] = 1.0

        valid_obj_mask[:, 1:obj_n] = 1.0

        info = {
            'name': video_name,
            'idx_list': idx_list,
            'track_ids': [int(x) for x in obj_list],
            'valid_obj_mask': valid_obj_mask
        }

        return voxels, masks, obj_n, info


class DataTest(data.Dataset):
    r'''
    - root: data root path, str
    - output_size: output size of image and mask, tuple
    - imset: test sequence txt, str
    - max_obj_n: maximum number of objects in a image for testing, int
    - clip_n: number of frames per clip, int
    - stride: sliding window step (like train)
    '''

    def __init__(self, root, output_size, imset, max_obj_n, clip_n, stride, data_mode, label_mode, dim):
        self.root = root
        self.output_size = output_size
        self.data_mode = data_mode
        self.label_mode = label_mode
        self.len_str = 'event_len'
        self.dim = dim
        self.clip_n = clip_n
        self.stride = max(1, int(stride))
        self.max_obj_n = max_obj_n

        with open(os.path.join(root, 'data.json')) as f:
            self.data = json.load(f)

        self.resize = mytrans.Resize(self.output_size)
        self.to_onehot = mytrans.ToOnehot(self.max_obj_n, shuffle=False)

        self.video_name_list = []
        self.samples = []
        self.obj_counts = []

        with open(os.path.join(root, imset), 'r') as lines:
            for line in lines:
                video_name = line.strip()
                if not video_name:
                    continue

                length = self.data[video_name][self.len_str]
                if length < self.clip_n:
                    continue

                self.video_name_list.append(video_name)

                mask_list = self.data[video_name][self.label_mode]

                for start_idx in range(0, length - self.clip_n + 1, self.stride):
                    mask_path = os.path.join(self.root, mask_list[start_idx])
                    mask = Image.open(mask_path).convert('P')
                    obj_ids = _extract_obj_ids(np.array(mask, np.uint8))

                    if len(obj_ids) == 0:
                        continue

                    capacity = self.max_obj_n - 1
                    track_chunks = [obj_ids[i:i + capacity] for i in range(0, len(obj_ids), capacity)]

                    for chunk in track_chunks:
                        self.samples.append((video_name, start_idx, chunk))
                        self.obj_counts.append(len(chunk))

        self.logger = logging.getLogger(__name__)
        self.logger.info(f'load : {len(self.video_name_list)} videos, {len(self.samples)} samples.')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_name, start_idx, obj_ids = self.samples[idx]

        voxel_list = self.data[video_name][self.data_mode]
        mask_list = self.data[video_name][self.label_mode]
        img_n = self.data[video_name][self.len_str]

        idx_list = list(range(start_idx, start_idx + min(self.clip_n, img_n)))

        voxels = torch.zeros((self.clip_n, self.dim, *self.output_size), dtype=torch.float)
        masks = torch.zeros((self.clip_n, self.max_obj_n, *self.output_size), dtype=torch.float)

        obj_list = obj_ids
        obj_n = len(obj_list) + 1

        for i, frame_idx in enumerate(idx_list):
            mask = Image.open(os.path.join(self.root, mask_list[frame_idx])).convert('P')
            voxel_path = os.path.join(self.root, voxel_list[frame_idx])
            events_np = np.load(voxel_path).astype(np.float64)
            w0, h0 = mask.size
            voxel = events_to_voxel_grid_exp(events_np, num_bins=self.dim, width=w0, height=h0)
            voxel = torch.from_numpy(voxel)

            voxel, mask = self.resize(voxel, mask)
            mask = np.array(mask, np.uint8)

            mask, _ = self.to_onehot(mask, obj_list)

            voxels[i] = voxel
            masks[i] = mask

        valid_obj_mask = torch.zeros((self.clip_n, self.max_obj_n), dtype=torch.float)
        valid_obj_mask[:, 0] = 1.0
        valid_obj_mask[:, 1:obj_n] = 1.0

        info = {
            'name': video_name,
            'idx_list': idx_list,
            'track_ids': [int(x) for x in obj_list],
            'valid_obj_mask': valid_obj_mask
        }

        return voxels, masks, obj_n, info


def build_train_datasets(cfg):
    datasets_list = []
    weights = []
    for ds_cfg in cfg.DATA.DATASETS:
        dtype = ds_cfg['type']
        root = ds_cfg['event_root']

        if dtype == 'eos':
            ds = DataTrain(
                root=root,
                output_size=cfg.DATA.SIZE,
                imset='event_train.txt',
                max_obj_n=cfg.DATA.TRAIN.MAX_OBJECTS,
                clip_n=cfg.DATA.TRAIN.FRAMES_PER_CLIP,
                stride=cfg.DATA.TRAIN.FRAMES_PER_CLIP / 2,
                data_mode=cfg.DATA.TRAIN.DATA_MODE,
                label_mode=cfg.DATA.TRAIN.LABEL_MODE,
                dim=cfg.MODEL.INPUT_DIM,
            )
        elif dtype == 'dsec':
            ds = DSECClipDataset(
                root=root,
                ann_file=ds_cfg['ann_json'],
                output_size=cfg.DATA.SIZE,
                clip_n=cfg.DATA.TRAIN.FRAMES_PER_CLIP,
                stride=cfg.DATA.TRAIN.FRAMES_PER_CLIP * 2,
                max_obj_n=cfg.DATA.TRAIN.MAX_OBJECTS,
                timestamps_root=ds_cfg['timestamps_root'],
                dim=cfg.MODEL.INPUT_DIM,
            )
        else:
            raise ValueError(f"Unknown dataset type: {dtype}")

        datasets_list.append(ds)
        weights.append(ds_cfg['weight'])

    return datasets_list, weights


def build_eval_datasets(cfg):
    datasets_list = []
    weights = []
    for ds_cfg in cfg.DATA.DATASETS:
        dtype = ds_cfg['type']
        root = ds_cfg['event_root']

        if dtype == 'eos':
            ds = DataTest(
                root=root,
                output_size=cfg.DATA.SIZE,
                imset='event_test.txt',
                max_obj_n=5,
                clip_n=cfg.DATA.TRAIN.FRAMES_PER_CLIP,
                stride=cfg.DATA.TRAIN.FRAMES_PER_CLIP,
                data_mode=cfg.DATA.TRAIN.DATA_MODE,
                label_mode=cfg.DATA.TRAIN.LABEL_MODE,
                dim=cfg.MODEL.INPUT_DIM,
            )
        elif dtype == 'dsec':
            ds = DSECTestDataset(
                root=root,
                ann_file=ds_cfg['ann_json'],
                output_size=cfg.DATA.SIZE,
                dim=cfg.MODEL.INPUT_DIM,
                timestamps_root=ds_cfg['timestamps_root'],
                max_obj_n=5,
                clip_n=cfg.DATA.TRAIN.FRAMES_PER_CLIP,
            )

        datasets_list.append(ds)
        weights.append(ds_cfg['weight'])

    return datasets_list, weights
