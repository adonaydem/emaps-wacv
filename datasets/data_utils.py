import torch
import numpy as np


def multibatch_collate_fn(batch):
    max_t = 0

    for sample in batch:
        t = sample[0].shape[0]
        if t > max_t:
            max_t = t

    padded_frames_list = []
    padded_masks_list = []

    for sample in batch:
        frames = sample[0]
        masks = sample[1]
        t = frames.shape[0]

        if t < max_t:
            pad_len = max_t - t
            pad_f = torch.zeros((pad_len, *frames.shape[1:]), dtype=frames.dtype)
            frames_padded = torch.cat([frames, pad_f], dim=0)

            pad_m = torch.zeros((pad_len, *masks.shape[1:]), dtype=masks.dtype)
            masks_padded = torch.cat([masks, pad_m], dim=0)
        else:
            frames_padded = frames
            masks_padded = masks

        padded_frames_list.append(frames_padded)
        padded_masks_list.append(masks_padded)

    frames = torch.stack(padded_frames_list)
    masks = torch.stack(padded_masks_list)

    objs = [torch.LongTensor([sample[2]]) for sample in batch]
    objs = torch.cat(objs, dim=0)

    try:
        info = [sample[3] for sample in batch]
        for i, sample in enumerate(batch):
             info[i]['actual_t'] = sample[0].shape[0]
    except IndexError:
        info = None

    return frames, masks, objs, info


def events_to_voxel_grid(events, num_bins=5, width=346, height=260):
    """
    Build a voxel grid with bilinear interpolation in the time domain from a set of events.
    """

    events = np.asarray(events)
    assert (events.ndim == 2 and events.shape[1] == 4)
    assert (num_bins > 0)
    assert (width > 0)
    assert (height > 0)

    if events.shape[0] == 0:
        return np.zeros((num_bins, height, width), np.float32)

    voxel_grid = np.zeros((num_bins, height, width), np.float32).ravel()

    t = events[:, 0].astype(np.float64, copy=False)
    is_time_unsorted = bool(t.shape[0] >= 2 and np.any(np.diff(t) < 0))
    if is_time_unsorted:
        first_stamp = float(np.min(t))
        last_stamp = float(np.max(t))
    else:
        first_stamp = float(t[0])
        last_stamp = float(t[-1])

    deltaT = last_stamp - first_stamp
    if deltaT == 0:
        deltaT = 1.0

    ts_raw = (num_bins - 1) * (t - first_stamp) / deltaT
    ts = np.clip(ts_raw, 0.0, float(num_bins - 1)).astype(np.float32, copy=False)
    xs = events[:, 1].astype(np.int64, copy=False)
    ys = events[:, 2].astype(np.int64, copy=False)

    p_raw = events[:, 3].astype(np.float32, copy=False)
    pols = np.where(p_raw > 0.0, 1.0, -1.0).astype(np.float32, copy=False)

    tis = np.floor(ts).astype(np.int64, copy=False)
    dts = ts - tis
    vals_left = pols * (1.0 - dts)
    vals_right = pols * dts

    valid_base = (
        (xs >= 0)
        & (xs < width)
        & (ys >= 0)
        & (ys < height)
        & (tis >= 0)
        & (tis < num_bins)
    )

    valid_left = valid_base
    np.add.at(
        voxel_grid,
        xs[valid_left] + ys[valid_left] * width + tis[valid_left] * width * height,
        vals_left[valid_left],
    )

    valid_right = valid_base & ((tis + 1) < num_bins)
    np.add.at(
        voxel_grid,
        xs[valid_right] + ys[valid_right] * width + (tis[valid_right] + 1) * width * height,
        vals_right[valid_right],
    )

    return np.reshape(voxel_grid, (num_bins, height, width))
events_to_voxel_grid_exp = events_to_voxel_grid
