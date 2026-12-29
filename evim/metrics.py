import cv2
import numpy as np


def region_similarity(pred, gt):
    inter = np.sum(pred & gt)
    union = np.sum(pred | gt)
    return 1.0 if np.isclose(union, 0) else inter / union


def _boundary(seg):
    e = np.zeros_like(seg)
    s = np.zeros_like(seg)
    se = np.zeros_like(seg)
    e[:, :-1] = seg[:, 1:]
    s[:-1, :] = seg[1:, :]
    se[:-1, :-1] = seg[1:, 1:]
    b = seg ^ e | seg ^ s | seg ^ se
    b[-1, :] = seg[-1, :] ^ e[-1, :]
    b[:, -1] = seg[:, -1] ^ s[:, -1]
    b[-1, -1] = 0
    return b


def contour_accuracy(pred, gt, bound_th=0.008):
    r = int(np.ceil(bound_th * np.linalg.norm(pred.shape)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    pred_b = _boundary(pred)
    gt_b = _boundary(gt)
    pred_dil = cv2.dilate(pred_b.astype(np.uint8), kernel)
    gt_dil = cv2.dilate(gt_b.astype(np.uint8), kernel)
    n_pred = np.sum(pred_b)
    n_gt = np.sum(gt_b)
    if n_pred == 0 and n_gt > 0:
        precision, recall = 1, 0
    elif n_pred > 0 and n_gt == 0:
        precision, recall = 0, 1
    elif n_pred == 0 and n_gt == 0:
        precision, recall = 1, 1
    else:
        precision = np.sum(pred_b * gt_dil) / float(n_pred)
        recall = np.sum(gt_b * pred_dil) / float(n_gt)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def clip_scores(pred, gt, valid):
    js, fs = [], []
    for t in range(len(gt)):
        if float(valid[t]) < 0.5:
            continue
        p = pred[t] == 1
        g = gt[t] == 1
        js.append(float(region_similarity(p, g)))
        fs.append(float(contour_accuracy(p, g)))
    j = float(np.mean(js)) if js else 0.0
    f = float(np.mean(fs)) if fs else 0.0
    return j, f, len(js)


def summarize(rows):
    pairs = sum(r["pairs"] for r in rows)
    clip_j = float(np.mean([r["J"] for r in rows]))
    clip_f = float(np.mean([r["F"] for r in rows]))
    pw_j = sum(r["J"] * r["pairs"] for r in rows if r["pairs"] > 0) / pairs
    pw_f = sum(r["F"] * r["pairs"] for r in rows if r["pairs"] > 0) / pairs
    return {
        "clips": len(rows),
        "pairs": pairs,
        "J": pw_j,
        "F": pw_f,
        "J&F": 0.5 * (pw_j + pw_f),
        "clip_average": {"J": clip_j, "F": clip_f, "J&F": 0.5 * (clip_j + clip_f)},
    }
