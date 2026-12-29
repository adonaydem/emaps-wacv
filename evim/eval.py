import argparse
import csv
import json
import logging
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT]
sys.path += [os.path.join(ROOT, "ECOS"), os.path.join(ROOT, "TinySAMVideo")]

from tinysam import sam_model_registry
from models.sam_ev import SAM_EV
from datasets.dsec_dataset import ClipSpec, DSECTestDataset
from utils.utils import EasyDict
from evim.metrics import clip_scores, summarize

BENCHMARKS = sorted(f[:-5] for f in os.listdir(os.path.join(HERE, "benchmarks")) if f.endswith(".json"))
CHUNK = 20
MODEL_CFG = EasyDict(MODEL=EasyDict(INPUT_DIM=5, NORM="GN", HIDDEN_DIM=256, TYPE="ECOS"))
logger = logging.getLogger("evim")


def parse_args():
    p = argparse.ArgumentParser(description="Prompt-once VOS evaluation of E-MAPS on EViM500, EViM1000 and EViM-HM.")
    p.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dsec-root", required=True)
    p.add_argument("--ann-file", required=True)
    p.add_argument("--timestamps-root", default=os.path.join(HERE, "timestamps"))
    p.add_argument("--output-dir", required=True)
    p.add_argument("--save-predictions", action="store_true")
    p.add_argument("--max-clips", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


class BenchmarkClips(DSECTestDataset):
    def __init__(self, entries, **kwargs):
        super().__init__(clip_n=CHUNK, max_obj_n=11, **kwargs)
        vid_by_seq = {v["meta"]["sequence"]: vid for vid, v in self._video_by_id.items() if (v.get("meta") or {}).get("split") == "test"}
        self.entries, self.clips, self.chunks = entries, [], []
        for e in entries:
            vid, tracks, end = vid_by_seq[e["sequence"]], tuple(e["label_track_ids"]), e["start_frame"] + e["num_frames"]
            ids = []
            for s in range(e["start_frame"], end, CHUNK):
                idx_list = tuple(range(s, min(s + CHUNK, end)))
                valid = np.ones((len(idx_list), self.max_obj_n), dtype=np.uint8)
                for t, k in enumerate(idx_list):
                    fmap = self._frame_tracks.get((vid, k), {})
                    for ch, tid in enumerate(tracks, start=1):
                        if tid in fmap and fmap[tid] is None:
                            valid[t, ch] = 0
                ids.append(len(self.clips))
                self.clips.append(ClipSpec(vid_id=vid, start_idx=s, idx_list=idx_list, track_ids=tracks, valid_obj_mask=valid))
            self.chunks.append(ids)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        e = self.entries[i]
        ch = 1 + e["label_track_ids"].index(e["track_id"])
        events, target, valid = [], [], []
        for c in self.chunks[i]:
            n = len(self.clips[c].idx_list)
            ev, m, _, info = super().__getitem__(c)
            events.append(ev[:n])
            target.append(m[:n, ch:ch + 1])
            valid.append(info["valid_obj_mask"][:, ch])
        target = torch.cat(target)
        obj = torch.cat([1.0 - torch.clamp(target, 0.0, 1.0), target], dim=1)
        return torch.cat(events), obj, (torch.cat(valid).numpy() > 0.5).astype(np.float32)


def first(batch):
    return batch[0]


@torch.inference_mode()
def run_clip(model, events, masks, device):
    T, _, H, W = events.shape
    model.reset_state()
    ev0 = events[0:1].to(device, non_blocking=True)
    gt0 = (masks[0:1, 1:2] > 0.5).to(device, non_blocking=True)
    features, model.seg_states = model.seg_backbone(ev0, model.seg_states)
    model.memory.initialize_memory(ev0, gt0, features[2])
    del ev0, gt0, features
    gt_ids = [torch.argmax(masks[t, :2], dim=0).numpy().astype(np.int16) for t in range(T)]
    pred_ids = [gt_ids[0]]
    time_sum = 0.0
    for t in range(1, T):
        tic = time.time()
        ev_t = events[t:t + 1].to(device, non_blocking=True)
        out_masks, out_iou = model.step(ev_t, points=None, boxes=None, val=True, mem_update_masks=None)
        best, _, _ = model._select_best_masks(out_masks, out_iou, None)
        logits = best.squeeze(2)
        logits = torch.cat([torch.zeros((1, 1, H, W), device=logits.device, dtype=logits.dtype), logits], dim=1)
        pred = torch.argmax(logits, dim=1)[0]
        time_sum += time.time() - tic
        pred_ids.append(pred.to("cpu", dtype=torch.int16).numpy())
    model.reset_state()
    return np.stack(pred_ids), np.stack(gt_ids), time_sum, T - 1


def build_model(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    model = SAM_EV(MODEL_CFG, sam_model_registry["vit_t"](checkpoint=None), mpg_tokens=int(state["mpg.match_query.weight"].shape[0])).to(device)
    model.bn_chunk_size = 1
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s", handlers=[logging.FileHandler(os.path.join(args.output_dir, "eval.log")), logging.StreamHandler()])
    torch.set_grad_enabled(False)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    with open(os.path.join(HERE, "benchmarks", f"{args.benchmark}.json")) as f:
        entries = json.load(f)
    entries = entries[:args.max_clips or len(entries)]
    dataset = BenchmarkClips(entries, root=args.dsec_root, ann_file=args.ann_file, output_size=(384, 384), split="test", window_us=50000, dim=5, timestamps_root=args.timestamps_root)
    logger.info(f"{args.benchmark}: {len(entries)} clips, {sum(e['num_frames'] for e in entries)} frames")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=first, pin_memory=True, prefetch_factor=1 if args.num_workers > 0 else None)

    device = torch.device(args.device)
    model = build_model(args.checkpoint, device)
    logger.info(f"Loaded {args.checkpoint}")
    if args.save_predictions:
        os.makedirs(os.path.join(args.output_dir, "predictions"), exist_ok=True)

    rows, time_total, frames_total = [], 0.0, 0
    for e, (ev, obj, valid) in zip(entries, tqdm(loader, desc=args.benchmark, dynamic_ncols=True)):
        pred, gt, time_sum, n_frames = run_clip(model, ev, obj, device)
        j, f, pairs = clip_scores(pred[1:], gt[1:], valid[1:])
        rows.append({"sequence": e["sequence"], "start_frame": e["start_frame"], "num_frames": e["num_frames"], "track_id": e["track_id"], "J": j, "F": f, "J&F": 0.5 * (j + f), "pairs": pairs})
        time_total += time_sum
        frames_total += n_frames
        if args.save_predictions:
            np.savez_compressed(os.path.join(args.output_dir, "predictions", f"{e['sequence']}_{e['start_frame']}_{e['track_id']}.npz"), pred=pred, gt=gt, valid=valid)

    with open(os.path.join(args.output_dir, "per_clip.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sequence", "start_frame", "num_frames", "track_id", "J", "F", "J&F", "pairs"])
        w.writeheader()
        w.writerows(rows)
    summary = dict(benchmark=args.benchmark, checkpoint=os.path.abspath(args.checkpoint), ann_file=os.path.abspath(args.ann_file), **summarize(rows), fps=frames_total / max(time_total, 1e-9))
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"{args.benchmark}: J {summary['J']:.4f}  F {summary['F']:.4f}  J&F {summary['J&F']:.4f}  ({summary['clips']} clips, {summary['pairs']} frames, {summary['fps']:.1f} FPS)")


if __name__ == "__main__":
    main()
