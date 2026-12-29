import argparse
import json
import logging
import math
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path += [os.path.join(ROOT, "ECOS"), os.path.join(ROOT, "TinySAMVideo")]

from tinysam import sam_model_registry

from models.sam_ev import SAM_EV
from datasets import BucketBatchSampler, MixedDataLoader, build_eval_datasets, build_train_datasets, multibatch_collate_fn
from utils import funcs
from utils.utils import AverageMeter, EarlyStopping, EasyDict, SummaryWriter, setup_seed, warmup_cosine

logger = logging.getLogger(__name__)


def load_config(path):
    with open(path) as f:
        datasets = json.load(f)["datasets"]
    return EasyDict(
        DATA=EasyDict(
            DATASETS=datasets,
            SIZE=(384, 384),
            TRAIN=EasyDict(FRAMES_PER_CLIP=10, MAX_OBJECTS=5, DATA_MODE="event_ori", LABEL_MODE="event_label_format"),
        ),
        MODEL=EasyDict(INPUT_DIM=5, NORM="GN", HIDDEN_DIM=256, TYPE="ECOS"),
    )


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def no_decay(name):
    name = name.lower()
    return name.endswith(".bias") or "bn" in name or "norm" in name or "ln" in name


def linear_decay(start, end, epoch, epochs):
    if epochs <= 1:
        return end
    return start + (end - start) * (epoch / (epochs - 1))


def focal_loss(pred_masks, gt_masks, gamma=2.0):
    """pred_masks: [B, N, K, H, W] logits, gt_masks: [B, N, H, W]; returns [B, N, K]."""
    targets = gt_masks.to(dtype=pred_masks.dtype).unsqueeze(2).expand(-1, -1, pred_masks.shape[2], -1, -1)
    prob = pred_masks.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(pred_masks, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)
    alpha_t = 0.25 * targets + 0.75 * (1 - targets)
    return (alpha_t * loss).mean(dim=(3, 4))


def compute_loss(pred_masks, gt_masks, pred_occ, gt_valid, pred_iou, w_occ, w_iou, lambda_m=1.0, w_dice=5.0, w_bce=1.0):
    """
    pred_masks: [B, N, K, H, W] logits, gt_masks: [B, N, H, W],
    pred_occ, pred_iou: [B, N, K], gt_valid: [B, N]
    """
    pred_probs = torch.sigmoid(pred_masks)
    gt_exp = gt_masks.unsqueeze(2).to(dtype=pred_masks.dtype)

    intersection = (pred_probs * gt_exp).sum(dim=(3, 4))
    union = pred_probs.sum(dim=(3, 4)) + gt_exp.sum(dim=(3, 4))
    dice = 1 - (2 * intersection + 1) / (union + 1)
    mask_focal = focal_loss(pred_masks, gt_masks)

    gt_occ = (gt_masks.flatten(2).sum(dim=2) == 0).float().unsqueeze(2).expand(-1, -1, pred_occ.shape[2])
    occ_bce = F.binary_cross_entropy_with_logits(pred_occ, gt_occ, reduction="none")
    occ_prob = pred_occ.sigmoid()
    p_t = occ_prob * gt_occ + (1 - occ_prob) * (1 - gt_occ)
    occ_focal = occ_bce * ((1 - p_t) ** 2.0)
    occ_focal = (0.75 * gt_occ + 0.25 * (1 - gt_occ)) * occ_focal

    best_idx = torch.argmin(w_dice * dice + w_bce * mask_focal, dim=2).unsqueeze(2)
    best_dice = torch.gather(dice, 2, best_idx).squeeze(2)
    best_focal = torch.gather(mask_focal, 2, best_idx).squeeze(2)
    best_occ = torch.gather(occ_focal, 2, best_idx).squeeze(2)

    inter_iou = (pred_probs * gt_exp).sum(dim=(3, 4))
    union_iou = pred_probs.sum(dim=(3, 4)) + gt_exp.sum(dim=(3, 4)) - inter_iou
    iou_target = (inter_iou + 1e-6) / (union_iou + 1e-6)
    iou_loss = F.l1_loss(pred_iou.to(dtype=pred_masks.dtype), iou_target.detach(), reduction="none").mean(dim=2)

    valid = gt_valid > 0.5
    if valid.sum() > 0:
        seg_loss = (w_dice * best_dice + w_bce * best_focal)[valid].mean()
        dice_loss = best_dice[valid].mean()
        occ_loss = best_occ[valid].mean()
        iou_loss = iou_loss[valid].mean()
        focal = best_focal[valid].mean()
    else:
        seg_loss, dice_loss, occ_loss, iou_loss, focal = (torch.tensor(0.0, device=pred_masks.device) for _ in range(5))

    total_loss = lambda_m * seg_loss + w_occ * occ_loss + w_iou * iou_loss
    return total_loss, dice_loss, focal, occ_loss, iou_loss, best_dice


def iou_selected_dice(pred_masks, pred_iou, gt_masks, gt_valid):
    """Dice score of the mask with the highest predicted IoU, averaged over valid objects."""
    B, N, K, H, W = pred_masks.shape
    idx = torch.argmax(pred_iou, dim=2).view(B, N, 1, 1, 1).expand(-1, -1, 1, H, W)
    pred = torch.sigmoid(torch.gather(pred_masks, 2, idx).squeeze(2))
    gt = gt_masks.to(dtype=pred.dtype)
    dice = (2.0 * (pred * gt).sum(dim=(2, 3)) + 1e-6) / (pred.sum(dim=(2, 3)) + gt.sum(dim=(2, 3)) + 1e-6)
    valid = gt_valid > 0.5
    if valid.any():
        return dice[valid].mean()
    return torch.zeros((), device=pred_masks.device)


def valid_objects(info, n_frames, n_obj_cap, device):
    valid_frames = torch.zeros((len(info), n_frames), device=device)
    for i, item in enumerate(info):
        valid_frames[i, : item["actual_t"]] = 1.0
    masks = [item["valid_obj_mask"] for item in info]
    valid = torch.stack([torch.cat([m, m.new_zeros(n_frames - len(m), m.shape[1])]) for m in masks]).to(device).float()
    valid = valid[:, :, 1:]
    if n_obj_cap > 0:
        valid = valid[:, :, :n_obj_cap]
    return valid * valid_frames.unsqueeze(2), valid_frames


def point_prompts(masks, n_fg, n_bg, select=lambda i, n: True, random_count=False, prompted=None):
    masks_np = masks.cpu().numpy()
    coords, labels = [], []
    for i in range(masks_np.shape[0]):
        obj_coords, obj_labels = [], []
        for n in range(masks_np.shape[1]):
            if select(i, n):
                if prompted is not None:
                    prompted[i, n] = True
                m = masks_np[i, n]
                pts_f, _ = funcs.get_first_prompt(m, prompt_num=-1 if random_count else n_fg, max_prompt_num=n_fg, region_type="largest_1")
                pts_b, _ = funcs.get_first_prompt(1 - m, prompt_num=-1 if random_count else n_bg, max_prompt_num=n_bg, region_type="largest_1")
                pts_b[:, 2] = np.where(pts_b[:, 2] == 1, 0, pts_b[:, 2])
                pts = np.concatenate([pts_f, pts_b], axis=0)
                obj_coords.append(torch.from_numpy(pts[:, :2]).float())
                obj_labels.append(torch.from_numpy(pts[:, 2]).float())
            else:
                obj_coords.append(torch.zeros(n_fg + n_bg, 2))
                obj_labels.append(torch.full((n_fg + n_bg,), -1.0))
        coords.append(torch.stack(obj_coords).to(masks.device))
        labels.append(torch.stack(obj_labels).to(masks.device))
    return torch.stack(coords), torch.stack(labels)


def gt_boxes(masks, valid):
    masks_np = masks.detach().cpu().numpy()
    boxes = np.zeros((*masks_np.shape[:2], 4), dtype=np.float32)
    for i in range(boxes.shape[0]):
        for n in range(boxes.shape[1]):
            if valid[i, n] <= 0.5:
                continue
            m = (masks_np[i, n] > 0.5).astype(np.uint8)
            if m.sum() > 0:
                boxes[i, n] = np.array(funcs.MaskToBoxSimple(m, random_thre=0.0), dtype=np.float32)
    return torch.from_numpy(boxes).to(masks.device)


class Trainer:
    def __init__(self, args):
        self.args = args
        os.makedirs(args.output_dir, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            handlers=[logging.FileHandler(os.path.join(args.output_dir, "train.log")), logging.StreamHandler()],
        )
        self.writer = SummaryWriter(args.output_dir)
        self.device = torch.device(args.device)
        setup_seed(args.seed)
        self.cfg = load_config(args.dataset_config)
        buckets = list(range(1, self.cfg.DATA.TRAIN.MAX_OBJECTS))

        def loader(ds, batch_size, shuffle):
            sampler = BucketBatchSampler(ds.obj_counts, batch_size=batch_size, buckets=buckets, drop_last=True, shuffle=shuffle, seed=args.seed)
            return DataLoader(
                ds,
                batch_sampler=sampler,
                num_workers=args.num_workers,
                collate_fn=multibatch_collate_fn,
                pin_memory=True,
                worker_init_fn=seed_worker,
                prefetch_factor=2,
                persistent_workers=args.num_workers > 0,
            )

        logger.info("Building training datasets")
        datasets, weights = build_train_datasets(self.cfg)
        loaders = [loader(ds, args.batch_size, True) for ds in datasets]
        self.train_loader = MixedDataLoader(loaders, mixing_prob=torch.tensor(weights, dtype=torch.float32), seed=args.seed)

        logger.info("Building validation datasets")
        datasets, weights = build_eval_datasets(self.cfg)
        loaders = [loader(ds, args.batch_size, False) for ds in datasets]
        self.val_loader = MixedDataLoader(loaders, mixing_prob=torch.tensor(weights, dtype=torch.float32), seed=args.seed)

        self.start_epoch = 0
        self.best_val_loss = float("inf")
        self.early_stopper = EarlyStopping(args.patience, min_delta=0.0)

        stage1 = torch.load(args.stage1_ckpt, map_location="cpu")["model"]
        self.build_model(stage1)
        self.setup_optimizer()

        if args.resume:
            self.resume_checkpoint(args.resume)
        elif args.auto_resume:
            latest = os.path.join(args.output_dir, "checkpoint_latest.pth")
            if os.path.exists(latest):
                self.resume_checkpoint(latest)
        else:
            adapter = {k.replace("adapter.", ""): v for k, v in stage1.items() if k.startswith("adapter.")}
            self.model.adapter.load_state_dict(adapter, strict=True)
            rtee = {k.replace("rtee.backbone.", ""): v for k, v in stage1.items() if k.startswith("rtee.backbone.")}
            self.model.seg_backbone.load_state_dict(rtee, strict=True)

    def build_model(self, stage1):
        logger.info("Building model")
        sam = sam_model_registry["vit_t"](checkpoint=self.args.tinysam_ckpt)
        sam_state = {k[len("sam."):]: v for k, v in stage1.items() if k.startswith("sam.")}
        missing, unexpected = sam.load_state_dict(sam_state, strict=False)
        logger.info(f"SAM: loaded {len(sam_state)} keys, missing {missing[:30]}, unexpected {unexpected[:30]}")

        self.model = SAM_EV(self.cfg, sam, mpg_tokens=self.args.mpg_tokens).to(self.device)
        self.model.bn_chunk_size = self.args.bn_chunk_size
        if self.args.grad_checkpointing:
            for layer in self.model.sam.image_encoder.layers:
                layer.use_checkpoint = True
        self.model.teacher_forcing_prob = linear_decay(self.args.teacher_forcing_prob, self.args.teacher_forcing_end_prob, 0, self.args.epochs)

    def setup_optimizer(self):
        md = self.model.sam.mask_decoder
        occ = [*md.occlusion_token.named_parameters(), *md.occlusion_prediction_head.named_parameters()]
        iou_token = list(md.iou_token.parameters())
        iou_head = list(md.iou_prediction_head.named_parameters())
        heads = {id(p) for _, p in occ + iou_head} | {id(p) for p in iou_token}
        decoder = [(n, p) for n, p in md.named_parameters() if id(p) not in heads]
        encoder = list(self.model.sam.image_encoder.named_parameters())
        rtee = list(self.model.seg_backbone.named_parameters())
        adapter = list(self.model.adapter.named_parameters())

        def split(named):
            return [p for n, p in named if no_decay(n)], [p for n, p in named if not no_decay(n)]

        (occ_nd, occ_d), (iou_nd, iou_d), (rtee_nd, rtee_d), (dec_nd, dec_d), (enc_nd, enc_d), (adp_nd, adp_d) = map(split, (occ, iou_head, rtee, decoder, encoder, adapter))
        lr_new, lr_sam = 3e-4, 1e-5
        param_groups = [
            {"name": "sam_occ_no_decay", "params": occ_nd, "lr": lr_new, "weight_decay": 0.0},
            {"name": "sam_occ", "params": occ_d, "lr": lr_new, "weight_decay": 0.01},
            {"name": "sam_iou_no_decay", "params": iou_token + iou_nd, "lr": lr_sam, "weight_decay": 0.0},
            {"name": "sam_iou", "params": iou_d, "lr": lr_sam, "weight_decay": 0.0001},
            {"name": "mpg", "params": list(self.model.mpg.parameters()), "lr": lr_new, "weight_decay": 0.0001},
            {"name": "memory", "params": list(self.model.memory.parameters()), "lr": lr_new, "weight_decay": 0.0001},
            {"name": "adapter_no_decay", "params": adp_nd, "lr": lr_new, "weight_decay": 0.0},
            {"name": "adapter", "params": adp_d, "lr": lr_new, "weight_decay": 0.0001},
            {"name": "seg_backbone_no_decay", "params": rtee_nd, "lr": lr_new, "weight_decay": 0.0},
            {"name": "seg_backbone", "params": rtee_d, "lr": lr_new, "weight_decay": self.args.weight_decay_seg_backbone},
            {"name": "sam_mask_no_decay", "params": dec_nd, "lr": lr_sam, "weight_decay": 0.0},
            {"name": "sam_mask", "params": dec_d, "lr": lr_sam, "weight_decay": 0.0001},
            {"name": "sam_no_decay", "params": enc_nd, "lr": lr_sam, "weight_decay": 0.0},
            {"name": "sam_decay", "params": enc_d, "lr": lr_sam, "weight_decay": 0.001},
        ]
        for p in self.model.parameters():
            p.requires_grad = False
        for group in param_groups:
            for p in group["params"]:
                p.requires_grad = True
        with open(os.path.join(self.args.output_dir, "trainable_params.json"), "w") as f:
            json.dump([n for n, p in self.model.named_parameters() if p.requires_grad], f, indent=2)
        self.optimizer = torch.optim.AdamW(param_groups)

        total_steps = self.args.epochs * math.ceil(len(self.train_loader) / self.args.grad_accum_steps)
        warmup_steps = int(self.args.warmup_ratio * total_steps)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, warmup_cosine(total_steps, warmup_steps))
        logger.info(f"Total steps={total_steps}, warmup={warmup_steps}, grad_accum_steps={self.args.grad_accum_steps}")

        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Trainable parameters: {trainable} out of {sum(p.numel() for p in self.model.parameters())}")
        for group in self.optimizer.param_groups:
            logger.info(f"[LR] {group['name']}={group['lr']:.6e}")
            self.writer.add_scalar(f"train/lr_{group['name']}", group["lr"], 0)

    def resume_checkpoint(self, path):
        logger.info(f"Resuming from {path}")
        ckpt = torch.load(path, map_location="cpu")
        missing, unexpected = self.model.load_state_dict(ckpt["model"], strict=False)
        logger.info(f"Missing keys: {missing}, unexpected keys: {unexpected}")
        if not self.args.reset_optim:
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.start_epoch = ckpt["epoch"] + 1
            self.scheduler.load_state_dict(ckpt["scheduler"])
        logger.info(f"Resumed at epoch {self.start_epoch}")

    def save_checkpoint(self, epoch, is_best):
        state = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "early_stop_counter": self.early_stopper.counter,
        }
        torch.save(state, os.path.join(self.args.output_dir, "checkpoint_latest.pth"))
        if is_best:
            torch.save(state, os.path.join(self.args.output_dir, "checkpoint_best.pth"))

    def run_epoch_train(self, epoch):
        self.model.train()
        for module in (self.model.adapter, self.model.sam, self.model.seg_backbone):
            for m in module.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
                    m.eval()
        self.train_loader.set_epoch(epoch)

        meter_loss, meter_focal, meter_dice, meter_occ, meter_iou = (AverageMeter() for _ in range(5))
        grad_accum_steps = self.args.grad_accum_steps
        steps_per_epoch = math.ceil(len(self.train_loader) / grad_accum_steps)
        accum_counter = 0
        opt_step_in_epoch = 0
        patience, dice_thre = 5, 0.6

        for batch_idx, (events, masks, objs, info) in enumerate(tqdm(self.train_loader, desc=f"Train Ep{epoch}", dynamic_ncols=True, leave=False)):
            events = events.to(self.device)
            masks = masks.to(self.device)
            gt_masks_seq = masks[:, :, 1:]
            n_obj_cap = max(0, int(objs.max().item()) - 1)
            if n_obj_cap > 0:
                gt_masks_seq = gt_masks_seq[:, :, :n_obj_cap]
            B, T_batch, N_obj, H, W = gt_masks_seq.shape
            gt_valid_seq, valid_frames = valid_objects(info, T_batch, n_obj_cap, self.device)

            if accum_counter == 0:
                self.optimizer.zero_grad(set_to_none=True)

            total_loss = torch.tensor(0.0, device=self.device)
            total_steps = torch.tensor(0.0, device=self.device)

            p_boxes, p_points = None, None
            if random.random() < self.args.prompt_box_prob:
                p_boxes = torch.stack([
                    torch.stack([
                        torch.tensor(funcs.MaskToBoxSimple(m, random_thre=0.05) if m.sum() > 0 else [0, 0, 0, 0], dtype=torch.float, device=self.device)
                        for m in sample
                    ])
                    for sample in gt_masks_seq[:, 0].cpu().numpy()
                ])
            else:
                p_points = point_prompts(gt_masks_seq[:, 0], 6, 2)

            out_masks, out_iou, out_occ = self.model.forward_init(
                events=events[:, 0], gt_masks=gt_masks_seq[:, 0], boxes=p_boxes, points=p_points, return_occ=True
            )
            loss_t0, dice_t0, focal_t0, occ_t0, iou_t0, raw_dice_t0 = compute_loss(
                out_masks, gt_masks_seq[:, 0], out_occ, gt_valid_seq[:, 0], out_iou, w_occ=self.args.w_occ, w_iou=self.args.w_iou
            )
            n_valid = gt_valid_seq[:, 0].gt(0.5).sum()
            if n_valid > 0:
                total_loss += loss_t0 * n_valid
                total_steps += n_valid
                n = n_valid.item()
                meter_dice.update(dice_t0.item(), n)
                meter_occ.update(occ_t0.item(), n)
                meter_focal.update(focal_t0.item(), n)
                meter_iou.update(iou_t0.item(), n)

            bad_counter = torch.zeros((B, N_obj), dtype=torch.long, device=self.device)
            bad_counter[(1 - raw_dice_t0.detach()) < dice_thre] += 1

            for t in range(1, T_batch):
                valid_t = gt_valid_seq[:, t]
                needs_correction = bad_counter >= patience
                prompted = torch.zeros((B, N_obj), dtype=torch.bool, device=self.device)
                corr_points = None
                if needs_correction.any():
                    corr_points = point_prompts(
                        gt_masks_seq[:, t], 6, 3, random_count=True, prompted=prompted,
                        select=lambda i, n: (bool(needs_correction[i, n]) and bool(valid_t[i, n] > 0)) or bool(valid_t[i, n] > 0 and random.random() < 0.1),
                    )
                elif random.random() < linear_decay(0.25, 0.1, epoch, self.args.epochs):
                    corr_points = point_prompts(gt_masks_seq[:, t], 6, 3, random_count=True, prompted=prompted, select=lambda i, n: valid_t[i, n] > 0)

                outputs = self.model.step(
                    events=events[:, t], gt_masks=gt_masks_seq[:, t], points=corr_points, return_occ=True
                )
                out_masks, out_iou, out_occ = outputs[:3]
                if valid_frames[:, t].sum() == 0:
                    continue

                loss_t, dice_t, focal_t, occ_t, iou_t, raw_dice_t = compute_loss(
                    out_masks, gt_masks_seq[:, t], out_occ, valid_t, out_iou, w_occ=self.args.w_occ, w_iou=self.args.w_iou
                )

                visible = gt_masks_seq[:, t].flatten(2).sum(dim=2) > 0
                is_bad = (1.0 - raw_dice_t.detach() < dice_thre) & visible
                bad_counter[is_bad] += 1
                bad_counter[(~is_bad) | prompted] = 0

                n_valid = valid_t.gt(0.5).sum()
                if n_valid > 0:
                    total_loss += loss_t * n_valid
                    total_steps += n_valid
                    n = n_valid.item()
                    meter_dice.update(dice_t.item(), n)
                    meter_occ.update(occ_t.item(), n)
                    meter_focal.update(focal_t.item(), n)
                    meter_iou.update(iou_t.item(), n)

            avg_loss = total_loss / (total_steps + 1e-6)
            (avg_loss / grad_accum_steps).backward()
            accum_counter += 1
            if accum_counter >= grad_accum_steps:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                self.scheduler.step()
                accum_counter = 0
                opt_step_in_epoch += 1

            meter_loss.update(avg_loss.item(), B)

            if batch_idx % 50 == 0:
                step = epoch * steps_per_epoch + opt_step_in_epoch
                self.writer.add_scalar("train/loss", avg_loss.item(), step)
                self.writer.add_scalar("train/dice", meter_dice.avg, step)
                self.writer.add_scalar("train/dice_loss", meter_dice.avg, step)
                self.writer.add_scalar("train/dice_score_oracle", 1.0 - float(meter_dice.avg), step)
                self.writer.add_scalar("train/focal", meter_focal.avg, step)
                self.writer.add_scalar("train/focal_loss", meter_focal.avg, step)
                self.writer.add_scalar("train/occ", meter_occ.avg, step)
                self.writer.add_scalar("train/iou_loss", meter_iou.avg, step)
                for group in self.optimizer.param_groups:
                    self.writer.add_scalar(f"train/lr_{group['name']}", group["lr"], step)

        if accum_counter > 0:
            self.optimizer.step()
            self.scheduler.step()
        return meter_loss.avg

    @torch.no_grad()
    def validate(self, epoch):
        self.model.eval()
        meter_total, meter_dice, meter_dice_iou_sel, meter_occ, meter_focal, meter_iou = (AverageMeter() for _ in range(6))
        total_loss = torch.tensor(0.0, device=self.device)
        total_steps = torch.tensor(0.0, device=self.device)
        patience, dice_thre = 3, 0.3

        for events, masks, counts, info in tqdm(self.val_loader, desc=f"Val Ep{epoch}", dynamic_ncols=True, leave=False):
            events = events.to(self.device)
            gt_masks_seq = masks[:, :, 1:].to(self.device)
            n_obj_cap = max(0, int(counts.max().item()) - 1)
            if n_obj_cap > 0:
                gt_masks_seq = gt_masks_seq[:, :, :n_obj_cap]
            B, T_batch, N_obj, H, W = gt_masks_seq.shape
            gt_valid_seq, _ = valid_objects(info, T_batch, n_obj_cap, self.device)

            boxes = gt_boxes(gt_masks_seq[:, 0], gt_valid_seq[:, 0])
            out_masks, out_iou, out_occ = self.model.forward_init(events[:, 0], boxes=boxes, val=True, return_occ=True)
            bad_counter = torch.zeros((B, N_obj), dtype=torch.long, device=self.device)

            for t in range(T_batch):
                valid_t = gt_valid_seq[:, t]
                corrected = torch.zeros((B, N_obj), dtype=torch.bool, device=self.device)
                if t > 0:
                    needs_correction = bad_counter >= patience
                    corr_points = None
                    if needs_correction.any():
                        corr_points = point_prompts(
                            gt_masks_seq[:, t], 4, 2, prompted=corrected,
                            select=lambda i, n: bool(needs_correction[i, n]) and bool(valid_t[i, n] > 0),
                        )
                    out_masks, out_iou, out_occ = self.model.step(events[:, t], points=corr_points, val=True, return_occ=True)

                dice_iou_sel = iou_selected_dice(out_masks, out_iou, gt_masks_seq[:, t], valid_t)
                loss_t, dice_t, focal_t, occ_t, iou_t, raw_dice_t = compute_loss(
                    out_masks, gt_masks_seq[:, t], out_occ, valid_t, out_iou, w_occ=self.args.w_occ, w_iou=self.args.w_iou
                )
                n_valid = valid_t.gt(0.5).sum()
                if n_valid > 0:
                    total_loss += loss_t * n_valid
                    total_steps += n_valid
                    n = n_valid.item()
                    meter_dice.update(dice_t.item(), n)
                    meter_occ.update(occ_t.item(), n)
                    meter_total.update(loss_t.item(), n)
                    meter_focal.update(focal_t.item(), n)
                    meter_iou.update(iou_t.item(), n)
                    meter_dice_iou_sel.update(float(dice_iou_sel.item()), n)

                if t == 0:
                    bad_counter[(1 - raw_dice_t.detach()) < dice_thre] += 1
                else:
                    visible = gt_masks_seq[:, t].flatten(2).sum(dim=2) > 0
                    is_bad = (1.0 - raw_dice_t.detach() < dice_thre) & visible
                    bad_counter[is_bad] += 1
                    bad_counter[(~is_bad) | corrected] = 0

        avg_total_loss = (total_loss / (total_steps + 1e-6)).item() if total_steps > 0 else 0.0
        logger.info(
            f"Val Epoch {epoch}: Total Loss={avg_total_loss:.4f} Dice Loss={meter_dice.avg:.4f} Occ Loss={meter_occ.avg:.4f} "
            f"Focal Loss={meter_focal.avg:.4f} IoU Loss={meter_iou.avg:.4f} Dice(IoU-selected)={meter_dice_iou_sel.avg:.4f}"
        )
        self.writer.add_scalar("val/dice_loss", meter_dice.avg, epoch)
        self.writer.add_scalar("val/dice_score_oracle", 1.0 - float(meter_dice.avg), epoch)
        self.writer.add_scalar("val/occ_loss", meter_occ.avg, epoch)
        self.writer.add_scalar("val/total_loss", avg_total_loss, epoch)
        self.writer.add_scalar("val/focal_loss", meter_focal.avg, epoch)
        self.writer.add_scalar("val/iou_loss", meter_iou.avg, epoch)
        self.writer.add_scalar("val/dice_score_iou_selected", meter_dice_iou_sel.avg, epoch)
        return avg_total_loss

    def run(self):
        logger.info(f"Starting training for {self.args.epochs} epochs")
        for epoch in range(self.start_epoch, self.args.epochs):
            self.model.teacher_forcing_prob = linear_decay(self.args.teacher_forcing_prob, self.args.teacher_forcing_end_prob, epoch, self.args.epochs)
            logger.info(f"[TF] teacher_forcing_prob={self.model.teacher_forcing_prob:.4f} (epoch {epoch}/{self.args.epochs - 1})")

            train_loss = self.run_epoch_train(epoch)
            logger.info(f"Train Epoch {epoch}: Loss={train_loss:.4f}")
            for group in self.optimizer.param_groups:
                logger.info(f"[LR] {group['name']}={group['lr']:.6e}")

            if epoch % self.args.val_every == 0:
                val_loss = self.validate(epoch)
                self.early_stopper(val_loss)
                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss
                self.save_checkpoint(epoch, is_best)
                if self.early_stopper.early_stop:
                    logger.info("Early stopping triggered.")
                    break
            else:
                self.save_checkpoint(epoch, False)
        self.writer.close()


def parse_args():
    parser = argparse.ArgumentParser(description="E-MAPS Stage II training")
    parser.add_argument("--dataset-config", default="configs/stage2/dataset_config.json")
    parser.add_argument("--output-dir", default="work_dirs/stage2")
    parser.add_argument("--tinysam-ckpt", required=True)
    parser.add_argument("--stage1-ckpt", required=True)

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay-seg-backbone", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--mpg-tokens", type=int, default=1)
    parser.add_argument("--w-occ", type=float, default=1.0)
    parser.add_argument("--w-iou", type=float, default=0.1)
    parser.add_argument("--prompt-box-prob", type=float, default=0.7)
    parser.add_argument("--teacher-forcing-prob", type=float, default=0.9)
    parser.add_argument("--teacher-forcing-end-prob", type=float, default=0.5)

    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--bn-chunk-size", type=int, default=16)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--resume", default="")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--reset-optim", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


if __name__ == "__main__":
    Trainer(parse_args()).run()
