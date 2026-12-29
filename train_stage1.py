import argparse
import json
import logging
import os
import random
import shutil
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.losses import DiceLoss
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "TinySAM"))
sys.path += [os.path.join(ROOT, "ECOS")]

from tinysam import sam_model_registry
from tinysam.utils.transforms import ResizeLongestSide

from models.event2tinysam_adapter import Event2TinySAMAdapter, RTEEFeatureExtractor
from datasets.stage1 import build_dataset, multibatch_collate_fn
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
            TRAIN=EasyDict(MAX_OBJECTS=2, DATA_MODE="event_5", LABEL_MODE="event_label_format"),
        ),
        MODEL=EasyDict(INPUT_DIM=5),
    )


def get_box_from_mask(mask):
    """Bounding box [x1, y1, x2, y2] of a mask."""
    y_indices, x_indices = np.where(mask > 0)
    if len(y_indices) == 0:
        return np.array([0, 0, 1, 1])
    return np.array([np.min(x_indices), np.min(y_indices), np.max(x_indices) + 1, np.max(y_indices) + 1])


class Event2TinySAM(nn.Module):
    def __init__(self, rtee, adapter, sam):
        super().__init__()
        self.rtee = rtee
        self.adapter = adapter
        self.sam = sam

    def embed(self, events, intermediate_index=None):
        x0 = self.adapter(*self.rtee(events))
        if intermediate_index is None:
            return self.sam.image_encoder(x0, skip_patch_embed=True), x0, None
        emb, intermediate = self.sam.image_encoder(x0, skip_patch_embed=True, return_intermediate=True, intermediate_index=intermediate_index)
        return emb, x0, intermediate

    def forward_masks(self, events, points=None, boxes=None):
        image_embeddings = self.sam.image_encoder(self.adapter(*self.rtee(events)), skip_patch_embed=True)
        sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(points=points, boxes=boxes, masks=None)
        low_res_masks, _ = self.sam.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
        )
        return low_res_masks


def bn_running_stats(module):
    return [
        (m, m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone())
        for m in module.modules()
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.training and m.track_running_stats
    ]


@torch.no_grad()
def restore_bn_running_stats(saved):
    for m, mean, var, count in saved:
        m.running_mean.copy_(mean)
        m.running_var.copy_(var)
        m.num_batches_tracked.copy_(count)


def clip_contrastive_loss(q, k, temperature=0.07):
    """Symmetric InfoNCE between [B, D] event and RGB embeddings; positives share the batch index."""
    q = F.normalize(q, dim=1)
    k = F.normalize(k, dim=1)
    logits = (q @ k.t()) / temperature
    labels = torch.arange(q.size(0), device=q.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def coral_loss(source, target):
    s_map = F.adaptive_avg_pool2d(source.float(), (16, 16))
    t_map = F.adaptive_avg_pool2d(target.float(), (16, 16))
    s = s_map.permute(0, 2, 3, 1).reshape(-1, s_map.shape[1])
    t = t_map.permute(0, 2, 3, 1).reshape(-1, t_map.shape[1])
    d = s.shape[1]
    s0 = s - s.mean(dim=0, keepdim=True)
    t0 = t - t.mean(dim=0, keepdim=True)
    cs = (s0.t() @ s0) / (s.shape[0] - 1)
    ct = (t0.t() @ t0) / (t.shape[0] - 1)
    return ((cs - ct) ** 2).sum() / (4 * d * d)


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

        logger.info("Building training dataset")
        train_dataset = build_dataset(self.cfg, mode="train")
        idxs = np.random.RandomState(0).choice(len(train_dataset), size=min(50000, len(train_dataset)), replace=False)
        self.train_loader = DataLoader(
            Subset(train_dataset, idxs),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=multibatch_collate_fn,
            pin_memory=True,
            prefetch_factor=4,
        )

        logger.info("Building validation dataset")
        val_dataset = build_dataset(self.cfg, mode="eval")
        idxs = np.random.RandomState(0).choice(len(val_dataset), size=min(25000, len(val_dataset)), replace=False)
        self.val_loader = DataLoader(
            Subset(val_dataset, idxs),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=multibatch_collate_fn,
            pin_memory=True,
            drop_last=False,
            prefetch_factor=4,
        )
        logger.info(f"Validation samples: {len(idxs)}")

        self.start_epoch = 0
        self.best_val_loss = float("inf")
        self.early_stopper = EarlyStopping(args.patience, min_delta=0.01)
        self.build_model()
        self.setup_optimizer()
        if args.resume:
            self.resume_checkpoint(args.resume)
        elif args.auto_resume:
            latest = os.path.join(args.output_dir, "checkpoint_latest.pth")
            if os.path.exists(latest):
                self.resume_checkpoint(latest)
        self.emb_loss = nn.L1Loss().to(self.device)
        self.loss_fn = DiceLoss(sigmoid=True, reduction="none", batch=False).to(self.device)

    def build_model(self):
        logger.info("Building model")
        rtee = RTEEFeatureExtractor(input_dim=5, freeze=True)
        adapter = Event2TinySAMAdapter()
        sam = sam_model_registry["vit_t"](checkpoint=self.args.tinysam_ckpt)
        sam.eval()
        self.model = Event2TinySAM(rtee, adapter, sam).to(self.device)
        if self.args.grad_checkpointing:
            for layer in self.model.sam.image_encoder.layers:
                layer.use_checkpoint = True

        self.teacher_sam = sam_model_registry["vit_t"](checkpoint=self.args.tinysam_ckpt)
        self.teacher_sam.eval()
        for p in self.teacher_sam.parameters():
            p.requires_grad = False
        self.teacher_sam.to(self.device)
        self.teacher_resize = ResizeLongestSide(self.teacher_sam.image_encoder.img_size)

    def setup_optimizer(self):
        rtee = [p for n, p in self.model.rtee.named_parameters() if "backbone.encoders.0.conv" in n]
        tinyvit = [p for n, p in self.model.sam.image_encoder.named_parameters() if any(f"layers.{i}" in n for i in self.args.sam_train_layers)]
        param_groups = [
            {"params": list(self.model.adapter.parameters()), "lr": self.args.lr},
            {"params": rtee, "lr": self.args.lr},
            {"params": tinyvit, "lr": 1e-5},
        ]
        if self.args.train_mask_decoder:
            param_groups.append({"params": list(self.model.sam.mask_decoder.parameters()), "lr": 1e-5})
        for p in self.model.parameters():
            p.requires_grad = False
        for group in param_groups:
            for p in group["params"]:
                p.requires_grad = True

        trainable = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        logger.info(f"Trainable tensors: {len(trainable)}, scalars: {sum(p.numel() for _, p in trainable):,}")
        with open(os.path.join(self.args.output_dir, "trainable_params.txt"), "w") as f:
            f.write("\n".join(n for n, _ in trainable) + "\n")
        self.optimizer = torch.optim.AdamW(param_groups, weight_decay=self.args.weight_decay)

        total_steps = self.args.epochs * len(self.train_loader)
        warmup_steps = int(self.args.warmup_ratio * total_steps)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, warmup_cosine(total_steps, warmup_steps))
        logger.info(f"Total steps={total_steps}, warmup={warmup_steps}")

    @torch.no_grad()
    def encode_rgb(self, rgb, patch_embed=False, intermediate_index=None):
        rgb = self.teacher_sam.preprocess(self.teacher_resize.apply_image_torch(rgb.float().to(self.device, non_blocking=True)))
        patch = self.teacher_sam.image_encoder.patch_embed(rgb) if patch_embed else None
        if intermediate_index is None:
            return self.teacher_sam.image_encoder(rgb), patch, None
        emb, intermediate = self.teacher_sam.image_encoder(rgb, return_intermediate=True, intermediate_index=intermediate_index)
        return emb, patch, intermediate

    def resume_checkpoint(self, path):
        logger.info(f"Resuming from {path}")
        ckpt = torch.load(path, map_location="cpu")
        self.model.load_state_dict(ckpt["model"], strict=False)
        if not self.args.reset_optim:
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.start_epoch = ckpt["epoch"] + 1
            self.scheduler.load_state_dict(ckpt["scheduler"])
        self.best_val_loss = ckpt["best_val_loss"]
        logger.info(f"Resumed at epoch {self.start_epoch}")

    def save_checkpoint(self, epoch, is_best):
        state = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "scheduler": self.scheduler.state_dict(),
            "early_stop_counter": self.early_stopper.counter,
            "early_stop_best": self.early_stopper.best_loss,
        }
        last_path = os.path.join(self.args.output_dir, "checkpoint_latest.pth")
        torch.save(state, last_path)
        if is_best:
            shutil.copyfile(last_path, os.path.join(self.args.output_dir, "checkpoint_best.pth"))

    def run_epoch_train(self, epoch):
        self.model.train()
        self.model.rtee.eval()
        meter_loss, meter_seg, meter_dist, meter_coral, meter_inter = (AverageMeter() for _ in range(5))
        need_patch = self.args.coral_weight > 0
        need_inter = self.args.intermediate_weight > 0
        inter_index = self.args.intermediate_layer if need_inter else None
        lr = self.optimizer.param_groups[0]["lr"]

        for batch_idx, (events, masks, counts, info) in enumerate(tqdm(self.train_loader, desc=f"Train Ep{epoch} LR {lr}", dynamic_ncols=True, leave=False)):
            events = events.to(self.device)
            B, T, C, H, W = events.shape
            events = events.view(B * T, C, H, W)
            gt_masks = masks.to(self.device).view(B * T, -1, H, W)
            self.optimizer.zero_grad(set_to_none=True)

            targets_ts, targets_patch, targets_inter = self.encode_rgb(torch.stack([item["rgb"] for item in info]), need_patch, inter_index)
            pred_embs, x0, pred_inter = self.model.embed(events, inter_index)

            loss_total = pred_embs.new_tensor(0.0)
            loss_dist = pred_embs.new_tensor(0.0)
            if self.args.use_contrastive:
                loss_dist = loss_dist + self.args.contrastive_weight * clip_contrastive_loss(
                    pred_embs.flatten(1).float(), targets_ts.flatten(1).float(), temperature=self.args.temperature
                )
            if self.args.l1_weight > 0:
                loss_dist = loss_dist + self.args.l1_weight * self.emb_loss(pred_embs.float(), targets_ts.float())
            loss_total = loss_total + loss_dist
            meter_dist.update(loss_dist.item(), B)
            if need_patch:
                loss_coral = coral_loss(x0, targets_patch)
                loss_total = loss_total + self.args.coral_weight * loss_coral
                meter_coral.update(loss_coral.item(), B)
            if need_inter:
                loss_inter = self.emb_loss(pred_inter.float(), targets_inter.float())
                loss_total = loss_total + self.args.intermediate_weight * loss_inter
                meter_inter.update(loss_inter.item(), B)

            use_box = random.random() < 0.3
            tgt_masks, idxs, boxes, pts_c, pts_l = [], [], [], [], []
            for i in range(B):
                valid_ch = [c for c in range(1, gt_masks[i].shape[0]) if gt_masks[i][c].sum() > 0]
                if not valid_ch:
                    continue
                tgt_ch = random.choice(valid_ch)
                tgt_m = gt_masks[i][tgt_ch:tgt_ch + 1]
                tgt_np = tgt_m[0].cpu().numpy()
                idxs.append(i)
                tgt_masks.append(tgt_m)
                if use_box:
                    boxes.append(torch.from_numpy(get_box_from_mask(tgt_np)).float().to(self.device))
                    continue
                try:
                    pts_f, _ = funcs.get_first_prompt(tgt_np, prompt_num=5, max_prompt_num=5, region_type="largest_3")
                    pts_b, _ = funcs.get_first_prompt(1 - tgt_np, prompt_num=3, max_prompt_num=3, region_type="largest_3")
                    pts_b[:, 2] = 0
                    p = torch.from_numpy(np.concatenate([pts_f, pts_b], axis=0)).float().to(self.device)
                    pts_c.append(p[:, :2])
                    pts_l.append(p[:, 2])
                except Exception:
                    boxes.append(torch.from_numpy(get_box_from_mask(tgt_np)).float().to(self.device))
            if not idxs:
                continue

            eff_ev = events[idxs]
            eff_tg = torch.stack(tgt_masks).float().to(self.device)
            target_h, target_w = self.model.sam.prompt_encoder.input_image_size
            scale = torch.tensor([target_w / W, target_h / H, target_w / W, target_h / H], device=self.device)
            if use_box:
                pred = self.model.forward_masks(eff_ev, boxes=torch.stack(boxes).unsqueeze(1) * scale)
            else:
                pred = self.model.forward_masks(eff_ev, points=(torch.stack(pts_c) * scale[:2], torch.stack(pts_l)))
            pred_up = F.interpolate(pred, size=(H, W), mode="bilinear", align_corners=False)
            loss_dice = self.loss_fn(pred_up, eff_tg.expand(-1, pred_up.shape[1], -1, -1)).min(dim=1).values.mean()
            loss_total = loss_total + self.args.lambda_m * loss_dice
            meter_seg.update(loss_dice.item(), len(idxs))

            bn_saved = bn_running_stats(self.model.sam.image_encoder) if self.args.grad_checkpointing else []
            loss_total.backward()
            restore_bn_running_stats(bn_saved)
            self.optimizer.step()
            self.scheduler.step()
            meter_loss.update(loss_total.item(), B)

            if batch_idx % 5 == 0:
                step = epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar("train/loss_instant", loss_total.item(), step)
                self.writer.add_scalar("train/loss_avg", meter_loss.avg, step)
                self.writer.add_scalar("train/seg", meter_seg.avg, step)
                self.writer.add_scalar("train/dist", meter_dist.avg, step)
                if need_patch:
                    self.writer.add_scalar("train/loss_coral", meter_coral.avg, step)
                if need_inter:
                    self.writer.add_scalar("train/loss_intermediate", meter_inter.avg, step)
        return meter_loss.avg

    @torch.no_grad()
    def validate(self, epoch):
        self.model.eval()
        meter_loss, meter_c, meter_l1, meter_dice, meter_iou, orig_l1 = (AverageMeter() for _ in range(6))

        for events, masks, counts, info in tqdm(self.val_loader, desc=f"Val Ep{epoch}", dynamic_ncols=True, leave=False):
            events = events.to(self.device)
            B, T, C, H, W = events.shape
            events = events.view(B * T, C, H, W)
            gt_masks = masks.to(self.device).view(B * T, -1, H, W)

            loss_c = events.new_tensor(0.0)
            loss_l1_raw = events.new_tensor(0.0)
            loss_l1 = events.new_tensor(0.0)
            if self.args.use_contrastive or self.args.l1_weight > 0:
                targets_ts = self.encode_rgb(torch.stack([item["rgb"] for item in info]))[0]
                pred_embs = self.model.embed(events)[0]
                if self.args.use_contrastive:
                    loss_c = clip_contrastive_loss(pred_embs.flatten(1).float(), targets_ts.flatten(1).float(), temperature=self.args.temperature)
                loss_l1_raw = self.emb_loss(pred_embs.float(), targets_ts.float())
                if self.args.l1_weight > 0:
                    loss_l1 = self.args.l1_weight * loss_l1_raw

            random.random()
            tgt_masks, idxs, boxes = [], [], []
            for i in range(B):
                valid_ch = [c for c in range(1, gt_masks[i].shape[0]) if gt_masks[i][c].sum() > 0]
                if not valid_ch:
                    continue
                tgt_ch = random.choice(valid_ch)
                tgt_m = gt_masks[i][tgt_ch:tgt_ch + 1]
                idxs.append(i)
                tgt_masks.append(tgt_m)
                boxes.append(torch.from_numpy(get_box_from_mask(tgt_m[0].detach().cpu().numpy())).float().to(self.device))

            loss_dice = events.new_tensor(0.0)
            mean_iou = events.new_tensor(0.0)
            if idxs:
                eff_ev = events[idxs]
                eff_tg = torch.stack(tgt_masks).float().to(self.device)
                target_h, target_w = self.model.sam.prompt_encoder.input_image_size
                scale = torch.tensor([target_w / W, target_h / H, target_w / W, target_h / H], device=self.device)
                pred = self.model.forward_masks(eff_ev, boxes=torch.stack(boxes).unsqueeze(1) * scale)
                pred_up = F.interpolate(pred, size=(H, W), mode="bilinear", align_corners=False)
                eff_tg = eff_tg.expand(-1, pred_up.shape[1], -1, -1)
                loss_dice = self.loss_fn(pred_up, eff_tg).min(dim=1).values.mean()

                pred_bin = (pred_up.sigmoid() > 0.5).float()
                gt_bin = (eff_tg > 0.5).float()
                inter = (pred_bin * gt_bin).sum(dim=(2, 3))
                union = (pred_bin + gt_bin - pred_bin * gt_bin).sum(dim=(2, 3)).clamp_min(1e-6)
                mean_iou = (inter / union).max(dim=1).values.mean()

            loss_total = loss_c * self.args.contrastive_weight + loss_l1 + self.args.lambda_m * loss_dice
            meter_loss.update(loss_total.item(), B)
            if self.args.use_contrastive:
                meter_c.update((loss_c * self.args.contrastive_weight).item(), B)
            if self.args.l1_weight > 0:
                meter_l1.update(loss_l1.item(), B)
                orig_l1.update((loss_l1_raw.item() * 100.0), B)
            if idxs:
                meter_dice.update(loss_dice.item(), len(idxs))
                meter_iou.update(mean_iou.item(), len(idxs))

        self.writer.add_scalar("val/loss", meter_loss.avg, epoch)
        self.writer.add_scalar("val/loss_contrastive", meter_c.avg, epoch)
        self.writer.add_scalar("val/loss_l1", meter_l1.avg, epoch)
        self.writer.add_scalar("val/loss_dice", meter_dice.avg, epoch)
        self.writer.add_scalar("val/orig_l1", orig_l1.avg, epoch)
        self.writer.add_scalar("val/iou", meter_iou.avg, epoch)
        logger.info(f"Val Epoch {epoch}: Loss={meter_loss.avg:.4f} IoU={meter_iou.avg:.4f}")
        return meter_loss.avg

    def run(self):
        logger.info(f"Starting training for {self.args.epochs} epochs")
        for epoch in range(self.start_epoch, self.args.epochs):
            train_loss = self.run_epoch_train(epoch)
            logger.info(f"Train Epoch {epoch}: Loss={train_loss:.4f}")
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
    parser = argparse.ArgumentParser(description="E-MAPS Stage I training")
    parser.add_argument("--dataset-config", default="configs/stage1/dataset_config.json")
    parser.add_argument("--output-dir", default="checkpoints/exp_default")
    parser.add_argument("--tinysam-ckpt", required=True)

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--sam-train-layers", type=int, nargs="*", default=[2, 3])
    parser.add_argument("--train-mask-decoder", action="store_true")
    parser.add_argument("--seed", type=int, default=123)

    parser.add_argument("--lambda-m", type=float, default=1.0)
    parser.add_argument("--l1-weight", type=float, default=10.0)
    parser.add_argument("--use-contrastive", action="store_true")
    parser.add_argument("--contrastive-weight", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--coral-weight", type=float, default=10.0)
    parser.add_argument("--intermediate-weight", type=float, default=0.1)
    parser.add_argument("--intermediate-layer", type=int, default=2)

    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--val-every", type=int, default=2)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--resume", default="")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--reset-optim", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


if __name__ == "__main__":
    Trainer(parse_args()).run()
