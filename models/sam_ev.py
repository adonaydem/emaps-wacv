import torch
import torch.nn as nn
from typing import Optional, Tuple
import logging

from models.event2tinysam_adapter import Event2TinySAMAdapter
from models.memory import Memory
from models.mpg import MPG


class SAM_EV(nn.Module):
    """
    Equivalent to E-MAPS in the paper.
    """
    def __init__(self, ecos_cfg, sam_model, mpg_tokens=1):
        super().__init__()
        self.logger = logging.getLogger(__name__)

        from ECOS.models.lstm_backbone import build_recurrent_backbone
        self.seg_backbone = build_recurrent_backbone(ecos_cfg, 'seg')

        self.memory = Memory(ecos_cfg)
        self.adapter = Event2TinySAMAdapter()
        self.sam = sam_model
        self.mpg = MPG(embed_dim=int(ecos_cfg.MODEL.HIDDEN_DIM), num_tokens=mpg_tokens)
        self.bn_chunk_size = 32

        self.teacher_forcing_prob = 0.75

    def _should_teacher_force(self, *, gt_masks: Optional[torch.Tensor], val: Optional[bool], device: torch.device) -> bool:
        if gt_masks is None:
            return False
        if bool(val):
            return False
        if not self.training:
            return False
        p = float(getattr(self, "teacher_forcing_prob", 0.0))
        if p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return bool((torch.rand((), device=device) < p).item())

    def reset_state(self):
        self.memory.reset_memory()
        self.seg_states = None

    def _select_best_masks(self, masks, iou_preds, occ_preds=None, gt_masks=None):
        """
        Selects best mask based on GT (during training) or Predicted IoU (inference).
        masks: [B, N, K, H, W] Logits
        iou_preds: [B, N, K]
        occ_preds: [B, N, K] (Optional)
        gt_masks: [B, N, H, W] (Optional)
        Returns:
            best_masks: [B, N, 1, H, W]
            best_iou: [B, N, 1]
            best_idx: [B, N]
        """
        B, N, K, H, W = masks.shape

        if gt_masks is not None:
            pred_probs = torch.sigmoid(masks)
            gt_exp = gt_masks.unsqueeze(2).to(dtype=pred_probs.dtype)
            inter = (pred_probs * gt_exp).sum(dim=(3, 4))
            union = pred_probs.sum(dim=(3, 4)) + gt_exp.sum(dim=(3, 4))
            dice_score = (2.0 * inter + 1e-6) / (union + 1e-6)

            if occ_preds is not None:
                gt_area = gt_masks.flatten(2).sum(dim=2)
                is_empty = (gt_area <= 0)
                occ_score = torch.sigmoid(occ_preds)
                score = torch.where(is_empty.unsqueeze(2), occ_score, dice_score)
            else:
                score = dice_score
        else:
            score = iou_preds

        best_idx = torch.argmax(score, dim=2)

        best_idx_mask = best_idx.view(B, N, 1, 1, 1).expand(-1, -1, -1, H, W)
        best_masks = torch.gather(masks, 2, best_idx_mask)

        best_idx_iou = best_idx.view(B, N, 1).expand(-1, -1, -1)
        best_iou = torch.gather(iou_preds, 2, best_idx_iou)

        return best_masks, best_iou,  best_idx

    def _mask_decoder_batched(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
    ):
        total_prompts = sparse_prompt_embeddings.shape[0]
        bsz = image_embeddings.shape[0]

        if image_pe.shape[0] == 1 and bsz > 1:
            image_pe = image_pe.expand(bsz, -1, -1, -1)

        if total_prompts % bsz != 0:
            raise ValueError(
                f"Prompt batch {total_prompts} is not divisible by image batch {bsz}."
            )

        num_per_image = total_prompts // bsz

        idx = torch.arange(bsz, device=image_embeddings.device).repeat_interleave(num_per_image)

        chunk = int(self.bn_chunk_size) if self.bn_chunk_size else 0
        if chunk <= 0:
            chunk = total_prompts

        masks_list, iou_list, occ_list = [], [], []
        for start in range(0, total_prompts, chunk):
            end = min(start + chunk, total_prompts)
            idx_chunk = idx[start:end]

            img_emb_chunk = image_embeddings.index_select(0, idx_chunk)

            if image_pe.shape[0] == bsz:
                pe_chunk = image_pe.index_select(0, idx_chunk)
            else:
                pe_chunk = image_pe

            low_res_masks, iou_predictions, occlusion_predictions = self.sam.mask_decoder(
                image_embeddings=img_emb_chunk,
                image_pe=pe_chunk,
                sparse_prompt_embeddings=sparse_prompt_embeddings[start:end],
                dense_prompt_embeddings=dense_prompt_embeddings[start:end],
            )

            masks_list.append(low_res_masks)
            iou_list.append(iou_predictions)
            occ_list.append(occlusion_predictions)

        return (
            torch.cat(masks_list, dim=0),
            torch.cat(iou_list, dim=0),
            torch.cat(occ_list, dim=0),
        )

    def forward_init(
        self,
        events: torch.Tensor,
        gt_masks: Optional[torch.Tensor] = None,
        points: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        boxes: Optional[torch.Tensor] = None,
        val = None,
        return_occ: bool = False,
    ):
        """
        Step t=0.
        Initialize Memory from SAM prediction using provided prompts.
        events: [B, 5, H, W]
        gt_masks: [B, N, H, W] (Optional, for memory teacher forcing)
        """

        self.reset_state()

        features, self.seg_states = self.seg_backbone(events, self.seg_states)
        f1, f2, f3 = features

        x0 = self.adapter(f1, f2, f3)
        image_embeddings = self.sam.image_encoder(x0, skip_patch_embed=True)

        B = events.shape[0]
        H, W = events.shape[-2:]
        target_h, target_w = self.sam.prompt_encoder.input_image_size
        scale_box = torch.tensor(
            [target_w / W, target_h / H, target_w / W, target_h / H],
            device=events.device,
            dtype=torch.float32,
        )
        scale_point = torch.tensor(
            [target_w / W, target_h / H],
            device=events.device,
            dtype=torch.float32,
        )

        N = boxes.shape[1] if boxes is not None else points[0].shape[1]

        flat_points = None
        if points is not None:
            p_coords, p_labels = points
            p_coords = p_coords * scale_point
            flat_points = (
                p_coords.reshape(B * N, p_coords.shape[2], 2),
                p_labels.reshape(B * N, p_labels.shape[2]),
            )
        flat_boxes_all = (boxes * scale_box).reshape(B * N, 4) if boxes is not None else None

        pe_points = flat_points
        if pe_points is None:
            pe_points = (
                torch.zeros((B * N, 0, 2), device=events.device, dtype=torch.float32),
                torch.zeros((B * N, 0), device=events.device, dtype=torch.int64),
            )

        sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
            points=pe_points,
            boxes=None,
            masks=None,
        )

        if flat_boxes_all is not None:
            box_valid = boxes.reshape(B * N, 4).abs().sum(dim=1) > 0
            C = int(self.sam.prompt_encoder.embed_dim)
            box_embeddings_full = torch.zeros(
                (B * N, 2, C),
                device=sparse_embeddings.device,
                dtype=sparse_embeddings.dtype,
            )
            if bool(box_valid.any()):
                box_embeddings, _ = self.sam.prompt_encoder(
                    points=None,
                    boxes=flat_boxes_all[box_valid],
                    masks=None,
                )
                box_embeddings_full[box_valid] = box_embeddings

            sparse_embeddings = torch.cat([sparse_embeddings, box_embeddings_full], dim=1)

        image_pe = self.sam.prompt_encoder.get_dense_pe()

        low_res_masks, iou_predictions, occlusion_predictions = self._mask_decoder_batched(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
        )

        masks = torch.nn.functional.interpolate(
            low_res_masks,
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )

        outputs_masks = masks.reshape(B, N, masks.shape[1], H, W)
        outputs_iou = iou_predictions.reshape(B, N, -1)
        outputs_occ = occlusion_predictions.reshape(B, N, -1)

        best_masks, best_iou, best_idx = self._select_best_masks(
            outputs_masks, outputs_iou, outputs_occ, None
        )

        binary_masks = (best_masks > self.sam.mask_threshold).squeeze(2)

        if self._should_teacher_force(gt_masks=gt_masks, val=val, device=events.device):
            mem_masks = (gt_masks.detach() > 0.5)
        else:
            mem_masks = binary_masks

        self.memory.initialize_memory(events, mem_masks, f3)

        if return_occ:
            return outputs_masks, outputs_iou, outputs_occ
        return outputs_masks, outputs_iou

    def step(
        self,
        events: torch.Tensor,
        gt_masks: Optional[torch.Tensor] = None,
        mem_update_masks: Optional[torch.Tensor] = None,
        points: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        val: bool = False,
        boxes: Optional[torch.Tensor] = None,
        return_occ: bool = False,
        return_mpg_tokens: bool = False,
    ):
        """
        Step t > 0.
        events: [B, 5, H, W]
        gt_masks: [B, N, H, W] (Optional)
        points: tuple(coords, labels) where coords [B, N, P, 2], labels [B, N, P]
        boxes: [B, N, 4] in input image coordinates (xyxy). All-zeros box disables prompt per-object.
        """

        features, self.seg_states = self.seg_backbone(events, self.seg_states)
        f1, f2, f3 = features

        ematch = self.memory(features, val)

        mpg_tokens = self.mpg(ematch, f3=f3)
        B, NK, C = mpg_tokens.shape
        N = ematch.shape[1]
        K = NK // N

        x0 = self.adapter(f1, f2, f3)
        image_embeddings = self.sam.image_encoder(x0, skip_patch_embed=True)

        H, W = events.shape[-2:]
        target_h, target_w = self.sam.prompt_encoder.input_image_size
        scale_point = torch.tensor(
            [target_w / W, target_h / H],
            device=events.device,
            dtype=torch.float32,
        )

        scale_box = torch.tensor(
            [target_w / W, target_h / H, target_w / W, target_h / H],
            device=events.device,
            dtype=torch.float32,
        )

        mpg_tokens = mpg_tokens.view(B, N, K, C)
        sparse_prompts = mpg_tokens.reshape(B * N, K, C)

        if points is not None:
            p_coords, p_labels = points
            flat_points = (
                (p_coords * scale_point).reshape(B * N, p_coords.shape[2], 2),
                p_labels.reshape(B * N, p_labels.shape[2]),
            )
            point_embeddings, _ = self.sam.prompt_encoder(
                points=flat_points,
                boxes=None,
                masks=None,
            )

            sparse_prompts = torch.cat([sparse_prompts, point_embeddings], dim=1)

        if boxes is not None:
            flat_boxes_all = (boxes * scale_box).reshape(B * N, 4)

            box_valid = boxes.reshape(B * N, 4).abs().sum(dim=1) > 0
            box_embeddings_full = torch.zeros(
                (B * N, 2, C),
                device=sparse_prompts.device,
                dtype=sparse_prompts.dtype,
            )
            if bool(box_valid.any()):
                box_embeddings, _ = self.sam.prompt_encoder(
                    points=None,
                    boxes=flat_boxes_all[box_valid],
                    masks=None,
                )
                box_embeddings_full[box_valid] = box_embeddings

            sparse_prompts = torch.cat([sparse_prompts, box_embeddings_full], dim=1)

        dense_embeddings = self.sam.prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
            B * N, -1, self.sam.image_encoder.img_size // 16, self.sam.image_encoder.img_size // 16
        )

        image_pe = self.sam.prompt_encoder.get_dense_pe()

        low_res_masks, iou_predictions, occlusion_predictions = self._mask_decoder_batched(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompts,
            dense_prompt_embeddings=dense_embeddings,
        )

        masks = torch.nn.functional.interpolate(
            low_res_masks,
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )

        outputs_masks = masks.reshape(B, N, masks.shape[1], H, W)
        outputs_iou = iou_predictions.reshape(B, N, -1)
        outputs_occ = occlusion_predictions.reshape(B, N, -1)

        best_masks, best_iou, best_idx = self._select_best_masks(outputs_masks, outputs_iou, outputs_occ, None)

        binary_masks = (best_masks > self.sam.mask_threshold).squeeze(2)

        if mem_update_masks is not None:
            mem_masks = (mem_update_masks.detach() > 0.5) if mem_update_masks.dtype != torch.bool else mem_update_masks.detach()
        elif self._should_teacher_force(gt_masks=gt_masks, val=val, device=events.device):
            mem_masks = (gt_masks.detach() > 0.5)
        else:
            mem_masks = binary_masks

        self.memory.update_memory(events, mem_masks)

        if return_occ and return_mpg_tokens:
            return outputs_masks, outputs_iou, outputs_occ, mpg_tokens
        if return_occ:
            return outputs_masks, outputs_iou, outputs_occ
        if return_mpg_tokens:
            return outputs_masks, outputs_iou, mpg_tokens
        return outputs_masks, outputs_iou
