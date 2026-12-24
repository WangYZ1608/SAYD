import torch, math
import torch.nn as nn
from functools import partial
from torch.nn import functional as F

from . import vit
from .criterion import SetCriterion
from .utils import (
    LayerNorm, 
    get_2d_sincos_pos_embed,
)

from timm.models.vision_transformer import Mlp

from typing import Union, List


global fused_attn
fused_attn = hasattr(torch.nn.functional, 'scaled_dot_product_attention')


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=12, qkv_bias=True):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.wq = nn.Linear(dim, dim, bias=qkv_bias)
        self.wk = nn.Linear(dim, dim, bias=qkv_bias)
        self.wv = nn.Linear(dim, dim, bias=qkv_bias)

        self.proj = nn.Linear(dim, dim)

    def forward(self, q, k, v, mask=None):
        B, L, D = q.shape
        # BLD  ->  BLH(D/H)  ->  BHL(D/H)
        q = self.wq(q).reshape(B, L, self.num_heads, D // self.num_heads).permute(0, 2, 1, 3)

        B, N, D = k.shape
        # BND  ->  BNH(D/H)  ->  BHN(D/H)
        k = self.wk(k).reshape(B, N, self.num_heads, D // self.num_heads).permute(0, 2, 1, 3)
        v = self.wv(v).reshape(B, N, self.num_heads, D // self.num_heads).permute(0, 2, 1, 3)

        if fused_attn:
            x = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=0, scale=self.scale,
            )
        else:
            attn = (q * self.scale) @ k.transpose(-2, -1)   # BHL(D/H) @ BH(D/H)N -> BHLN

            if mask is not None:
                attn = attn + mask
        
            attn = attn.softmax(dim=-1)
            x = attn @ v   # BHLN @ BHN(D/H) -> BHL(D/H)

        x = x.transpose(1, 2).reshape(B, L, D)   # BLH(D/H) -> BLD
        x = self.proj(x)

        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=12, qkv_bias=True):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        if fused_attn:
            x = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0, scale=self.scale,
            )
        else:
            attn = (q * self.scale) @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            x = attn @ v
        
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)

        return x
    

class MaskDecoderBlock(nn.Module):
    def __init__(
            self, 
            dim, 
            num_heads=12, 
            qkv_bias=True, 
            mlp_ratio=4.,
            act_layer=nn.GELU,
            norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.cross_attn_query = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias)

        self.norm2 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias)

        self.norm4 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=max(int(dim * mlp_ratio), 2048), act_layer=act_layer)
    
    def forward(self, q, k_query, v_query, mask=None):

        q = q + self.cross_attn_query(self.norm1(q), k_query, v_query, mask)

        q = q + self.attn(self.norm2(q))

        q = q + self.mlp(self.norm4(q))

        return q


class ClassProject(nn.Module):
    def __init__(self, dim=256, norm_layer=nn.LayerNorm):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.norm = norm_layer(dim)
    
    def forward(self, x):
        return self.norm(x + self.proj(x))
    

class ICLSeg(nn.Module):
    """
    This module implements In-Context learning.
    """
    def __init__(
            self, 
            img_size=512, 
            # image encoder
            img_encoder='vit_large_patch16',
            drop_path_rate=0.0,
            window_size=16,
            pretrain_use_cls_token=True,
            # mask decoder
            decoder_embed_dim=256,
            decoder_depth=4,
            num_query=200,
            deep_supervision=True,
            # normalization
            normalization=True,
            pixel_mean=(123.675, 116.280, 103.530),
            pixel_std=(58.395, 57.120, 57.375),
            # inference
            semantic_on=False,
            panoptic_on=False,
            instance_on=False,
            object_threshold=0.5,
            overlap_threshold=0.8,
    ):  
        super().__init__()
        self.normalization = normalization
        self.num_query = num_query
        self.deep_supervision = deep_supervision
        self.object_threshold = object_threshold
        self.overlap_threshold = overlap_threshold
        self.semantic_on = semantic_on
        self.panoptic_on = panoptic_on
        self.instance_on = instance_on

        # image encoder --------------------------------------
        self.image_encoder = vit.__dict__[img_encoder](
            img_size=img_size,
            in_chans=3,
            drop_path_rate=drop_path_rate,
            window_size=window_size,
            out_chans=decoder_embed_dim,
            pretrain_use_cls_token=pretrain_use_cls_token,
        )

        # mask decoder --------------------------------------
        self.mask_decoder = nn.ModuleList([
            MaskDecoderBlock(dim=decoder_embed_dim, num_heads=8,
                             qkv_bias=True, mlp_ratio=4.0, act_layer=nn.GELU,
                             norm_layer=partial(nn.LayerNorm, eps=1e-6))
            for j in range(decoder_depth)
        ])

        self.mask_query = nn.Parameter(torch.zeros(1, num_query, decoder_embed_dim), requires_grad=True)
        self.mask_query_pos_embed = nn.Parameter(torch.zeros(1, num_query, decoder_embed_dim), requires_grad=True)

        patch_size = self.image_encoder._out_feature_stride
        num_patches = (img_size // patch_size) * (img_size // patch_size)
        self.query_pos_embed = nn.Parameter(torch.zeros(1, num_patches, decoder_embed_dim), requires_grad=False)   # fixed sin-cos embedding

        # predictor --------------------------------------
        # criterion
        weight_dict = {"loss_cls": 20.0, "loss_mask": 2.0, "loss_dice": 1.0}

        if self.deep_supervision:
            aux_weight_dict = {}
            for i in range(decoder_depth):
                aux_weight_dict.update({k + f"_{i}": v for k, v in weight_dict.items()})
            weight_dict.update(aux_weight_dict)

        self.criterion = SetCriterion(
            weight_dict=weight_dict,
        )

        # prototypes projection head
        self.class_proj = ClassProject(
            dim=decoder_embed_dim, norm_layer=partial(nn.LayerNorm, eps=1e-6)
        )

        # classification
        self.class_embed = nn.Sequential(
            nn.LayerNorm(decoder_embed_dim, eps=1e-6),
            nn.Linear(decoder_embed_dim, decoder_embed_dim, bias=True),
            nn.GELU(),
            nn.Linear(decoder_embed_dim, decoder_embed_dim, bias=True),
            nn.GELU(),
            nn.Linear(decoder_embed_dim, decoder_embed_dim, bias=True),
            nn.LayerNorm(decoder_embed_dim, eps=1e-6),
        )

        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))
        self.logit_bias = nn.Parameter(torch.ones([]) * (-4.59))

        # lightly adapted from SAM
        self.mask_upscaling = nn.Sequential(
            nn.ConvTranspose2d(decoder_embed_dim, decoder_embed_dim // 2, kernel_size=2, stride=2),
            LayerNorm(decoder_embed_dim // 2),
            nn.GELU(),
            nn.ConvTranspose2d(decoder_embed_dim // 2, decoder_embed_dim // 4, kernel_size=2, stride=2),
            LayerNorm(decoder_embed_dim // 4),
            nn.GELU(),

            nn.Conv2d(decoder_embed_dim // 4, decoder_embed_dim // 4, kernel_size=3, padding=1, groups=decoder_embed_dim // 4),
            LayerNorm(decoder_embed_dim // 4),
            nn.Conv2d(decoder_embed_dim // 4, decoder_embed_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(decoder_embed_dim, decoder_embed_dim // 4, kernel_size=1),
        )
        
        # lightly adapted from MaskFormer
        self.mask_embed = nn.Sequential(
            nn.LayerNorm(decoder_embed_dim, eps=1e-6),
            nn.Linear(decoder_embed_dim, decoder_embed_dim, bias=True),
            nn.GELU(),
            nn.Linear(decoder_embed_dim, decoder_embed_dim, bias=True),
            nn.GELU(),
            nn.Linear(decoder_embed_dim, decoder_embed_dim // 4, bias=True),
            nn.LayerNorm(decoder_embed_dim // 4, eps=1e-6),
        )

        self.register_buffer("pixel_mean", torch.tensor(pixel_mean), False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std), False)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        # transformer layers
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_uniform_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.LayerNorm, LayerNorm)):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

        self.apply(_basic_init)

        # zero-initialize the last layer of prototypes projection head
        nn.init.constant_(self.class_proj.proj[-1].weight, 0)
        nn.init.constant_(self.class_proj.proj[-1].bias, 0)

        # timm's trunc_normal_(std=.02) is effectively normal_(std=0.02) as cutoff is too big (2.)
        nn.init.normal_(self.mask_query, std=0.02)
        nn.init.normal_(self.mask_query_pos_embed, std=0.02)

        # initialize (and freeze) pos_embed by sin-cos embedding
        pos_embed = get_2d_sincos_pos_embed(self.query_pos_embed.shape[2], int(self.query_pos_embed.shape[1] ** 0.5), cls_token=False)
        self.query_pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
    
    def no_weight_decay(self):
        return {
            'image_encoder.pos_embed',
            'mask_query', 'mask_query_pos_embed',
            'logit_scale', 'logit_bias',
        }
    
    def _cls_gts(self, features, batch_inputs, mask_pad_value=255, ignota=0, pool=False):
        """
        features: encoded prompt image features, shape=(B, N*L, D)
        targets: ground truth segmentation masks (within the class ID), shape=(B, N+1, H, W)
        """
        targets = [x["target"].to(self.device) for x in batch_inputs]
        targets = torch.stack(targets, dim=0)
        targets = targets[:, 1:, :, :]   # (B, N, H, W), drop query
        B, N, H, W = targets.shape
        
        features = self.class_proj(features)   # projection
        B_feat, NL, D = features.shape   # B_feat = B
        L = NL // N
        h = w = int(L ** 0.5)   # H = 16 * h

        # flatten over samples
        targets_flat = targets.reshape(B, N * H * W)   # B, N*H*W

        query_gts = [x["instances"] for x in batch_inputs] if self.training else [{}]
        
        batch_prototypes, batch_class_ids = [], []

        for b in range(B):
            class_ids = torch.unique(targets_flat[b])
            keep = (class_ids != ignota) & (class_ids != mask_pad_value)
            class_ids = class_ids[keep]
            K = len(class_ids)
            
            if K > 0:
                masks_high = (targets[b].unsqueeze(0) == class_ids.view(K, 1, 1, 1)).float()   # K, N, H, W

                if pool:
                    masks_low = F.adaptive_avg_pool2d(masks_high, output_size=(h, w)).reshape(K, NL)
                    counts = masks_low.sum(dim=1, keepdim=True)
                else:
                    # high -> low resolution
                    masks_low = F.interpolate(
                        masks_high, size=(h, w), mode="bilinear", align_corners=False
                    ).reshape(K, NL)   # use bilinear to preserve small-sized objects

                    counts = masks_low.sum(dim=1, keepdim=True)   # K, 1
                    missing_mask = (counts < 1e-6).squeeze(1)   # 16x downsampling may lose small objects

                    if missing_mask.any():
                        missing_k_indices = torch.where(missing_mask)[0]

                        flat_masks_high = masks_high[missing_k_indices].view(len(missing_k_indices), -1)
                        high_indices = flat_masks_high.argmax(dim=1)
                        
                        # indices to (N, H, W)
                        n_idx = high_indices // (H * W)
                        rem = high_indices % (H * W)
                        h_idx = rem // W
                        w_idx = rem % W
                        
                        # to (h, w)
                        low_h = (h_idx.float() * (h / H)).long()
                        low_w = (w_idx.float() * (w / W)).long()
                        
                        # to indices
                        low_indices = n_idx * (h * w) + low_h * w + low_w
                        
                        masks_low[missing_k_indices, low_indices] = 1.0
                        counts = masks_low.sum(dim=1, keepdim=True)

                mask_weights = masks_low / (counts + 1e-6)
                # (K, NL) @ (NL, D) -> (K, D)
                prototypes = torch.matmul(mask_weights.float(), features[b].float())
                prototypes = F.normalize(prototypes, p=2, dim=-1).to(features.dtype)
            else:
                print(batch_inputs[b]["query_name"], force=True)
                raise ValueError(f"prompts error")

            batch_prototypes.append(prototypes)
            batch_class_ids.append(class_ids)

            # remap query labels
            if self.training:
                labels = query_gts[b]['labels'].to(class_ids.device)
                re_labels = torch.zeros_like(labels)

                # labels shape: (N, 1), class_ids shape: (1, K) -> matches shape: (N, K)
                matches = labels.unsqueeze(1) == class_ids.unsqueeze(0)
                
                row_idx, col_idx = matches.nonzero(as_tuple=True)
                re_labels[row_idx] = col_idx.to(re_labels.dtype)
                
                is_ignota = (labels == ignota)
                re_labels[is_ignota] = -1   # ignota
                
                is_valid = matches.any(dim=1) | is_ignota
                if not is_valid.all():
                    outlier = labels[~is_valid][0].item()
                    raise ValueError(f"Label {outlier} not found in class_ids {class_ids}")
                
                query_gts[b]['labels'] = re_labels
        
        return batch_prototypes, batch_class_ids, query_gts
    
    def forward_decoder(self, src_query, cls_prototypes):
        pred_logits, pred_masks = [], []
        # masked cross attention: mask query, query img feats  ->
        # mask query self attention  ->  mlp
        for idx, blk in enumerate(self.mask_decoder):
            if idx == 0:
                mask_query = self.mask_query.expand(src_query.shape[0], -1, -1)

                out_logits, out_masks, mask = self.forward_prediction(
                    src_query, mask_query, cls_prototypes,
                )

                pred_logits.append(out_logits)
                pred_masks.append(out_masks)

            mask_query = blk(
                q=mask_query + self.mask_query_pos_embed,
                k_query=src_query + self.query_pos_embed,
                v_query=src_query,
                mask=mask,
            )
                
            out_logits, out_masks, mask = self.forward_prediction(
                src_query, mask_query, cls_prototypes,
            )

            pred_logits.append(out_logits)
            pred_masks.append(out_masks)
            
        out = {
            "pred_logits": pred_logits[-1],
            "pred_masks": pred_masks[-1],
        }
        if self.deep_supervision:
            out["aux_outputs"] = [
                {"pred_logits": a, "pred_masks": b}
                for a, b in zip(pred_logits[:-1], pred_masks[:-1])
            ]

        return out

    def forward_prediction(self, src_query: torch.Tensor, mask_query: torch.Tensor, cls_prototypes: List[torch.Tensor]):
        """
        src_query: output from image encoder
        mask_query: output from mask decoder
        cls_prototypes: list[batch1, batch2, ...]
        """        
        def _classification(cls_prototypes, mask_query):
            assert len(cls_prototypes) == mask_query.shape[0]
            cls_embed = self.class_embed(mask_query)
            normalized_cls = F.normalize(cls_embed, p=2, dim=-1)   # prototypes have been L2-normalized

            scale = torch.clamp(self.logit_scale.exp(), min=10.0, max=20.0)
            bias = torch.clamp(self.logit_bias, min=-10.0, max=-1.0)

            B, L, D = cls_embed.shape

            pred_logits = []
            for b in range(B):
                # (L, D) @ (D, K) -> (L, K)
                logits = torch.matmul(normalized_cls[b], cls_prototypes[b].T) * scale + bias
                pred_logits.append(logits)
            
            return pred_logits

        # logits
        pred_logits = _classification(cls_prototypes, mask_query)

        # masks
        B, L, D = src_query.shape
        h = w = int(L**.5)
        assert h*w == L
        src_query = src_query.permute(0, 2, 1).reshape(B, D, h, w).contiguous()

        mask_feat = self.mask_upscaling(src_query)   # (B, D, H, W)
        mask_embed = self.mask_embed(mask_query)   # (B, L, D)
        pred_masks = torch.einsum("bld,bdhw->blhw", mask_embed, mask_feat)

        # attn mask
        with torch.no_grad():
            attn_mask = pred_masks.detach()
            # high -> low resolution
            attn_mask = F.interpolate(
                attn_mask, size=(h, w), mode="bilinear", align_corners=False
            )
            # BLHW  ->  BL(H*W)  ->  BhL(H*W)
            attn_mask = attn_mask.flatten(2).unsqueeze(1)   # attn heads
            attn_mask = torch.where(attn_mask.sigmoid() > 0.5, 0.0, -1e4)
        
        return pred_logits, pred_masks, attn_mask

    @property
    def device(self):
        return self.pixel_mean.device
    
    def __repr__(self):
        main_str = super().__repr__()

        param_str = (
            f"\n  (mask_query):          Parameter of {tuple(self.mask_query.shape)}, init: nn.init.normal_(std=0.02)"
            f"\n  (mask_query_pos_embed):Parameter of {tuple(self.mask_query_pos_embed.shape)}, init: nn.init.normal_(std=0.02)"
            f"\n  (query_pos_embed):     Parameter of {tuple(self.query_pos_embed.shape)}, init: fixed sin-cos embedding"
            f"\n  (object_threshold): {self.object_threshold}"
            f"\n  (overlap_threshold): {self.overlap_threshold}"
        )
        
        last_newline_idx = main_str.rfind('\n')
        return main_str[:last_newline_idx] + param_str + main_str[last_newline_idx:]
    
    def forward(self, batch_inputs):
        """
        Args:
            batch_inputs: a list, batched inputs.
                Each item in the list is a dict that contains:
                   * "image": Tensor, image in (NC, H, W) format;
                   * "target": Tensor, target in (N, H, W) format;
                   * "instances": per-region/instance ground truth for query image;
        """
        images = [x["image"].to(self.device) for x in batch_inputs]
        if self.normalization:
            NC = images[0].shape[0]
            num_imgs = NC // 3
            pixel_mean = self.pixel_mean.repeat(num_imgs).view(-1, 1, 1)
            pixel_std = self.pixel_std.repeat(num_imgs).view(-1, 1, 1)
            images = [(x - pixel_mean) / pixel_std for x in images]
        else:
            images = [x / 255. for x in images]
        images = torch.stack(images, dim=0)   # (B, 3*(1+N), H, W)

        features = self.image_encoder(images)
        # ------------------------------------------------------------------------
        # # PCA
        # img_feat = features.permute(0, 3, 1, 2)   # BHWD -> BDHW
        # img_feat = self.mask_upscaling(img_feat)   # (B, D, H, W)
        # img_feat = img_feat.permute(0, 2, 3, 1)
        # return img_feat
        # ------------------------------------------------------------------------

        query_feat = features['query_feat']   # (B, L, D)
        prompt_feat = features['prompt_feat']   # (B, N*L, D)
        
        cls_prototypes, class_ids, query_gts = self._cls_gts(prompt_feat, batch_inputs)
        
        # prediction
        query_preds = self.forward_decoder(query_feat, cls_prototypes)
        
        if self.training:
            # bipartite matching-based loss
            losses = self.criterion(query_preds, query_gts)

            for k in list(losses.keys()):
                if k in self.criterion.weight_dict:
                    losses[k] *= self.criterion.weight_dict[k]

            return {**losses}
        
        else:
            mask_cls_results = query_preds["pred_logits"]   # (1, n, c)
            mask_pred_results = query_preds["pred_masks"]   # (1, n, h, w)

            # upsample masks
            mask_pred_results = F.interpolate(
                mask_pred_results,
                size=(images.shape[2], images.shape[3]),
                mode="bilinear",
                align_corners=False,
            )

            if "original_size" in batch_inputs[0].keys():
                """
                input_size (tuple(int, int)): The size of the image input to the model, 
                    in (H, W) format. Used to remove padding.
                original_size (tuple(int, int)): The original size of the image before 
                    resizing for input to the model, in (W, H) format.
                """
                in_height, in_width = batch_inputs[0]["input_size"]
                mask_pred_results = mask_pred_results[..., :in_height, :in_width]

                ori_width, ori_height = batch_inputs[0]["original_size"]
                mask_pred_results = F.interpolate(
                    mask_pred_results,
                    size=(ori_height, ori_width),
                    mode="bilinear",
                    align_corners=False,
                )

            predictions = {}
            # semantic seg
            if self.semantic_on:
                semantic_r = self.semantic_inference(mask_cls_results[0], mask_pred_results[0], class_ids[0])
                predictions["sem_seg"] = semantic_r
            
            # panoptic seg
            if self.panoptic_on:
                thing_ids = batch_inputs[0].get("thing_ids", None)
                gt_num_classes = batch_inputs[0].get("num_classes", 150)
                panoptic_r = self.panoptic_inference(mask_cls_results[0], mask_pred_results[0], class_ids[0], thing_ids, gt_num_classes)
                predictions["panoptic_seg"] = panoptic_r

            if self.instance_on:
                thing_ids = batch_inputs[0].get("thing_ids", None)
                instance_r = self.instance_inference(mask_cls_results[0], mask_pred_results[0], class_ids[0], thing_ids)
                predictions["instance_seg"] = instance_r

            return predictions

    def semantic_inference(self, mask_cls, mask_pred, class_ids):
        mask_cls = mask_cls.sigmoid()
        mask_pred = mask_pred.sigmoid()

        semseg_prob = torch.einsum("nc,nhw->chw", mask_cls, mask_pred)
        max_prob, semseg = semseg_prob.max(dim=0)   # (h, w)

        bg_mask = max_prob < self.object_threshold
        semseg = class_ids[semseg]
        semseg[bg_mask] = 0

        return semseg
  
    def panoptic_inference(self, mask_cls, mask_pred, class_ids, thing_ids, num_classes):
        """
        mask_cls: shape=(num_queries, k), 
                  where k is the number of class prototypes. 
        class_ids: shape=(k, ), used to map to the original class labels.
        """
        scores, labels = mask_cls.sigmoid().max(-1)
        mask_pred = mask_pred.sigmoid()

        keep = scores >= self.object_threshold
        keep_scores = scores[keep]
        keep_labels = labels[keep]
        keep_mask_pred = mask_pred[keep]

        keep_labels = class_ids[keep_labels]

        prob_masks = keep_scores.view(-1, 1, 1) * keep_mask_pred
        
        b, h, w = keep_mask_pred.shape
        panoptic_seg = torch.zeros((h, w), dtype=torch.int32, device=keep_mask_pred.device)
        segments_info = []
        current_segment_id = 0

        if b == 0:
            # we didn't detect any mask
            return panoptic_seg, segments_info
        else:
            mask_ids = prob_masks.argmax(0)
            stuff_memory_list = {}
            for k in range(b):
                pred_label = keep_labels[k].item()
                if pred_label == 0 or pred_label > num_classes:
                    continue

                isthing = (thing_ids is None) or (pred_label in thing_ids)
                mask_area = (mask_ids == k).sum().item()
                original_area = (keep_mask_pred[k] >= 0.5).sum().item()
                mask = (mask_ids == k) & (keep_mask_pred[k] >= 0.5)

                if mask_area > 0 and original_area > 0 and mask.sum().item() > 0:
                    if mask_area / original_area < self.overlap_threshold:
                        continue

                    # merge stuff regions
                    if not isthing:
                        if int(pred_label) in stuff_memory_list.keys():
                            panoptic_seg[mask] = stuff_memory_list[int(pred_label)]
                            continue
                        else:
                            stuff_memory_list[int(pred_label)] = current_segment_id + 1
                    
                    current_segment_id += 1
                    panoptic_seg[mask] = current_segment_id

                    segments_info.append(
                        {
                            "id": current_segment_id,
                            "isthing": bool(isthing),
                            "category_id": int(pred_label),   #  - 1, align with DETECTRON2
                        }
                    )
            
            return panoptic_seg, segments_info
    
    def instance_inference(self, mask_cls, mask_pred, class_ids, thing_ids, topk_per_image=100):
        """
        mask_cls: (N, C)
        mask_pred: (N, H, W)
        class_ids: (C, ), range in [1, C], mapping class prototype index → original class label
        thing_ids: set/list of thing class ids for filtering stuff
        """
        N, C = mask_cls.shape
        assert C == len(class_ids)
        device = mask_cls.device

        mask_cls = mask_cls.sigmoid()     # (N, C)
        mask_pred = mask_pred.sigmoid()   # (N, H, W)

        labels = class_ids.unsqueeze(0).repeat(N, 1).flatten(0, 1).to(device)  # (N*C,)

        topk_scores, topk_indices = mask_cls.flatten(0, 1).topk(topk_per_image, sorted=False)
        topk_labels = labels[topk_indices]

        topk_indices = topk_indices // C
        topk_mask_pred = mask_pred[topk_indices]   # (K, H, W)

        is_thing = torch.zeros_like(topk_scores).bool()
        for i, lab in enumerate(topk_labels):
            is_thing[i] = lab in thing_ids

        thing_scores = topk_scores[is_thing]
        thing_labels = topk_labels[is_thing]
        thing_mask_pred = topk_mask_pred[is_thing]

        image_size = mask_pred.shape[-2:]
        if thing_scores.numel() == 0:
            result = Instances(image_size)
            result.pred_masks = torch.zeros(0, *image_size, device=device)
            result.pred_boxes = Boxes(torch.zeros(0, 4, device=device))
            result.scores = torch.zeros(0, device=device)
            result.pred_classes = torch.zeros(0, dtype=torch.int64, device=device)
            return result

        pred_masks = (thing_mask_pred >= 0.5).float()
        thing_mask_scores = (
            (thing_mask_pred.flatten(1) * pred_masks.flatten(1)).sum(1)
            / (pred_masks.flatten(1).sum(1) + 1e-6)
        )
        pred_scores = thing_scores * thing_mask_scores
        keep = pred_scores >= self.object_threshold

        result = Instances(image_size)
        result.pred_masks = pred_masks[keep]
        result.pred_boxes = Boxes(torch.zeros(keep.sum(), 4, device=device))
        result.scores = pred_scores[keep]
        result.pred_classes = thing_labels[keep]

        return result