import torch
import torch.nn.functional as F
from torch import nn
import torch.distributed as dist
from .matcher import HungarianMatcher

from typing import List
import pdb


def dice_loss(inputs, targets, num_masks, smooth=1.0):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + smooth) / (denominator + smooth)
    return loss.sum() / num_masks


def sigmoid_focal_loss(inputs, targets, num_masks, alpha: float = 0.25, gamma: float = 2):
    """
    Loss used in RetinaNet for dense detection: https://arxiv.org/abs/1708.02002.
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
        alpha: (optional) Weighting factor in range (0,1) to balance
                positive vs negative examples. Default = -1 (no weighting).
        gamma: Exponent of the modulating factor (1 - p_t) to
               balance easy vs hard examples.
    Returns:
        Loss tensor
    """
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    return loss.mean(1).sum() / num_masks


def _max_by_axis(the_list):
    # type: (List[List[int]]) -> List[int]
    maxes = the_list[0]
    for sublist in the_list[1:]:
        for index, item in enumerate(sublist):
            maxes[index] = max(maxes[index], item)
    return maxes


def nested_tensor_from_tensor_list(tensor_list: List[torch.Tensor]):
    # TODO make this more general
    if tensor_list[0].ndim == 3:

        # TODO make it support different-sized images
        max_size = _max_by_axis([list(img.shape) for img in tensor_list])
        batch_shape = [len(tensor_list)] + max_size
        dtype = tensor_list[0].dtype
        device = tensor_list[0].device
        tensor = torch.zeros(batch_shape, dtype=dtype, device=device)
        for img, pad_img in zip(tensor_list, tensor):
            pad_img[: img.shape[0], : img.shape[1], : img.shape[2]].copy_(img)

    return tensor


class SetCriterion(nn.Module):
    def __init__(self, weight_dict):
        """Create the criterion.
        Parameters:
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. See get_loss for list of available losses.
        """
        super().__init__()
        self.matcher = HungarianMatcher(
            cost_class=weight_dict["loss_ce"],
            cost_mask=weight_dict["loss_mask"],
            cost_dice=weight_dict["loss_dice"],
        )
        self.weight_dict = weight_dict
        self.losses = ["labels", "masks"]
    
    def loss_labels_bce(self, outputs, targets, indices, num_masks, alpha=0.5, gamma=1.0):
        """Focal Loss for Classification
        outputs["pred_logits"]: List[Tensor], shape=(num_queries, K)
        indices: List[(src_idx, tgt_idx)]
        """
        assert "pred_logits" in outputs
        src_logits_list = outputs["pred_logits"]
        bs = len(src_logits_list)

        batch_losses = []
        pos_probs_list = []
        neg_probs_list = []
        ig_probs_list = []

        for b in range(bs):
            src_logits = src_logits_list[b]   # (num_queries, k)
            target_classes = torch.zeros_like(src_logits)
            ig_query_mask = torch.zeros(src_logits.shape[0], dtype=torch.bool, device=src_logits.device)

            prob = src_logits.sigmoid()
            src_idx, tgt_idx = indices[b]
            src_idx = src_idx.to(src_logits.device)
            
            if len(tgt_idx) > 0:
                target_classes_o = targets[b]["labels"][tgt_idx].long()

                fg_mask = (target_classes_o >= 0)
                if fg_mask.any():
                    target_classes[src_idx[fg_mask], target_classes_o[fg_mask]] = 1.0
                    pos_p = prob[src_idx[fg_mask], target_classes_o[fg_mask]]
                    pos_probs_list.append(pos_p.detach())

                ig_mask = (target_classes_o == -1)
                if ig_mask.any():
                    ig_query_mask[src_idx[ig_mask]] = True
                    ig_p = prob[src_idx[ig_mask]].flatten()
                    ig_probs_list.append(ig_p.detach())

            neg_mask = (target_classes == 0) & (~ig_query_mask[:, None])
            neg_probs_list.append(prob[neg_mask].detach())

            bce_loss = F.binary_cross_entropy_with_logits(src_logits, target_classes, reduction="none")
            p_t = prob * target_classes + (1 - prob) * (1 - target_classes)
            loss = bce_loss * ((1 - p_t) ** gamma)

            if alpha >= 0:
                alpha_t = alpha * target_classes + (1 - alpha) * (1 - target_classes)
                loss = alpha_t * loss
                        
            batch_losses.append(loss.mean(1).sum() / num_masks)

        losses = {"loss_cls": sum(batch_losses)}

        if pos_probs_list:
            pos_probs = torch.cat(pos_probs_list, dim=0)
            losses.update({
                "pos_prob_mean": pos_probs.mean(),
                "pos_prob_max": pos_probs.max(),
                "pos_prob_min": pos_probs.min(),
            })
        if neg_probs_list:
            neg_probs = torch.cat(neg_probs_list, dim=0)
            losses.update({
                "neg_prob_mean": neg_probs.mean(),
                "neg_prob_max": neg_probs.max(),
                "neg_prob_min": neg_probs.min(),
            })
        if ig_probs_list:
            ig_probs = torch.cat(ig_probs_list, dim=0)
            losses.update({
                "ig_prob_mean": ig_probs.mean(),
                "ig_prob_max": ig_probs.max(),
                "ig_prob_min": ig_probs.min(),
            })
        
        return losses

    def loss_masks(self, outputs, targets, indices, num_masks):
        """Compute the losses related to the masks: the focal loss and the dice loss.
        targets dicts must contain the key "masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        assert "pred_masks" in outputs

        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)

        src_masks = outputs["pred_masks"]
        src_masks = src_masks[src_idx]

        masks = [t["masks"] for t in targets]
        target_masks = nested_tensor_from_tensor_list(masks)
        target_masks = target_masks.to(src_masks)
        target_masks = target_masks[tgt_idx]

        # upsample predictions to the target size
        src_masks = F.interpolate(
            src_masks[:, None], size=target_masks.shape[-2:], mode="bilinear", align_corners=False
        )[:, 0]

        src_masks = src_masks.flatten(1)
        target_masks = target_masks.flatten(1)

        losses = {
            "loss_mask": sigmoid_focal_loss(src_masks, target_masks, num_masks),
            "loss_dice": dice_loss(src_masks, target_masks, num_masks),
        }
        return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_masks):
        loss_map = {
            "labels": self.loss_labels_bce, 
            "masks": self.loss_masks,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets, indices, num_masks)

    def forward(self, outputs, targets):
        """This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_masks = sum(len(t["labels"]) for t in targets)
        num_masks = torch.as_tensor(
            [num_masks], dtype=torch.float, 
            device=(next(iter(outputs.values()))[0].device if isinstance(outputs["pred_logits"], list) 
                    else next(iter(outputs.values())).device)
        )
        dist.all_reduce(num_masks)
        num_masks = torch.clamp(num_masks / dist.get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_masks))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_masks)
                    l_dict = {k + f"_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses
