import torch
import torch.nn as nn
from functools import partial
from timm.models.layers import DropPath, Mlp
from timm.models.layers import trunc_normal_
from .utils import (
    PatchEmbed,
    add_decomposed_rel_pos,
    get_abs_win_pos,
    window_partition,
    window_unpartition,
)

global fused_attn
fused_attn = hasattr(torch.nn.functional, 'scaled_dot_product_attention')


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x.mul_(self.gamma) if self.inplace else x * self.gamma
    

class Attention(nn.Module):
    """
    Multi-head Attention block with relative position embeddings.
    """
    def __init__(
        self,
        dim,
        num_heads=12,
        qkv_bias=True,
        use_rel_pos=False,
        rel_pos_zero_init=True,
        input_size=None,
    ):
        """
        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of attention heads.
            qkv_bias (bool:  If True, add a learnable bias to query, key, value.
            rel_pos (bool): If True, add relative positional embeddings to the attention map.
            rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
            input_size (int or None): Input resolution for calculating the relative positional
                parameter size.
        """
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        self.use_rel_pos = use_rel_pos
        if self.use_rel_pos:
            # initialize relative positional embeddings
            self.rel_pos_h = nn.Parameter(torch.zeros(2 * input_size[0] - 1, self.head_dim))
            self.rel_pos_w = nn.Parameter(torch.zeros(2 * input_size[1] - 1, self.head_dim))

            if not rel_pos_zero_init:
                nn.init.trunc_normal_(self.rel_pos_h, std=0.02)
                nn.init.trunc_normal_(self.rel_pos_w, std=0.02)

    def forward(self, x):
        B, H, W, C = x.shape
        # (B, H * W, 3, nHead, head_sim)  ->  (3, B, nHead, H * W, head_dim)
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        # (B * nHead, H * W, head_dim)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)
        
        if fused_attn and (not self.use_rel_pos):
            x = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0,
            )
        else:
            attn = (q * self.scale) @ k.transpose(-2, -1)

            if self.use_rel_pos:
                attn = add_decomposed_rel_pos(attn, q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))
            
            attn = attn.softmax(dim=-1)
            x = attn @ v

        x = x.reshape(B, self.num_heads, H, W, self.head_dim).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        x = self.proj(x)

        return x


class Block(nn.Module):
    """
    Transformer blocks with support of window attention.
    """
    def __init__(
        self,
        dim,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        ls_init_values=None,
        use_rel_pos=False,
        rel_pos_zero_init=True,
        window_size=0,
        input_size=None,
    ):
        """
        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of attention heads in each ViT block.
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
            qkv_bias (bool): If True, add a learnable bias to query, key, value.
            drop_path (float): Stochastic depth rate.
            norm_layer (nn.Module): Normalization layer.
            act_layer (nn.Module): Activation layer.
            use_rel_pos (bool): If True, add relative positional embeddings to the attention map.
            rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
            window_size (int): Window size for window attention blocks. If it equals 0, then not
                use window attention.
            input_size (int or None): Input resolution for calculating the relative positional
                parameter size.
        """
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            use_rel_pos=use_rel_pos,
            rel_pos_zero_init=rel_pos_zero_init,
            input_size=input_size if window_size == 0 else (window_size, window_size),
        )
        self.ls1 = LayerScale(dim, init_values=ls_init_values) if ls_init_values else nn.Identity()

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer)
        self.ls2 = LayerScale(dim, init_values=ls_init_values) if ls_init_values else nn.Identity()

        self.window_size = window_size
    
    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        # Window partition
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, self.window_size)

        x = self.attn(x)
        # Reverse window partition
        if self.window_size > 0:
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))

        x = shortcut + self.drop_path(self.ls1(x))
        x = x + self.drop_path(self.ls2(self.mlp(self.norm2(x))))
        return x


class VisionTransformer(nn.Module):
    """
    Vision Transformer with support for in-context learning.
    """
    def __init__(
            self,
            img_size=1024,
            patch_size=16,
            in_chans=3,
            embed_dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_path_rate=0.0,
            norm_layer=nn.LayerNorm,
            act_layer=nn.GELU,
            ls_init_values=None,
            use_abs_pos=True,
            use_rel_pos=False,
            rel_pos_zero_init=True,
            window_size=0,
            window_block_index=(),
            out_feature_index=(),
            out_chans=256,
            pretrain_img_size=256,
            pretrain_use_cls_token=True,
    ):
        """
        Args:
            img_size (int): input image size.
            patch_size (int): Patch size.
            in_chans (int): image channels.
            embed_dim (int): patch embedding dimension.
            depth (int): depth of ViT.
            num_heads (int): attention heads.
            mlp_ratio (float): ratio of mlp hidden dim to embedding dim.
            qkv_bias (bool): If True, add a learnable bias to query, key, value.
            drop_path_rate (float): stochastic depth rate.
            norm_layer (nn.Module): normalization layer.
            act_layer (nn.Module): activation layer.
            use_abs_pos (bool): If True, use absolute positional embeddings.
            use_rel_pos (bool): If True, add relative positional embeddings to the attention map.
            rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
            window_size (int): Window size for window attention blocks.
            window_block_index (list): Indexes for blocks using window attention.
            out_feature_index (list): Indexes for blocks output features.
            pretrain_img_size (int): input image size for pretraining models.
            pretrain_use_cls_token (bool): If True, pretrainig models use class token.
        """
        super().__init__()
        self._out_feature_index = out_feature_index
        self._out_feature_channel = embed_dim
        self._out_feature_stride = patch_size
        self._ls_init_values = ls_init_values
        self.num_heads = num_heads
        self.pretrain_use_cls_token = pretrain_use_cls_token
        self.pretrain_img_size = pretrain_img_size
        
        self.patch_embed = PatchEmbed(
            in_chans=in_chans,
            embed_dim=embed_dim,
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
        )

        if use_abs_pos:
            # initialize absolute positional embedding with pretrain image size.
            num_patches = (pretrain_img_size // patch_size) ** 2
            num_positions = (num_patches + 1) if pretrain_use_cls_token else num_patches
            self.pos_embed = nn.Parameter(torch.zeros(1, num_positions, embed_dim))
            setattr(self.patch_embed, 'num_patches', num_patches)
        else:
            self.pos_embed = None
        
        # stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.blocks = nn.ModuleList()
        for i in range(depth):
            block = Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                ls_init_values=ls_init_values,
                use_rel_pos=(use_rel_pos and i not in window_block_index),
                rel_pos_zero_init=rel_pos_zero_init,
                window_size=window_size if i in window_block_index else 0,
                input_size=(img_size // patch_size, img_size // patch_size),
            )
            self.blocks.append(block)
        
        self.norm = norm_layer(embed_dim)
        out_embed = nn.Sequential(
            nn.Linear(embed_dim, out_chans, bias=True),
            norm_layer(out_chans),
        )
        self.out_embed = nn.Identity() if out_chans == embed_dim else out_embed

        self._icl_embed_dim = out_chans
        
        if self.pos_embed is not None:
            trunc_normal_(self.pos_embed, std=0.02)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def no_weight_decay(self):
        return {'pos_embed'}
    
    def forward(self, imgs: torch.Tensor):
        query = imgs[:, :3, :, :]
        prompt = imgs[:, 3:, :, :]

        B, C, H, W = prompt.shape
        num_imgs = C // 3   # N-shot
        prompt = (prompt
                  .reshape(B, num_imgs, 3, H, W)
                  .reshape(B * num_imgs, 3, H, W)
                  .contiguous())   # (N*B)3HW

        x = torch.cat((query, prompt), dim=0)   # cat along batch dimension
        x = self.patch_embed(x)   # BHWC

        if self.pos_embed is not None:
            x = x + get_abs_win_pos(
                self.pos_embed, self.pretrain_use_cls_token, (x.shape[1], x.shape[2])
            )
        
        for blk in self.blocks:
            x = blk(x)
                    
        x = self.out_embed(self.norm(x))

        outputs = {}
        D = self._icl_embed_dim

        query_feat = x[:B]
        query_feat = query_feat.reshape(B, -1, D).contiguous()   # BHWD -> BLD
        outputs['query_feat'] = query_feat

        prompt_feat = x[B:]
        # (N*B)HWD -> BNHWD -> B(N*H*W)D
        prompt_feat = prompt_feat.reshape(B, num_imgs, x.shape[1], x.shape[2], D)
        prompt_feat = prompt_feat.reshape(B, -1, D).contiguous()
        outputs['prompt_feat'] = prompt_feat   # BND, N = num imgs * L
        
        return outputs


def vit_base_patch16(**kwargs):
    model = VisionTransformer(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-5), 
        window_block_index=[
            # 2, 5, 8 11 for global attention
            0,
            1,
            3,
            4,
            6,
            7,
            9,
            10,
        ],
        out_feature_index=[11], **kwargs)
    return model

def vit_large_patch16(**kwargs):
    model = VisionTransformer(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-5),
        window_block_index=(
            list(range(0, 5)) + list(range(6, 11)) + list(range(12, 17)) + list(range(18, 23))
        ),
        out_feature_index=[23], **kwargs)
    return model

def vit_huge_patch16(**kwargs):
    model = VisionTransformer(
        patch_size=16, embed_dim=1280, depth=32, num_heads=16, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-5),
        window_block_index=(
            list(range(0, 7)) + list(range(8, 15)) + list(range(16, 23)) + list(range(24, 31))
        ),
        out_feature_index=[31], **kwargs)
    return model

def vit_base_patch16_dinov2(**kwargs):
    model = VisionTransformer(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-5), ls_init_values=1e-5,
        window_block_index=[
            # 2, 5, 8 11 for global attention
            0,
            1,
            3,
            4,
            6,
            7,
            9,
            10,
        ],
        out_feature_index=[11], **kwargs)
    return model

def vit_large_patch16_dinov2(**kwargs):
    model = VisionTransformer(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-5), ls_init_values=1e-5,
        window_block_index=(
            list(range(0, 5)) + list(range(6, 11)) + list(range(12, 17)) + list(range(18, 23))
        ),
        out_feature_index=[23], **kwargs)
    return model

from .vit_dinov3 import (
    vit_base_patch16_dinov3,
    vit_large_patch16_dinov3,
)

from .vit_pe import (
    vit_base_patch16_pe_spatial,
    vit_large_patch16_pe_spatial,
)