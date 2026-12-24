import torch
import torch.nn as nn
from functools import partial
from timm.models.layers import DropPath, Mlp
from .utils import (
    PatchEmbed,
    create_rope_embed,
    apply_rot_embed_cat,
    get_abs_win_pos,
    window_partition,
    window_unpartition,
)

global fused_attn
fused_attn = hasattr(torch.nn.functional, 'scaled_dot_product_attention')


class AttentionRope(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=12,
        qkv_bias=True,
        rotate_half=False,
        window_size=0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.rotate_half = rotate_half
        self.window_size = window_size

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, rope=None):
        B, H, W, C = x.shape
        # (B, H, W, 3, nHead, head_dim)
        qkv = self.qkv(x).reshape(B, H, W, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(3)

        if rope is not None:
            # (B, H*W, nHead, head_dim)  ->  (B, nHead, H*W, head_dim)
            q_rope = q.reshape(B, H * W, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            k_rope = k.reshape(B, H * W, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

            q_rope = apply_rot_embed_cat(q_rope, rope, half=self.rotate_half).type_as(v)
            k_rope = apply_rot_embed_cat(k_rope, rope, half=self.rotate_half).type_as(v)

            # (B, nHead, H*W, head_dim)  ->  (B, nHead, H, W, head_dim)  ->  (B, H, W, nHead, head_dim)
            q = q_rope.reshape(B, self.num_heads, H, W, self.head_dim).permute(0, 2, 3, 1, 4)
            k = k_rope.reshape(B, self.num_heads, H, W, self.head_dim).permute(0, 2, 3, 1, 4)

        # Window partition
        if self.window_size > 0:
            q = q.reshape(B, H, W, C)
            k = k.reshape(B, H, W, C)
            v = v.reshape(B, H, W, C)

            # (B_win, window_size, window_size, C)
            q, pad_hw = window_partition(q, self.window_size)
            k, _ = window_partition(k, self.window_size)
            v, _ = window_partition(v, self.window_size)

            B_win = q.shape[0]   # B * (H // window_size) * (W // window_size)
            win_size = self.window_size * self.window_size
            q = q.reshape(B_win, win_size, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            k = k.reshape(B_win, win_size, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            v = v.reshape(B_win, win_size, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        else:
            # glabal attention
            q = q.reshape(B, H * W, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            k = k.reshape(B, H * W, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            v = v.reshape(B, H * W, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        if fused_attn:
            x = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            x = attn @ v
        
        # Reverse window partition
        if self.window_size > 0:
            x = x.permute(0, 2, 1, 3).reshape(B_win, self.window_size, self.window_size, C)
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))
        else:
            x = x.permute(0, 2, 1, 3).reshape(B, H, W, C)
        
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
        rotate_half=False,
        window_size=0,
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
            rotate_half (bool): Use half rotation layout (rotate D/2 dims), else use interleaved rotation layout.
            rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
            window_size (int): Window size for window attention blocks. If it equals 0, then not
                use window attention.
        """
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = AttentionRope(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            rotate_half=rotate_half,
            window_size=window_size,
        )
        self.gamma_1 = nn.Parameter(ls_init_values * torch.ones(dim)) if ls_init_values is not None else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer)
        self.gamma_2 = nn.Parameter(ls_init_values * torch.ones(dim)) if ls_init_values is not None else None
    
    def forward(self, x, rope=None):
        if self.gamma_1 is None:
            x = x + self.drop_path(self.attn(self.norm1(x), rope))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        else:
            x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x), rope))
            x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        return x


class VisionTransformer(nn.Module):
    """
    Vision Transformer with Rotary Pos Embed.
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
            rope_type="cat",
            ref_feat_shape=(32, 32),
            rope_grid_offset=1.,
            rope_grid_indexing='xy',
            rope_temperature=10000.,
            rope_rotate_half=False,
            use_rot_pos_emb=True,
            use_abs_pos=True,
            window_size=0,
            window_block_index=(),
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
            window_size (int): Window size for window attention blocks.
            window_block_index (list): Indexes for blocks using window attention.
        """
        super().__init__()
        self._out_feature_channel = embed_dim
        self._out_feature_stride = patch_size
        self._ls_init_values = ls_init_values
        self.num_heads = num_heads
        self.pretrain_use_cls_token = pretrain_use_cls_token
        
        self.patch_embed = PatchEmbed(
            in_chans=in_chans,
            embed_dim=embed_dim,
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
            bias=False,
        )

        if use_abs_pos:
            # initialize absolute positional embedding with pretrain image size.
            num_patches = (pretrain_img_size // patch_size) ** 2
            num_positions = (num_patches + 1) if pretrain_use_cls_token else num_patches
            self.pos_embed = nn.Parameter(torch.zeros(1, num_positions, embed_dim))
            setattr(self.patch_embed, 'num_patches', num_patches)
        else:
            self.pos_embed = None

        if use_rot_pos_emb:
            # rope for pe
            rope_kwargs = dict(
                dim=embed_dim,
                num_heads=num_heads,
                feat_shape=ref_feat_shape,
                temperature=rope_temperature,
                grid_indexing=rope_grid_indexing,
                in_pixels=False,
                grid_offset=rope_grid_offset,
                ref_feat_shape=ref_feat_shape,
            )
            self.rope = create_rope_embed(rope_type=rope_type, **rope_kwargs)
        else:
            self.rope = None
        
        self.norm_pre = norm_layer(embed_dim)
        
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
                rotate_half=rope_rotate_half,
                window_size=window_size if i in window_block_index else 0,
            )
            self.blocks.append(block)
        
        out_embed = nn.Sequential(
            nn.Linear(embed_dim, out_chans, bias=True),
            norm_layer(out_chans),
        )
        self.out_embed = nn.Identity() if out_chans == embed_dim else out_embed

        self._icl_embed_dim = out_chans
        
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        
    def _pos_embed(self, x):
        rot_pos_embed = self.rope.get_embed() if self.rope is not None else None

        return rot_pos_embed
    
    def forward(self, imgs: torch.Tensor):
        query = imgs[:, :3, :, :]
        prompt = imgs[:, 3:, :, :]

        B, NC, H, W = prompt.shape
        num_imgs = NC // 3   # N-shot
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
        
        rot_pos_embed = self._pos_embed(x)
        
        x = self.norm_pre(x)
        for blk in self.blocks:
            x = blk(x, rope=rot_pos_embed)
            
        x = self.out_embed(x)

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


def vit_base_patch16_pe_spatial(**kwargs):
    model = VisionTransformer(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), ls_init_values=None,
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
        **kwargs)
    return model

def vit_large_patch16_pe_spatial(**kwargs):
    model = VisionTransformer(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), ls_init_values=None,
        window_block_index=(
            list(range(0, 5)) + list(range(6, 11)) + list(range(12, 17)) + list(range(18, 23))
        ),
        **kwargs)
    return model