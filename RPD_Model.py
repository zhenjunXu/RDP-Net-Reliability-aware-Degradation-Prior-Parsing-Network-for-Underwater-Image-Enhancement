


import math
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Basic layers
# ============================================================
class Mish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.tanh(F.softplus(x))


def _make_divisible(v: int, divisor: int = 8, min_value: Optional[int] = None) -> int:
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = F.adaptive_avg_pool2d(x, 1)
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s


class SELayer(nn.Module):
    """SE layer used in DFFM/FFMM."""

    def __init__(self, inp: int, oup: int, reduction: int = 4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        hidden = max(1, _make_divisible(inp // reduction))
        self.fc = nn.Sequential(
            nn.Conv2d(oup, hidden, kernel_size=1, stride=1, padding=0),
            Mish(),
            nn.Conv2d(hidden, oup, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class ResBlock(nn.Module):
    """Small residual block for Coarse-Net."""

    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=True),
            Mish(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution used in DA-ADEM identity/context branch."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 3, padding: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=k,
            padding=padding,
            groups=in_ch,
            bias=False,
        )
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


# ============================================================
# Pixel Difference Convolutions: CPDC / APDC / RPDC
# ============================================================
class CDConv2d(nn.Module):
    """
    CPDC-like central difference convolution.
    y = vanilla_conv(x, W) - conv(x, sum(W)).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        assert kernel_size == 3
        assert dilation in (1, 2)
        assert padding == dilation
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels // groups, kernel_size, kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights_c = self.weight.sum(dim=(2, 3), keepdim=True)
        yc = F.conv2d(
            x,
            weights_c,
            stride=self.stride,
            padding=0,
            groups=self.groups,
        )
        y = F.conv2d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        return y - yc


class ADConv2d(nn.Module):
    """
    APDC-like angular difference convolution.
    The 3x3 weights are converted to angular-difference weights before conv.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        assert kernel_size == 3
        assert dilation in (1, 2)
        assert padding == dilation
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels // groups, kernel_size, kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = self.weight.shape
        weights = self.weight.view(shape[0], shape[1], -1)
        # Angular-difference re-ordering.
        weights_conv = (weights - weights[:, :, [3, 0, 1, 6, 4, 2, 7, 8, 5]]).view(shape)
        return F.conv2d(
            x,
            weights_conv,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )


class RDConv2d(nn.Module):
    """
    RPDC-like radial difference convolution.
    Convert 3x3 weights into a sparse 5x5 radial-difference kernel.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        assert kernel_size == 3
        assert dilation in (1, 2)
        self.stride = stride
        self.padding = 2 * dilation
        self.dilation = dilation
        self.groups = groups
        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels // groups, kernel_size, kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = self.weight.shape
        buffer = self.weight.new_zeros(shape[0], shape[1], 5 * 5)
        weights = self.weight.view(shape[0], shape[1], -1)

        # Place neighbor weights into outer ring and opposite inner ring.
        buffer[:, :, [0, 2, 4, 10, 14, 20, 22, 24]] = weights[:, :, 1:]
        buffer[:, :, [6, 7, 8, 11, 13, 16, 17, 18]] = -weights[:, :, 1:]
        buffer[:, :, 12] = 0.0

        kernel = buffer.view(shape[0], shape[1], 5, 5)
        return F.conv2d(
            x,
            kernel,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )


# ============================================================
# RADP-GM: Fast Reliability-aware Degradation Region Routing Module
# ============================================================
class RegionTransformerBlock(nn.Module):

    def __init__(self, embed_dim: int, num_heads: int = 4, mlp_ratio: float = 1.5):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads."
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(embed_dim)
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=True)

        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = max(embed_dim, int(embed_dim * mlp_ratio))
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden, bias=True),
            nn.GELU(),
            nn.Linear(hidden, embed_dim, bias=True),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        return_attn: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        b, k, e = tokens.shape

        x_norm = self.norm1(tokens)
        qkv = self.qkv(x_norm).view(b, k, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3,B,heads,K,head_dim)
        q, kk, v = qkv[0], qkv[1], qkv[2]

        attn = torch.matmul(q, kk.transpose(-2, -1)) * self.scale  # (B,heads,K,K)
        attn = torch.softmax(attn, dim=-1)

        out = torch.matmul(attn, v)  # (B,heads,K,head_dim)
        out = out.transpose(1, 2).contiguous().view(b, k, e)
        out = self.proj(out)

        x = tokens + out
        x = x + self.ffn(self.norm2(x))

        if return_attn:
            return x, attn
        return x


class FastRegionResidualExpertBank(nn.Module):
    def __init__(self, channels: int, num_experts: int, hidden_dim: Optional[int] = None):
        super().__init__()
        self.channels = channels
        self.num_experts = num_experts
        hidden = hidden_dim if hidden_dim is not None else max(8, channels // 4)

        self.trunk = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, stride=1, padding=0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                hidden,
                hidden,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=hidden,
                bias=True,
            ),
            nn.SiLU(inplace=True),
        )
        self.expert_heads = nn.Conv2d(
            hidden,
            num_experts * channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        y = self.expert_heads(self.trunk(x))
        return y.view(b, self.num_experts, self.channels, h, w)


class RADPGM(nn.Module):

    def __init__(
        self,
        in_channels: int,
        num_regions: int = 4,
        embed_dim: int = 64,
        hidden_dim: int = 32,
        num_heads: int = 4,
        eps: float = 1e-6,
        return_aux_default: bool = False,
        softmax_temperature: float = 1.6,
        learned_mask_ratio: float = 0.25,
        mask_floor: float = 0.02,
        smooth_mask: bool = True,
        detach_feature_condition: bool = True,
        num_experts: Optional[int] = None,
        expert_hidden_dim: Optional[int] = None,
        max_embed_dim: int = 32,
        fast_residual_downsample: bool = True,
        residual_downsample_threshold: int = 160,
        residual_downsample_scale: float = 0.5,
        use_out_norm: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_regions = num_regions
        embed_dim = int(min(embed_dim, max_embed_dim))
        hidden_dim = int(min(hidden_dim, max(8, embed_dim)))
        if embed_dim % num_heads != 0:
            embed_dim = max(num_heads, (embed_dim // num_heads) * num_heads)

        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.eps = eps
        self.return_aux_default = return_aux_default
        self.softmax_temperature = softmax_temperature
        self.learned_mask_ratio = learned_mask_ratio
        self.mask_floor = mask_floor
        self.smooth_mask = smooth_mask
        self.detach_feature_condition = detach_feature_condition
        self.num_experts = int(num_experts) if num_experts is not None else num_regions
        self.fast_residual_downsample = fast_residual_downsample
        self.residual_downsample_threshold = residual_downsample_threshold
        self.residual_downsample_scale = residual_downsample_scale
        reliability_in_ch = 3  # intensity / boundary / color_shift
        descriptor_in_ch = 4   # + reliability

        self.reliability_head = nn.Sequential(
            nn.Conv2d(reliability_in_ch, hidden_dim, kernel_size=1, stride=1, padding=0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

        self.descriptor_encoder = nn.Sequential(
            nn.Conv2d(descriptor_in_ch, hidden_dim, kernel_size=1, stride=1, padding=0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                hidden_dim,
                hidden_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=hidden_dim,
                bias=True,
            ),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, embed_dim, kernel_size=1, stride=1, padding=0, bias=True),
            nn.SiLU(inplace=True),
        )

        # Learnable degradation prototypes.
        self.degradation_prototypes = nn.Parameter(torch.randn(num_regions, embed_dim))
        self.prototype_scale = nn.Parameter(torch.tensor(8.0))
        self.mask_refine_head = nn.Conv2d(
            embed_dim,
            num_regions,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )
        self.learned_logit_scale = nn.Parameter(torch.tensor(0.15))

        self.content_embedding = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=1, stride=1, padding=0, bias=True),
            nn.SiLU(inplace=True),
        )
        self.degradation_embedding = nn.Identity()
        self.reliability_embedding = nn.Sequential(
            nn.Conv2d(1, embed_dim, kernel_size=1, stride=1, padding=0, bias=True),
            nn.SiLU(inplace=True),
        )

        self.token_fusion = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim, bias=True),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim, bias=True),
        )

        self.region_transformer = RegionTransformerBlock(
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=1.5,
        )

        self.expert_bank = FastRegionResidualExpertBank(
            channels=in_channels,
            num_experts=self.num_experts,
            hidden_dim=expert_hidden_dim if expert_hidden_dim is not None else max(8, in_channels // 4),
        )
        self.expert_router = nn.Linear(embed_dim, self.num_experts, bias=True)
        self.residual_gamma = nn.Parameter(torch.tensor(0.10))

        self.channel_proj = nn.Linear(embed_dim, in_channels, bias=True)
        self.spatial_proj = nn.Linear(embed_dim, 1, bias=True)

        self.out_norm = nn.InstanceNorm2d(in_channels, affine=True) if use_out_norm else nn.Identity()

        self._init_heads()

    def _init_heads(self) -> None:
        if isinstance(self.mask_refine_head, nn.Conv2d):
            nn.init.zeros_(self.mask_refine_head.weight)
            nn.init.zeros_(self.mask_refine_head.bias)

        with torch.no_grad():
            self.degradation_prototypes.normal_(0.0, 0.02)
            diag = min(self.num_regions, self.embed_dim)
            for i in range(diag):
                self.degradation_prototypes[i, i] = 1.0

    def _resize_rmt(self, rmt: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        if rmt.shape[-2:] != size:
            rmt = F.interpolate(rmt, size=size, mode="bilinear", align_corners=False)
        return rmt

    def _norm01(self, x: torch.Tensor) -> torch.Tensor:
        x_min = x.amin(dim=(2, 3), keepdim=True)
        x_max = x.amax(dim=(2, 3), keepdim=True)
        return (x - x_min) / (x_max - x_min + self.eps)

    def _fast_boundary(self, x: torch.Tensor) -> torch.Tensor:
        dx = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        dy = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        dx = F.pad(dx, (0, 1, 0, 0))
        dy = F.pad(dy, (0, 0, 0, 1))
        return self._norm01(dx + dy)

    def _fast_color_shift(self, feat: torch.Tensor) -> torch.Tensor:
        feat_for_stat = feat.detach() if self.detach_feature_condition else feat
        feat_mean = feat_for_stat.mean(dim=1, keepdim=True)
        local_mean = F.avg_pool2d(feat_mean, kernel_size=7, stride=1, padding=3)
        color_shift = torch.abs(feat_mean - local_mean)
        return self._norm01(color_shift)

    def _weighted_pool(self, x: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """
        x    : (B,C,H,W)
        masks: (B,K,H,W)
        return: (B,K,C)
        """
        masks_flat = masks.flatten(2)              # (B,K,HW)
        x_flat = x.flatten(2).transpose(1, 2)      # (B,HW,C)
        denom = masks_flat.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        return torch.bmm(masks_flat, x_flat) / denom

    def _make_descriptor(
        self,
        feat: torch.Tensor,
        rmt: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    
        rmt_norm = self._norm01(torch.clamp(rmt, 0.0, 1.0))
        rmt_boundary = self._fast_boundary(rmt_norm)
        color_shift = self._fast_color_shift(feat)

        reliability_input = torch.cat([rmt_norm, rmt_boundary, color_shift], dim=1)
        reliability_learned = self.reliability_head(reliability_input)

        reliability_base = torch.clamp(
            0.50 * (1.0 - rmt_boundary)
            + 0.30 * (1.0 - color_shift)
            + 0.20 * rmt_norm,
            0.0,
            1.0,
        )
        reliability_map = torch.clamp(0.60 * reliability_learned + 0.40 * reliability_base, 0.0, 1.0)

        degradation_map = self._norm01(
            0.65 * rmt_norm
            + 0.25 * rmt_boundary
            + 0.10 * color_shift
        )

        descriptor_input = torch.cat([rmt_norm, rmt_boundary, color_shift, reliability_map], dim=1)
        descriptor = self.descriptor_encoder(descriptor_input)

        cue_maps = {
            "rmt_norm": rmt_norm,
            "rmt_gradient": rmt_boundary,
            "color_shift": color_shift,
            "rmt_reliability_base": reliability_base,
        }
        return descriptor, descriptor_input, degradation_map, reliability_map, cue_maps
    def _prototype_decomposition(
        self,
        descriptor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        descriptor_norm = F.normalize(descriptor, p=2, dim=1, eps=self.eps)
        proto_norm = F.normalize(self.degradation_prototypes, p=2, dim=-1, eps=self.eps)
        scale = torch.clamp(self.prototype_scale, min=1.0, max=20.0)

        prototype_logits = torch.einsum("bdhw,kd->bkhw", descriptor_norm, proto_norm) * scale
        prototype_masks = torch.softmax(
            prototype_logits / max(float(self.softmax_temperature), 1e-4),
            dim=1,
        )

        raw_residual_logits = self.mask_refine_head(descriptor)
        residual_logits = torch.clamp(self.learned_logit_scale, min=0.0, max=1.0) * torch.tanh(raw_residual_logits)
        mask_logits = prototype_logits + residual_logits

        learned_masks = torch.softmax(
            mask_logits / max(float(self.softmax_temperature), 1e-4),
            dim=1,
        )

        alpha = min(max(float(self.learned_mask_ratio), 0.0), 1.0)
        region_masks = (1.0 - alpha) * prototype_masks + alpha * learned_masks
        region_masks = self._stabilize_masks(region_masks)
        return region_masks, mask_logits, prototype_logits, prototype_masks, learned_masks, raw_residual_logits

    def _stabilize_masks(self, masks: torch.Tensor) -> torch.Tensor:
        if self.smooth_mask:
            masks = F.avg_pool2d(masks, kernel_size=3, stride=1, padding=1)

        floor = min(max(float(self.mask_floor), 0.0), 1.0 / max(self.num_regions, 1) - 1e-4)
        if floor > 0:
            masks = (1.0 - floor * self.num_regions) * masks + floor

        masks = masks / masks.sum(dim=1, keepdim=True).clamp_min(self.eps)
        return masks.clamp(min=self.eps, max=1.0)

    def _compute_expert_residuals(
        self,
        feat: torch.Tensor,
        region_masks: torch.Tensor,
        expert_weights: torch.Tensor,
        return_aux: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        返回：
            fused_residual   : (B,C,H,W)
            expert_outputs   : (B,Ee,C,H,W) or None
            region_residuals : (B,K,C,H,W) or None
        """
        b, c, h, w = feat.shape
        use_downsample = (
            self.fast_residual_downsample
            and max(h, w) > int(self.residual_downsample_threshold)
            and float(self.residual_downsample_scale) < 1.0
        )

        if use_downsample:
            small_h = max(8, int(round(h * float(self.residual_downsample_scale))))
            small_w = max(8, int(round(w * float(self.residual_downsample_scale))))
            feat_small = F.interpolate(feat, size=(small_h, small_w), mode="bilinear", align_corners=False)
            masks_small = F.interpolate(region_masks, size=(small_h, small_w), mode="bilinear", align_corners=False)
            masks_small = masks_small / masks_small.sum(dim=1, keepdim=True).clamp_min(self.eps)

            expert_outputs_small = self.expert_bank(feat_small)  # (B,Ee,C,h',w')
            region_residuals_small = torch.einsum("bke,bechw->bkchw", expert_weights, expert_outputs_small)
            fused_small = (masks_small.unsqueeze(2) * region_residuals_small).sum(dim=1)
            fused_residual = F.interpolate(fused_small, size=(h, w), mode="bilinear", align_corners=False)

            if return_aux:
                expert_outputs = expert_outputs_small.flatten(1, 2)
                expert_outputs = F.interpolate(expert_outputs, size=(h, w), mode="bilinear", align_corners=False)
                expert_outputs = expert_outputs.view(b, self.num_experts, c, h, w)

                region_residuals = region_residuals_small.flatten(1, 2)
                region_residuals = F.interpolate(region_residuals, size=(h, w), mode="bilinear", align_corners=False)
                region_residuals = region_residuals.view(b, self.num_regions, c, h, w)
            else:
                expert_outputs = None
                region_residuals = None
        else:
            expert_outputs = self.expert_bank(feat)  # (B,Ee,C,H,W)
            region_residuals = torch.einsum("bke,bechw->bkchw", expert_weights, expert_outputs)
            fused_residual = (region_masks.unsqueeze(2) * region_residuals).sum(dim=1)

        return fused_residual, expert_outputs, region_residuals

    def forward(
        self,
        feat: torch.Tensor,
        rmt: torch.Tensor,
        return_aux: Optional[bool] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        if return_aux is None:
            return_aux = self.return_aux_default

        b, c, h, w = feat.shape
        rmt = self._resize_rmt(rmt, (h, w))

        # 1) Fast reliability-aware degradation descriptor.
        descriptor, descriptor_input, degradation_map, reliability_map, cue_maps = self._make_descriptor(feat, rmt)

        # 2) Prototype-based soft region decomposition.
        (
            region_masks,
            mask_logits,
            prototype_logits,
            prototype_masks,
            learned_masks,
            raw_residual_logits,
        ) = self._prototype_decomposition(descriptor)

        # 3) Region token formation.
        content_emb = self.content_embedding(feat)
        degradation_emb = self.degradation_embedding(descriptor)
        reliability_emb = self.reliability_embedding(reliability_map)

        content_tokens = self._weighted_pool(content_emb, region_masks)
        degradation_tokens = self._weighted_pool(degradation_emb, region_masks)
        reliability_tokens = self._weighted_pool(reliability_emb, region_masks)

        token_cat = torch.cat([content_tokens, degradation_tokens, reliability_tokens], dim=-1)
        region_tokens = self.token_fusion(token_cat)

        # 4) Region token self-attention.
        if return_aux:
            refined_tokens, self_attention = self.region_transformer(region_tokens, return_attn=True)
        else:
            refined_tokens = self.region_transformer(region_tokens, return_attn=False)
            self_attention = None

        # 5) Region-wise residual experts and token routing.
        expert_weights = torch.softmax(self.expert_router(refined_tokens), dim=-1)  # (B,K,Ee)
        fused_residual, expert_outputs, region_residuals = self._compute_expert_residuals(
            feat=feat,
            region_masks=region_masks,
            expert_weights=expert_weights,
            return_aux=return_aux,
        )

        # 6) Region-aware residual feature fusion.
        gamma = torch.clamp(self.residual_gamma, min=0.0, max=1.0)
        out = feat + gamma * fused_residual
        out = self.out_norm(out)

        if return_aux:
            masks_flat = region_masks.flatten(2)
            region_weights = masks_flat.mean(dim=-1)
            region_weights = torch.softmax(region_weights, dim=1)

            channel_tokens = self.channel_proj(refined_tokens)
            channel_guidance = torch.sum(channel_tokens * region_weights.unsqueeze(-1), dim=1)
            channel_guidance = torch.sigmoid(channel_guidance).view(b, c, 1, 1)

            spatial_scores = torch.sigmoid(self.spatial_proj(refined_tokens)).view(b, self.num_regions, 1, 1)
            spatial_guidance = torch.sum(spatial_scores * region_masks, dim=1, keepdim=True)
            spatial_guidance = torch.clamp(spatial_guidance, 0.0, 1.0)

            aux = {
                "region_masks": region_masks,
                "mask_logits": mask_logits,
                "prior_logits": prototype_logits,
                "prior_masks": prototype_masks,
                "learned_masks": learned_masks,
                "raw_learned_logits": raw_residual_logits,
                "prototype_logits": prototype_logits,
                "prototype_masks": prototype_masks,
                "degradation_prototypes": self.degradation_prototypes.detach(),
                "condition_map": descriptor_input.detach(),
                "descriptor_map": descriptor.detach(),
                "degradation_map": degradation_map,
                "reliability_map": reliability_map.detach(),
                "cue_maps": {k: v.detach() for k, v in cue_maps.items()},
                "content_tokens": content_tokens,
                "degradation_tokens": degradation_tokens,
                "reliability_tokens": reliability_tokens,
                "region_tokens": region_tokens,
                "refined_tokens": refined_tokens,
                "self_attention": self_attention.detach() if self_attention is not None else None,
                "expert_weights": expert_weights.detach(),
                "expert_outputs": expert_outputs.detach() if expert_outputs is not None else None,
                "region_residuals": region_residuals.detach() if region_residuals is not None else None,
                "fused_residual": fused_residual.detach(),
                "region_weights": region_weights,
                "channel_guidance": channel_guidance.detach(),
                "spatial_guidance": spatial_guidance.detach(),
                "argmax_region": torch.argmax(region_masks, dim=1, keepdim=True),
            }
            return out, aux

        return out

def radp_auxiliary_loss(
    aux: Dict[str, Dict[str, torch.Tensor]],
    lambda_div: float = 0.005,
    lambda_balance: float = 0.010,
    lambda_token: float = 0.001,
    lambda_entropy: float = 0.030,
    lambda_degradation: float = 0.020,
    lambda_variation: float = 0.005,
    entropy_target: float = 0.72,
    min_mask_std: float = 0.025,
    div_margin: float = 0.72,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    total = None
    logs = {
        "radp_div": 0.0,
        "radp_balance": 0.0,
        "radp_token": 0.0,
        "radp_entropy": 0.0,
        "radp_degradation": 0.0,
        "radp_variation": 0.0,
    }
    count = 0

    for key in ("radp1", "radp2", "radp3"):
        if key not in aux:
            continue
        item = aux[key]
        masks = item["region_masks"]  # (B,K,H,W)
        b, k, _, _ = masks.shape
        device = masks.device
        dtype = masks.dtype
        eps = 1e-6
        p = masks.flatten(2)
        p_norm = F.normalize(p, p=2, dim=-1, eps=eps)
        sim = torch.bmm(p_norm, p_norm.transpose(1, 2))
        eye = torch.eye(k, device=device, dtype=dtype).unsqueeze(0)
        off_sim = sim * (1.0 - eye)
        div_loss = (F.relu(off_sim - div_margin) ** 2).sum() / (b * k * max(k - 1, 1))
        area = masks.mean(dim=(2, 3))
        target_area = torch.full_like(area, 1.0 / k)
        balance_loss = F.mse_loss(area, target_area)
        entropy = -(masks * torch.log(masks.clamp_min(eps))).sum(dim=1)  # (B,H,W)
        entropy = entropy.mean() / math.log(k)
        entropy_loss = F.relu(masks.new_tensor(entropy_target) - entropy) ** 2
        degradation_loss = masks.new_tensor(0.0)
        if "degradation_map" in item:
            deg = item["degradation_map"].clamp(0.0, 1.0)  # (B,1,H,W)
            deg_flat = deg.flatten(2)                       # (B,1,HW)
            denom = p.sum(dim=-1).clamp_min(eps)            # (B,K)
            region_level = (p * deg_flat).sum(dim=-1) / denom
            centers = torch.linspace(
                0.5 / k,
                1.0 - 0.5 / k,
                steps=k,
                device=device,
                dtype=dtype,
            ).view(1, k)
            degradation_loss = F.mse_loss(region_level, centers.expand_as(region_level))
        mask_std = masks.std(dim=(2, 3), unbiased=False).mean()
        variation_loss = F.relu(masks.new_tensor(min_mask_std) - mask_std) ** 2
        token_loss = masks.new_tensor(0.0)
        if "refined_tokens" in item:
            tokens = item["refined_tokens"]
            tokens = F.normalize(tokens, p=2, dim=-1, eps=eps)
            tsim = torch.bmm(tokens, tokens.transpose(1, 2))
            toff = tsim * (1.0 - eye)
            token_loss = (F.relu(toff - 0.30) ** 2).sum() / (b * k * max(k - 1, 1))

        loss = (
            lambda_div * div_loss
            + lambda_balance * balance_loss
            + lambda_token * token_loss
            + lambda_entropy * entropy_loss
            + lambda_degradation * degradation_loss
            + lambda_variation * variation_loss
        )
        total = loss if total is None else total + loss
        logs["radp_div"] += float(div_loss.detach().cpu())
        logs["radp_balance"] += float(balance_loss.detach().cpu())
        logs["radp_token"] += float(token_loss.detach().cpu())
        logs["radp_entropy"] += float(entropy.detach().cpu())
        logs["radp_degradation"] += float(degradation_loss.detach().cpu())
        logs["radp_variation"] += float(mask_std.detach().cpu())
        count += 1

    if total is None:
        total = torch.tensor(0.0)
    if count > 0:
        logs = {k: v / count for k, v in logs.items()}
    return total, logs

class SCPDC(nn.Module):

    def __init__(
        self,
        dim: int,
        reduction: int = 4,
        use_gn: bool = True,
        gate_kernel_size: int = 3,
        eps: float = 1e-6,
    ):
        super().__init__()
        assert dim >= reduction, "dim must be >= reduction."
        assert gate_kernel_size in (3, 5, 7), "gate_kernel_size should be 3, 5, or 7."

        self.dim = dim
        self.reduced_dim = max(1, dim // reduction)
        self.eps = eps
        self.act = Mish()
        self.reduce = nn.Conv2d(dim, self.reduced_dim, kernel_size=1, bias=True)
        self.cpdc = CDConv2d(self.reduced_dim, self.reduced_dim, kernel_size=3, padding=1, dilation=1)
        self.apdc = ADConv2d(self.reduced_dim, self.reduced_dim, kernel_size=3, padding=1, dilation=1)
        self.rpdc = RDConv2d(self.reduced_dim, self.reduced_dim, kernel_size=3, padding=1, dilation=1)
        self.detail_fuse = nn.Sequential(
            nn.Conv2d(self.reduced_dim * 3, self.reduced_dim, kernel_size=1, bias=True),
            Mish(),
        )
        gate_padding = gate_kernel_size // 2
        self.gate_conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=gate_kernel_size, stride=1, padding=gate_padding, bias=True),
            nn.Sigmoid(),
        )
        self.expand = nn.Conv2d(self.reduced_dim, dim, kernel_size=1, bias=True)

        if use_gn:
            gn_groups = 8 if dim % 8 == 0 else 1
            self.norm = nn.GroupNorm(gn_groups, dim)
        else:
            self.norm = nn.Identity()
        self.gamma = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _structure_energy(x: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.abs(x), dim=1, keepdim=True)

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        # x: (B,C,H,W)
        fr = self.act(self.reduce(x))  # (B,C/4,H,W)

        # Candidate high-frequency responses from three PDC variants.
        dc = self.act(self.cpdc(fr))
        da = self.act(self.apdc(fr))
        dr = self.act(self.rpdc(fr))

        # Fuse PDC responses into one candidate detail map.
        d = self.detail_fuse(torch.cat([dc, da, dr], dim=1))  # (B,C/4,H,W)

        # Structure-consistency gate.
        # E  : raw PDC high-frequency energy.
        # Es : locally coherent/stable response after mild smoothing.
        # En : unstable residual energy, indicating noise-like isolated response.
        e = self._structure_energy(d)
        es = F.avg_pool2d(e, kernel_size=3, stride=1, padding=1)
        en = torch.abs(e - es)
        g = self.gate_conv(torch.cat([es, en], dim=1))  # (B,1,H,W)

        # Only reliable structure-consistent details are injected.
        d_clean = d * g
        residual = self.expand(d_clean)
        residual = self.norm(residual)

        out = x + self.gamma * residual

        if return_aux:
            aux = {
                "pdc_cpdc": dc.detach(),
                "pdc_apdc": da.detach(),
                "pdc_rpdc": dr.detach(),
                "pdc_detail": d.detach(),
                "raw_energy": e.detach(),
                "stable_energy": es.detach(),
                "noise_like_energy": en.detach(),
                "structure_gate": g.detach(),
                "clean_detail": d_clean.detach(),
                "residual": residual.detach(),
            }
            return out, aux

        return out

DAADEM = SCPDC
DEModuleImproved = SCPDC


# ============================================================
# DFFM: Detail Feature Fusion Module
# ============================================================
class DFFM(nn.Module):

    def __init__(self, indim1: int, indim2: int, outdim: int):
        super().__init__()
        self.mam = SELayer(indim1 + indim2, indim1 + indim2)
        self.mam2 = SELayer(outdim * 3, outdim * 3)

        self.conv1 = nn.Conv2d(indim1, outdim, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(indim2, outdim, kernel_size=1, stride=1, padding=0)
        self.conv3 = nn.Conv2d(indim1 + indim2, outdim, kernel_size=1, stride=1, padding=0)
        self.conv4 = nn.Conv2d(outdim * 3, outdim, kernel_size=1, stride=1, padding=0)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        if x1.shape[-2:] != x2.shape[-2:]:
            x2 = F.interpolate(x2, size=x1.shape[-2:], mode="bilinear", align_corners=False)

        x = torch.cat((x1, x2), dim=1)
        x = self.mam(x)

        x1p = self.conv1(x1)
        x2p = self.conv2(x2)
        gate = self.conv3(x)

        x1p = x1p * gate
        x2p = x2p * gate

        out = torch.cat((x1p, x2p, gate), dim=1)
        out = self.mam2(out)
        out = self.conv4(out)
        return out


# Backward-compatible alias.
FFMM = DFFM


# ============================================================
# Coarse-Net
# ============================================================
class CoarseNet(nn.Module):

    def __init__(
        self,
        in_ch: int = 4,
        base_ch: int = 48,
        num_regions: int = 4,
        embed_dim: int = 32,
        num_heads: int = 4,
    ):
        super().__init__()
        assert in_ch == 4, "CoarseNet input is concat(img, rmt), so in_ch should be 4."
        self.base_ch = base_ch

        # Encoder.
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, kernel_size=3, stride=1, padding=1, bias=True),
            Mish(),
            ResBlock(base_ch),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1, bias=True),
            Mish(),
            ResBlock(base_ch * 2),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=3, stride=2, padding=1, bias=True),
            Mish(),
            ResBlock(base_ch * 4),
        )

        # RADP-GM for each encoder scale.
        self.radp1 = RADPGM(
            in_channels=base_ch,
            num_regions=num_regions,
            embed_dim=embed_dim,
            hidden_dim=max(16, base_ch // 2),
            num_heads=num_heads,
        )
        self.radp2 = RADPGM(
            in_channels=base_ch * 2,
            num_regions=num_regions,
            embed_dim=embed_dim,
            hidden_dim=max(16, base_ch // 2),
            num_heads=num_heads,
        )
        self.radp3 = RADPGM(
            in_channels=base_ch * 4,
            num_regions=num_regions,
            embed_dim=embed_dim,
            hidden_dim=max(16, base_ch // 2),
            num_heads=num_heads,
        )

        # Bottleneck.
        self.bottleneck = nn.Sequential(
            ResBlock(base_ch * 4),
            ResBlock(base_ch * 4),
            SEBlock(base_ch * 4, reduction=8),
        )

        # Decoder.
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=4, stride=2, padding=1, bias=True),
            Mish(),
            ResBlock(base_ch * 2),
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=4, stride=2, padding=1, bias=True),
            Mish(),
            ResBlock(base_ch),
        )

        self.refine = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, kernel_size=3, stride=1, padding=1, bias=True),
            Mish(),
            nn.Conv2d(base_ch, 3, kernel_size=3, stride=1, padding=1, bias=True),
        )

        # Residual input projection.
        self.input_proj = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(
        self,
        img: torch.Tensor,
        rmt: torch.Tensor,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Dict[str, torch.Tensor]]]]:
        x = torch.cat([img, rmt], dim=1)

        e1 = self.enc1(x)   # (B,base,H,W)
        e2 = self.enc2(e1)  # (B,2base,H/2,W/2)
        e3 = self.enc3(e2)  # (B,4base,H/4,W/4)

        if return_aux:
            e1_g, aux1 = self.radp1(e1, rmt, return_aux=True)
            e2_g, aux2 = self.radp2(e2, rmt, return_aux=True)
            e3_g, aux3 = self.radp3(e3, rmt, return_aux=True)
        else:
            e1_g = self.radp1(e1, rmt)
            e2_g = self.radp2(e2, rmt)
            e3_g = self.radp3(e3, rmt)

        m = self.bottleneck(e3_g)

        d3 = self.dec3(m)
        if d3.shape[-2:] != e2_g.shape[-2:]:
            d3 = F.interpolate(d3, size=e2_g.shape[-2:], mode="bilinear", align_corners=False)
        d3 = d3 + e2_g

        d2 = self.dec2(d3)
        if d2.shape[-2:] != e1_g.shape[-2:]:
            d2 = F.interpolate(d2, size=e1_g.shape[-2:], mode="bilinear", align_corners=False)
        d2 = d2 + e1_g

        out = self.refine(d2)
        out = torch.sigmoid(out + self.input_proj(img))

        if return_aux:
            aux = {"radp1": aux1, "radp2": aux2, "radp3": aux3}
            return out, aux

        return out


# ============================================================
# Fine-Net
# ============================================================
class ConvBlock(nn.Module):
    """Conv + InstanceNorm + Mish with reflection padding."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(out_ch, affine=True),
            Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FineNet(nn.Module):

    def __init__(self, ch1: int = 128, ch2: int = 256):
        super().__init__()
        self.conv1 = ConvBlock(3, ch1)
        self.sc_pdc1 = SCPDC(ch1)

        self.conv2 = ConvBlock(ch1, ch2)
        self.sc_pdc2 = SCPDC(ch2)

        self.conv3 = ConvBlock(ch2, ch1)

        self.dffm1 = DFFM(ch1, ch1, ch1)
        self.sc_pdc3 = SCPDC(ch1)
        self.dffm2 = DFFM(ch2, ch1, ch1)

        self.out = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(ch1, 3, kernel_size=3, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, coarse: torch.Tensor, rmt: Optional[torch.Tensor] = None) -> torch.Tensor:
        f1 = self.conv1(coarse)
        f1_de = self.sc_pdc1(f1)

        f2 = self.conv2(f1_de)
        f2_de = self.sc_pdc2(f2)

        f3 = self.conv3(f2_de)
        f3 = self.dffm1(f1, f3)

        f3_de = self.sc_pdc3(f3)

        f4 = self.dffm2(f2, f3_de)
        out = self.out(f4)
        return out

# ============================================================
# Full RADP-Net
# ============================================================
class FullModel(nn.Module):

    def __init__(
        self,
        base_ch: int = 48,
        num_regions: int = 4,
        embed_dim: int = 32,
        num_heads: int = 4,
        fine_ch1: int = 128,
        fine_ch2: int = 256,
    ):
        super().__init__()
        self.coarse = CoarseNet(
            in_ch=4,
            base_ch=base_ch,
            num_regions=num_regions,
            embed_dim=embed_dim,
            num_heads=num_heads,
        )
        self.fine = FineNet(ch1=fine_ch1, ch2=fine_ch2)

    def forward(
        self,
        img: torch.Tensor,
        rmt: torch.Tensor,
        return_aux: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Dict[str, torch.Tensor]]],
    ]:
        if return_aux:
            coarse_out, aux = self.coarse(img, rmt, return_aux=True)
        else:
            coarse_out = self.coarse(img, rmt, return_aux=False)
            aux = None

        fine_out = self.fine(coarse_out)
        final_out = fine_out

        if return_aux:
            return final_out, coarse_out, fine_out, aux

        return final_out, coarse_out, fine_out

    def load_coarse_from(self, state_dict_or_path: Union[str, Dict[str, torch.Tensor]], strict: bool = True) -> None:
    
        if isinstance(state_dict_or_path, str):
            sd = torch.load(state_dict_or_path, map_location="cpu")
        else:
            sd = state_dict_or_path

        if isinstance(sd, dict):
            if "coarse_state_dict" in sd:
                sd = sd["coarse_state_dict"]
            elif "model_state_dict" in sd:
                sd = sd["model_state_dict"]
            elif "state_dict" in sd and isinstance(sd["state_dict"], dict):
                sd = sd["state_dict"]

        # Try direct loading first.
        try:
            self.coarse.load_state_dict(sd, strict=strict)
            return
        except Exception:
            pass

        # Strip common prefixes and keep keys belonging to self.coarse.
        coarse_state = {}
        coarse_keys = set(self.coarse.state_dict().keys())

        for k, v in sd.items():
            nk = k
            for p in ("module.coarse.", "coarse.", "module."):
                if nk.startswith(p):
                    nk = nk[len(p):]
            if nk in coarse_keys:
                coarse_state[nk] = v

        if len(coarse_state) == 0:
            raise RuntimeError("No matching CoarseNet parameters found in the given state_dict/checkpoint.")

        self.coarse.load_state_dict(coarse_state, strict=strict)


# ============================================================
# Optional builders and quick test
# ============================================================
def build_radpnet(
    base_ch: int = 48,
    num_regions: int = 4,
    embed_dim: int = 64,
    num_heads: int = 4,
    fine_ch1: int = 128,
    fine_ch2: int = 256,
) -> FullModel:
    return FullModel(
        base_ch=base_ch,
        num_regions=num_regions,
        embed_dim=embed_dim,
        num_heads=num_heads,
        fine_ch1=fine_ch1,
        fine_ch2=fine_ch2,
    )

# ============================================================
# Ablation Models for RAPR and SC-DEM
# ============================================================

class DirectRMTSkipInjection(nn.Module):

    def __init__(self, in_channels: int, hidden_dim: Optional[int] = None):
        super().__init__()
        hidden = hidden_dim if hidden_dim is not None else max(8, in_channels // 4)

        self.rmt_proj = nn.Sequential(
            nn.Conv2d(1, hidden, kernel_size=3, stride=1, padding=1, bias=True),
            Mish(),
            nn.Conv2d(hidden, in_channels, kernel_size=1, stride=1, padding=0, bias=True),
        )

        self.rmt_gate = nn.Sequential(
            nn.Conv2d(1, in_channels, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

        # Start from weak RMT injection to avoid unstable early training.
        self.gamma = nn.Parameter(torch.tensor(0.10))
        self.eps = 1e-6

    def _resize_rmt(self, rmt: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        if rmt.shape[-2:] != size:
            rmt = F.interpolate(rmt, size=size, mode="bilinear", align_corners=False)
        return rmt

    def _norm01(self, x: torch.Tensor) -> torch.Tensor:
        x_min = x.amin(dim=(2, 3), keepdim=True)
        x_max = x.amax(dim=(2, 3), keepdim=True)
        return (x - x_min) / (x_max - x_min + self.eps)

    def forward(
        self,
        feat: torch.Tensor,
        rmt: torch.Tensor,
        return_aux: bool = False,
    ):
        _, _, h, w = feat.shape
        rmt = self._resize_rmt(rmt, (h, w))
        rmt = self._norm01(torch.clamp(rmt, 0.0, 1.0))

        prior_feat = self.rmt_proj(rmt)
        gate = self.rmt_gate(rmt)

        gamma = torch.clamp(self.gamma, min=0.0, max=1.0)

        # Direct RMT prior injection into skip feature.
        out = feat + gamma * (feat * gate + prior_feat)

        if return_aux:
            aux = {
                "rmt_norm": rmt.detach(),
                "direct_gate": gate.detach(),
                "direct_prior_feat": prior_feat.detach(),
                "direct_residual": (gamma * (feat * gate + prior_feat)).detach(),
            }
            return out, aux

        return out


class CoarseNet_NoRAPR(CoarseNet):

    def __init__(
        self,
        in_ch: int = 4,
        base_ch: int = 48,
        num_regions: int = 4,
        embed_dim: int = 32,
        num_heads: int = 4,
    ):
        super().__init__(
            in_ch=in_ch,
            base_ch=base_ch,
            num_regions=num_regions,
            embed_dim=embed_dim,
            num_heads=num_heads,
        )

        # Replace RAPR/RADPGM with direct RMT skip injection.
        self.radp1 = DirectRMTSkipInjection(base_ch)
        self.radp2 = DirectRMTSkipInjection(base_ch * 2)
        self.radp3 = DirectRMTSkipInjection(base_ch * 4)

    def forward(
        self,
        img: torch.Tensor,
        rmt: torch.Tensor,
        return_aux: bool = False,
    ):
        x = torch.cat([img, rmt], dim=1)

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        if return_aux:
            e1_g, aux1 = self.radp1(e1, rmt, return_aux=True)
            e2_g, aux2 = self.radp2(e2, rmt, return_aux=True)
            e3_g, aux3 = self.radp3(e3, rmt, return_aux=True)
        else:
            e1_g = self.radp1(e1, rmt, return_aux=False)
            e2_g = self.radp2(e2, rmt, return_aux=False)
            e3_g = self.radp3(e3, rmt, return_aux=False)

        m = self.bottleneck(e3_g)

        d3 = self.dec3(m)
        if d3.shape[-2:] != e2_g.shape[-2:]:
            d3 = F.interpolate(d3, size=e2_g.shape[-2:], mode="bilinear", align_corners=False)
        d3 = d3 + e2_g

        d2 = self.dec2(d3)
        if d2.shape[-2:] != e1_g.shape[-2:]:
            d2 = F.interpolate(d2, size=e1_g.shape[-2:], mode="bilinear", align_corners=False)
        d2 = d2 + e1_g

        out = self.refine(d2)
        out = torch.sigmoid(out + self.input_proj(img))

        if return_aux:
            # Use different keys to avoid being treated as RAPR aux loss.
            aux = {
                "direct1": aux1,
                "direct2": aux2,
                "direct3": aux3,
            }
            return out, aux

        return out


class FineNet_NoSCDEM(FineNet):
    def __init__(self, ch1: int = 128, ch2: int = 256):
        super().__init__(ch1=ch1, ch2=ch2)

        self.sc_pdc1 = nn.Identity()
        self.sc_pdc2 = nn.Identity()
        self.sc_pdc3 = nn.Identity()


class FullModel_NoRAPR(FullModel):

    def __init__(
        self,
        base_ch: int = 48,
        num_regions: int = 4,
        embed_dim: int = 32,
        num_heads: int = 4,
        fine_ch1: int = 128,
        fine_ch2: int = 256,
    ):
        nn.Module.__init__(self)
        self.coarse = CoarseNet_NoRAPR(
            in_ch=4,
            base_ch=base_ch,
            num_regions=num_regions,
            embed_dim=embed_dim,
            num_heads=num_heads,
        )
        self.fine = FineNet(ch1=fine_ch1, ch2=fine_ch2)


class FullModel_NoSCDEM(FullModel):
    def __init__(
        self,
        base_ch: int = 48,
        num_regions: int = 4,
        embed_dim: int = 32,
        num_heads: int = 4,
        fine_ch1: int = 128,
        fine_ch2: int = 256,
    ):
        nn.Module.__init__(self)
        self.coarse = CoarseNet(
            in_ch=4,
            base_ch=base_ch,
            num_regions=num_regions,
            embed_dim=embed_dim,
            num_heads=num_heads,
        )
        self.fine = FineNet_NoSCDEM(ch1=fine_ch1, ch2=fine_ch2)


class FullModel_NoRAPR_NoSCDEM(FullModel):

    def __init__(
        self,
        base_ch: int = 48,
        num_regions: int = 4,
        embed_dim: int = 32,
        num_heads: int = 4,
        fine_ch1: int = 128,
        fine_ch2: int = 256,
    ):
        nn.Module.__init__(self)
        self.coarse = CoarseNet_NoRAPR(
            in_ch=4,
            base_ch=base_ch,
            num_regions=num_regions,
            embed_dim=embed_dim,
            num_heads=num_heads,
        )
        self.fine = FineNet_NoSCDEM(ch1=fine_ch1, ch2=fine_ch2)


def build_component_ablation_model(
    model_variant: str = "full",
    base_ch: int = 48,
    num_regions: int = 4,
    embed_dim: int = 32,
    num_heads: int = 4,
    fine_ch1: int = 128,
    fine_ch2: int = 256,
) -> nn.Module:
    """
    Build full model or component-wise ablation models.

    model_variant:
        full       : original RDP-Net with RAPR and SC-DEM
        wo_rapr    : remove RAPR, use direct RMT skip injection, keep SC-DEM
        wo_scdem   : keep RAPR, remove SC-DEM
        wo_both    : remove both RAPR and SC-DEM
    """
    model_variant = model_variant.lower()

    if model_variant == "full":
        return FullModel(
            base_ch=base_ch,
            num_regions=num_regions,
            embed_dim=embed_dim,
            num_heads=num_heads,
            fine_ch1=fine_ch1,
            fine_ch2=fine_ch2,
        )

    if model_variant == "wo_rapr":
        return FullModel_NoRAPR(
            base_ch=base_ch,
            num_regions=num_regions,
            embed_dim=embed_dim,
            num_heads=num_heads,
            fine_ch1=fine_ch1,
            fine_ch2=fine_ch2,
        )

    if model_variant == "wo_scdem":
        return FullModel_NoSCDEM(
            base_ch=base_ch,
            num_regions=num_regions,
            embed_dim=embed_dim,
            num_heads=num_heads,
            fine_ch1=fine_ch1,
            fine_ch2=fine_ch2,
        )

    if model_variant == "wo_both":
        return FullModel_NoRAPR_NoSCDEM(
            base_ch=base_ch,
            num_regions=num_regions,
            embed_dim=embed_dim,
            num_heads=num_heads,
            fine_ch1=fine_ch1,
            fine_ch2=fine_ch2,
        )

    raise ValueError(
        f"Unsupported model_variant: {model_variant}. "
        "Choose from ['full', 'wo_rapr', 'wo_scdem', 'wo_both']."
    )


