"""GLDNet for thermal image super-resolution. Configs can reproduce the original V1."""

from functools import partial
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange
from einops.layers.torch import Rearrange as EinopsRearrange
from timm.models.layers import DropPath, trunc_normal_
from basicsr.archs.dct_util import get_dct_transforms

from basicsr.utils.registry import ARCH_REGISTRY


def _activation(name):
    if not isinstance(name, str):
        return name
    activations = {"gelu": nn.GELU, "relu": nn.ReLU,
                   "silu": nn.SiLU, "identity": nn.Identity}
    try:
        return activations[name.lower()]
    except KeyError as error:
        raise ValueError(f"Unknown activation: {name}") from error


class ACNO(nn.Module):
    """Adaptive Cosine Neural Operator on cropped low-frequency coefficients."""

    def __init__(self, hidden_size: int, num_blocks: int = 8,
                 sparsity_threshold: float = 0.01, hidden_size_factor: int = 1,
                 use_residual: bool = True, init_scale: float = 0.02, activation=nn.ReLU):
        super().__init__()
        assert hidden_size % num_blocks == 0, "hidden_size must be divisible by num_blocks"

        self.hidden_size = hidden_size
        self.num_blocks = num_blocks
        self.block_size = self.hidden_size // self.num_blocks
        self.sparsity_threshold = sparsity_threshold
        self.hidden_size_factor = hidden_size_factor
        self.use_residual = use_residual
        self.scale = init_scale
        self.act = _activation(activation)()

        self.w1 = nn.Parameter(self.scale * torch.randn(
            self.num_blocks, self.block_size, self.block_size * self.hidden_size_factor))
        self.b1 = nn.Parameter(self.scale * torch.randn(
            self.num_blocks, self.block_size * self.hidden_size_factor))
        self.w2 = nn.Parameter(self.scale * torch.randn(
            self.num_blocks, self.block_size * self.hidden_size_factor, self.block_size))
        self.b2 = nn.Parameter(
            self.scale * torch.randn(self.num_blocks, self.block_size))

    def forward(self, x_dct: torch.Tensor) -> torch.Tensor:
        # x_dct shape: (B, C, kh, kw) - Already heavily cropped!
        B, C, kh, kw = x_dct.shape
        bias = x_dct

        x = x_dct.permute(0, 2, 3, 1).contiguous()
        x = x.view(B, kh, kw, self.num_blocks, self.block_size)

        o1 = self.act(torch.einsum('...bi,bio->...bo', x, self.w1) + self.b1)
        o2 = torch.einsum('...bi,bio->...bo', o1, self.w2) + self.b2

        o2 = F.softshrink(o2, lambd=self.sparsity_threshold)

        o2 = o2.reshape(B, kh, kw, C).permute(0, 3, 1, 2).contiguous()
        if self.use_residual:
            o2 = o2 + bias
        return o2


class HighFrequencyBranch(nn.Module):
    """Refine high-frequency detail in the spatial domain."""

    def __init__(self, dim: int, dw_kernel_size: int = 3, dw_dilation: int = 1,
                 dw_use_pw: bool = False, dw_scale_init: float = 0.0,
                 dw_use_highpass: bool = False, dw_fusion: str = "add",
                 act_layer=nn.Identity, conv_bias: bool = True, highpass_kernel_size: int = 3,
                 dw_use_scale: bool = False):
        super().__init__()
        k = dw_kernel_size
        d = dw_dilation
        pad = (k // 2) * d

        self.dw = nn.Conv2d(dim, dim, kernel_size=k,
                            padding=pad, dilation=d, groups=dim, bias=conv_bias)
        self.act = _activation(act_layer)()
        self.dw_use_pw = dw_use_pw
        if self.dw_use_pw:
            self.pw = nn.Conv2d(dim, dim, kernel_size=1, bias=conv_bias)

        self.scale = None
        if dw_use_scale:
            self.scale = nn.Parameter(torch.tensor(
                dw_scale_init, dtype=torch.float32))
        self.dw_use_highpass = dw_use_highpass
        self.dw_fusion = str(dw_fusion).lower()
        self.avgpool = nn.AvgPool2d(
            highpass_kernel_size, stride=1, padding=highpass_kernel_size // 2)

    def forward(self, x_tokens: torch.Tensor, spatial_size: Tuple[int, int]) -> torch.Tensor:
        B, N, C = x_tokens.shape
        H, W = spatial_size
        x2 = x_tokens.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()

        y0 = self.dw(x2)
        if self.dw_use_highpass:
            hp = x2 - self.avgpool(x2)
            yhp = self.dw(hp)
            if self.dw_fusion == "add":
                y = y0 + yhp
            elif self.dw_fusion == "avg":
                y = 0.5 * (y0 + yhp)
            else:
                y = yhp
        else:
            y = y0

        y = self.act(y)
        if self.dw_use_pw:
            y = self.pw(y)

        y = y.permute(0, 2, 3, 1).contiguous().view(B, N, C)
        return y if self.scale is None else self.scale * y


class GLM(nn.Module):
    """Global-Local Modeling on complementary DCT frequency bands."""

    def __init__(self, dim: int, dct_ratio: float = 0.25,
                 afno_num_blocks: int = 8, afno_sparsity_threshold: float = 0.01,
                 afno_hidden_size_factor: int = 1, dct_backend: str = "torch_dct",
                 act_layer=nn.GELU, **kwargs):
        super().__init__()
        self.dct_ratio = dct_ratio
        self.dct, self.idct = get_dct_transforms(dct_backend)
        self.acno = ACNO(
            hidden_size=dim, num_blocks=afno_num_blocks,
            sparsity_threshold=afno_sparsity_threshold,
            hidden_size_factor=afno_hidden_size_factor,
            use_residual=kwargs.get("afno_residual", False),
            init_scale=kwargs.get("afno_init_scale", 0.02),
            activation=kwargs.get("afno_activation", "relu"),
        )
        self.local = HighFrequencyBranch(
            dim=dim,
            dw_kernel_size=kwargs.get("dw_kernel_size", 3),
            dw_dilation=kwargs.get("dw_dilation", 1),
            dw_use_pw=kwargs.get("dw_use_pw", False),
            dw_use_highpass=kwargs.get("dw_use_highpass", False),
            dw_fusion=kwargs.get("dw_fusion", "add"),
            dw_scale_init=kwargs.get("dw_scale_init", 0.0),
            dw_use_scale=kwargs.get("dw_use_scale", False),
            highpass_kernel_size=kwargs.get("dw_highpass_kernel_size", 3),
            conv_bias=kwargs.get("conv_bias", True),
            act_layer=act_layer,
        )

    def forward(self, tokens: torch.Tensor, spatial_size: Tuple[int, int]) -> torch.Tensor:
        batch, num_tokens, channels = tokens.shape
        height, width = spatial_size
        dtype = tokens.dtype
        spatial = tokens.view(batch, height, width, channels)
        spatial = spatial.permute(0, 3, 1, 2).contiguous()
        spectrum = self.dct(spatial.float())
        kh = max(1, round(height * self.dct_ratio))
        kw = max(1, round(width * self.dct_ratio))

        # The high-frequency branch keeps the full DCT grid.
        y_high = spectrum.clone()
        y_high[:, :, :kh, :kw] = 0.0
        x_high = self.idct(y_high).to(dtype)
        x_high = x_high.permute(0, 2, 3, 1).contiguous().view(
            batch, num_tokens, channels)
        local_features = self.local(x_high, spatial_size)

        # ACNO sees only the crop. Restore the full grid before iDCT.
        y_low = self.acno(spectrum[:, :, :kh, :kw])
        y_low_full = torch.zeros_like(spectrum)
        y_low_full[:, :, :kh, :kw] = y_low
        x_low = self.idct(y_low_full).to(dtype)
        global_features = x_low.permute(
            0, 2, 3, 1).contiguous().view(batch, num_tokens, channels)
        return global_features + local_features


class MKGR(nn.Module):
    """Multi-Kernel Gated Refinement."""

    def __init__(self, dim: int, mlp_ratio: float = 2.0, hidden_dim: Optional[int] = None,
                 drop: float = 0.0, kernels: Sequence[int] = (1, 3, 5),
                 pre_kernel_size: int = 3, activation=nn.GELU, conv_bias: bool = True):
        super().__init__()
        hidden = int(hidden_dim) if hidden_dim is not None else int(
            dim * mlp_ratio)
        self.hidden = hidden
        self.kernels = list(kernels)

        self.project_in = nn.Conv2d(
            dim, 2 * hidden, kernel_size=1, bias=conv_bias)
        self.dw_u_pre = nn.Conv2d(hidden, hidden, kernel_size=pre_kernel_size,
                                  padding=pre_kernel_size // 2, groups=hidden, bias=conv_bias)

        num = len(self.kernels)
        base = hidden // num
        splits = [base] * num
        splits[-1] += hidden - base * num
        self.splits = splits

        self.dw_u = nn.ModuleList()
        for k, c in zip(self.kernels, self.splits):
            pad = k // 2
            self.dw_u.append(
                nn.Conv2d(c, c, kernel_size=k, stride=1,
                          padding=pad, groups=c, bias=conv_bias)
            )

        self.act = _activation(activation)()
        self.project_out = nn.Conv2d(
            hidden, dim, kernel_size=1, bias=conv_bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, spatial_size: Tuple[int, int]) -> torch.Tensor:
        H, W = spatial_size
        B, N, C = x.shape
        x = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()

        x = self.project_in(x)
        u, v = x.chunk(2, dim=1)
        u = self.dw_u_pre(u)

        us = torch.split(u, self.splits, dim=1)
        u = torch.cat([conv(ui) for ui, conv in zip(us, self.dw_u)], dim=1)

        y = self.act(u) * v
        y = self.project_out(y)
        y = self.drop(y)

        y = y.permute(0, 2, 3, 1).contiguous().view(B, N, C)
        return y


class GLDBlock(nn.Module):
    """GLM and MKGR residual updates with an optional block-tail convolution."""

    # BasicSR compares checkpoint keys before calling load_state_dict.
    _checkpoint_names = (
        ("glm.acno.", "freq_mixer."),
        ("glm.local.", "spatial_cnn."),
        ("mkgr.", "mlp."),
    )

    def __init__(self, dim: int, dct_ratio: float = 0.25,
                 afno_num_blocks: int = 8, afno_sparsity_threshold: float = 0.01,
                 afno_hidden_size_factor: int = 1, mlp_ratio: float = 2.0,
                 drop: float = 0.0, drop_path: float = 0.0,
                 dct_backend: str = "torch_dct", norm_layer=nn.LayerNorm,
                 act_layer=nn.GELU, tail_kernel_size: Optional[int] = None, **kwargs):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.glm = GLM(
            dim=dim, dct_ratio=dct_ratio, afno_num_blocks=afno_num_blocks,
            afno_sparsity_threshold=afno_sparsity_threshold,
            afno_hidden_size_factor=afno_hidden_size_factor,
            dct_backend=dct_backend, act_layer=act_layer, **kwargs,
        )
        self.norm2 = norm_layer(dim)
        self.mkgr = MKGR(
            dim=dim, mlp_ratio=mlp_ratio,
            hidden_dim=kwargs.get("ffn_hidden_dim"),
            drop=drop, kernels=kwargs.get("ffn_kernels", (1, 3, 5)),
            pre_kernel_size=kwargs.get("ffn_pre_kernel_size", 3),
            activation=kwargs.get("ffn_activation", "gelu"),
            conv_bias=kwargs.get("conv_bias", True),
        )
        self.drop_path1 = DropPath(
            drop_path) if drop_path > 0 else nn.Identity()
        self.drop_path2 = DropPath(
            drop_path) if drop_path > 0 else nn.Identity()
        self.tail_conv = None
        if tail_kernel_size is not None:
            self.tail_conv = nn.Conv2d(
                dim, dim, tail_kernel_size, padding=tail_kernel_size // 2,
                groups=dim, bias=kwargs.get("conv_bias", True),
            )
        self._register_state_dict_hook(self._save_checkpoint_names)

    @staticmethod
    def _rename_checkpoint_keys(state_dict, prefix, names):
        options = [(prefix + src, prefix + dst) for src, dst in names]
        for key in tuple(state_dict):
            for src, dst in options:
                if key.startswith(src):
                    state_dict[dst + key[len(src):]] = state_dict.pop(key)
                    break

    @staticmethod
    def _save_checkpoint_names(module, state_dict, prefix, local_metadata):
        module._rename_checkpoint_keys(
            state_dict, prefix, module._checkpoint_names)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        names = [(saved, attribute)
                 for attribute, saved in self._checkpoint_names]
        self._rename_checkpoint_keys(state_dict, prefix, names)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
        )

    def forward(self, x: torch.Tensor, spatial_size: Tuple[int, int]) -> torch.Tensor:
        shortcut = x
        x = x + self.drop_path1(self.glm(self.norm1(x), spatial_size))
        x = x + self.drop_path2(self.mkgr(self.norm2(x), spatial_size))
        if self.tail_conv is None:
            return x

        height, width = spatial_size
        features = rearrange(x, "b (h w) c -> b c h w",
                             h=height, w=width).contiguous()
        update = self.tail_conv(features)
        update = rearrange(update, "b c h w -> b (h w) c").contiguous()
        return shortcut + update


def _residual_conv(dim, connection, kernel, mid_kernel, reduction, slope, bias):
    if connection == '1conv':
        return nn.Conv2d(dim, dim, kernel, padding=kernel // 2, bias=bias)
    if connection == '3conv':
        hidden = dim // reduction
        return nn.Sequential(
            nn.Conv2d(dim, hidden, kernel, padding=kernel // 2, bias=bias),
            nn.LeakyReLU(slope, inplace=True),
            nn.Conv2d(hidden, hidden, mid_kernel,
                      padding=mid_kernel // 2, bias=bias),
            nn.LeakyReLU(slope, inplace=True),
            nn.Conv2d(hidden, dim, kernel, padding=kernel // 2, bias=bias),
        )
    raise ValueError(f"Unknown residual connection: {connection}")


class GLDResidualGroup(nn.Module):
    """Stack GLD Blocks and optionally apply the V1 group-level residual."""

    def __init__(self, dim: int, reso: int, depth: int, drop_paths,
                 mlp_ratio: float = 2.0, drop: float = 0.0,
                 norm_layer=nn.LayerNorm, act_layer=nn.GELU,
                 resi_connection: str = '1conv', residual_kernel_size: int = 3,
                 residual_mid_kernel_size: int = 1, residual_reduction: int = 4,
                 residual_negative_slope: float = 0.2, conv_bias: bool = True,
                 block_tail: bool = False, block_tail_kernel_size: int = 3, **kwargs):
        super().__init__()
        self.reso = reso
        self.x_size = (reso, reso)

        tail_kernel = block_tail_kernel_size if block_tail else None
        self.blocks = nn.ModuleList([
            GLDBlock(
                dim=dim, mlp_ratio=mlp_ratio, drop=drop,
                drop_path=drop_paths[i], norm_layer=norm_layer,
                act_layer=act_layer, conv_bias=conv_bias,
                tail_kernel_size=tail_kernel, **kwargs
            )
            for i in range(depth)
        ])

        self.conv = None
        if not block_tail:
            self.conv = _residual_conv(
                dim, resi_connection, residual_kernel_size, residual_mid_kernel_size,
                residual_reduction, residual_negative_slope, conv_bias,
            )

    def forward(self, x: torch.Tensor, x_size: Tuple[int, int]) -> torch.Tensor:
        H, W = x_size
        res = x
        for blk in self.blocks:
            x = blk(x, spatial_size=x_size)
        if self.conv is None:
            return x
        feat = rearrange(x, "b (h w) c -> b c h w", h=H, w=W).contiguous()
        feat = self.conv(feat)
        feat = rearrange(feat, "b c h w -> b (h w) c").contiguous()
        return res + feat


class UpsampleOneStep(nn.Sequential):
    def __init__(self, scale: int, num_feat: int, num_out_ch: int, input_resolution=None,
                 kernel_size: int = 3, conv_bias: bool = True):
        m = [
            nn.Conv2d(num_feat, (scale**2) * num_out_ch, kernel_size,
                      padding=kernel_size // 2, bias=conv_bias),
            nn.PixelShuffle(scale)
        ]
        super().__init__(*m)


@ARCH_REGISTRY.register()
class GLDNet(nn.Module):
    """Use the paper layout by default and explicit YAML options for V1."""

    def __init__(self, img_size: int = 64, in_chans: int = 3, embed_dim: int = 60,
                 depth=(18,), mlp_ratio: float = 1.0, drop_rate: float = 0.0,
                 drop_path_rate: float = 0.0, act_layer=nn.Identity,
                 norm_layer=nn.LayerNorm, upscale: int = 4, img_range: float = 1.0,
                 resi_connection: str = '3conv', upsampler: str = 'pixelshuffledirect',
                 rgb_mean: Sequence[float] = (0.4488, 0.4371, 0.4040),
                 shallow_kernel_size: int = 3, upsample_kernel_size: int = 3,
                 residual_kernel_size: int = 3, residual_mid_kernel_size: int = 1,
                 residual_reduction: int = 4, residual_negative_slope: float = 0.2,
                 conv_bias: bool = True, norm_eps: Optional[float] = None,
                 norm_affine: Optional[bool] = None, linear_init_std: float = 0.02,
                 conv_init_mode: str = 'fan_out', conv_init_nonlinearity: str = 'relu',
                 dct_backend: str = "torch_dct", block_tail: bool = False,
                 block_tail_kernel_size: int = 3, afno_num_blocks: int = 5,
                 input_normalization: str = "zscore", zscore_eps: float = 1e-6,
                 body_layernorm: bool = False, body_bottleneck: bool = False, **kwargs):
        super().__init__()

        if input_normalization not in ("zscore", "fixed_mean"):
            raise ValueError(
                "input_normalization must be zscore or fixed_mean")
        self.input_normalization = input_normalization
        self.zscore_eps = zscore_eps

        if not isinstance(block_tail, bool):
            raise TypeError("block_tail must be true or false")
        if block_tail:
            if block_tail_kernel_size < 1 or block_tail_kernel_size % 2 == 0:
                raise ValueError(
                    "block_tail_kernel_size must be a positive odd number")

        self.img_size = img_size
        self.embed_dim = embed_dim
        self.upscale = upscale
        self.img_range = img_range
        self.upsampler = upsampler

        if in_chans == 3:
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)

        norm_options = {"eps": norm_eps, "elementwise_affine": norm_affine}
        norm_layer = partial(norm_layer, **{key: value for key, value in norm_options.items()
                                            if value is not None})
        self.linear_init_std = linear_init_std
        self.conv_init_mode = conv_init_mode
        self.conv_init_nonlinearity = conv_init_nonlinearity
        self.conv_first = nn.Conv2d(in_chans, embed_dim, shallow_kernel_size,
                                    padding=shallow_kernel_size // 2, bias=conv_bias)
        self.before_RG = nn.Sequential(
            EinopsRearrange('b c h w -> b (h w) c'),
            norm_layer(embed_dim) if body_layernorm else nn.Identity()
        )

        depths = list(depth) if isinstance(
            depth, (list, tuple)) else [int(depth)]
        total_blocks = sum(depths)
        dpr = [x.item() for x in torch.linspace(
            0, drop_path_rate, total_blocks)]

        self.layers = nn.ModuleList()
        cur = 0
        for d in depths:
            group = GLDResidualGroup(
                dim=embed_dim, reso=img_size, depth=d,
                drop_paths=dpr[cur:cur + d], mlp_ratio=mlp_ratio,
                drop=drop_rate, norm_layer=norm_layer, act_layer=act_layer,
                resi_connection=resi_connection, residual_kernel_size=residual_kernel_size,
                residual_mid_kernel_size=residual_mid_kernel_size, residual_reduction=residual_reduction,
                residual_negative_slope=residual_negative_slope, conv_bias=conv_bias,
                dct_backend=dct_backend, block_tail=block_tail,
                block_tail_kernel_size=block_tail_kernel_size,
                afno_num_blocks=afno_num_blocks, **kwargs
            )
            self.layers.append(group)
            cur += d

        self.norm = norm_layer(embed_dim) if body_layernorm else nn.Identity()
        self.conv_after_body = nn.Identity()
        if body_bottleneck:
            self.conv_after_body = _residual_conv(
                embed_dim, resi_connection, residual_kernel_size, residual_mid_kernel_size,
                residual_reduction, residual_negative_slope, conv_bias,
            )

        if self.upsampler == 'pixelshuffledirect':
            self.upsample = UpsampleOneStep(
                scale=upscale, num_feat=embed_dim, num_out_ch=in_chans,
                input_resolution=(
                    img_size, img_size), kernel_size=upsample_kernel_size, conv_bias=conv_bias
            )
        else:
            raise ValueError(f'Unknown upsampler: {self.upsampler}')

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=self.linear_init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d, nn.GroupNorm, nn.InstanceNorm2d)):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(
                m.weight, mode=self.conv_init_mode, nonlinearity=self.conv_init_nonlinearity)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward_features(self, x):
        B, C, H, W = x.shape
        x_tokens = self.before_RG(x)
        x_size = (H, W)

        for layer in self.layers:
            x_tokens = layer(x_tokens, x_size)

        x_tokens = self.norm(x_tokens)
        feat_lr = rearrange(x_tokens, 'b (h w) c -> b c h w',
                            h=H, w=W).contiguous()
        return feat_lr

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_normalization == "zscore":
            variance, mean = torch.var_mean(
                x.float(), dim=(-2, -1), unbiased=False, keepdim=True)
            std = (variance + self.zscore_eps).sqrt()
            x_norm = ((x.float() - mean) / std).to(x.dtype)
        else:
            self.mean = self.mean.type_as(x)
            x_norm = (x - self.mean) * self.img_range

        feat0 = self.conv_first(x_norm)
        body = self.forward_features(feat0)
        feat_lr = self.conv_after_body(body) + feat0

        res_hr = self.upsample(feat_lr)
        if self.input_normalization == "zscore":
            return (res_hr * std + mean).to(res_hr.dtype)
        return res_hr / self.img_range + self.mean
