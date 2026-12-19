"""DCT backends with the same unnormalized DCT-II convention."""

from functools import partial
import math

import torch


def _dct_1d_last(x: torch.Tensor) -> torch.Tensor:
    N = x.shape[-1]
    v = torch.cat([x, x.flip([-1])], dim=-1)
    V = torch.fft.fft(v, dim=-1)
    k = torch.arange(N, device=x.device, dtype=torch.float32)
    factor = torch.exp(-1j * math.pi * k / (2 * N))
    Z = (V[..., :N] * factor).real
    return Z


def _idct_1d_last(Z: torch.Tensor) -> torch.Tensor:
    N = Z.shape[-1]
    k = torch.arange(N, device=Z.device, dtype=torch.float32)
    factor = torch.exp(1j * math.pi * k / (2 * N))
    V_first = Z * factor

    V_full = torch.zeros(Z.shape[:-1] + (2 * N,),
                         device=Z.device, dtype=torch.complex64)
    V_full[..., :N] = V_first.to(torch.complex64)
    V_full[..., N] = 0.0 + 0.0j
    V_full[..., N + 1:] = torch.conj(V_full[..., 1:N].flip([-1]))

    v = torch.fft.ifft(V_full, dim=-1).real
    x = v[..., :N]
    return x


def dct_1d(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    if dim < 0:
        dim = x.dim() + dim
    transposed = (dim != x.dim() - 1)
    if transposed:
        x = x.transpose(dim, -1)
    dtype = x.dtype
    Z = _dct_1d_last(x.float()).to(dtype)
    if transposed:
        Z = Z.transpose(dim, -1)
    return Z


def idct_1d(Z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    if dim < 0:
        dim = Z.dim() + dim
    transposed = (dim != Z.dim() - 1)
    if transposed:
        Z = Z.transpose(dim, -1)
    dtype = Z.dtype
    x = _idct_1d_last(Z.float()).to(dtype)
    if transposed:
        x = x.transpose(dim, -1)
    return x


def dct2(x: torch.Tensor) -> torch.Tensor:
    Z = dct_1d(x, dim=-1)
    Z = dct_1d(Z, dim=-2)
    return Z


def idct2(Z: torch.Tensor) -> torch.Tensor:
    x = idct_1d(Z, dim=-2)
    x = idct_1d(x, dim=-1)
    return x


def get_dct_transforms(backend: str):
    """Return the forward and inverse transforms for one backend."""
    if backend == "custom":
        return dct2, idct2
    if backend == "torch_dct":
        try:
            from torch_dct import dct_2d, idct_2d
        except ModuleNotFoundError as error:
            if error.name != "torch_dct":
                raise
            raise ImportError(
                "The torch_dct backend requires torch-dct. "
                "Install torch-dct or set network_g.dct_backend to custom."
            ) from error
        return partial(dct_2d, norm=None), partial(idct_2d, norm=None)
    raise ValueError(f"Unknown dct_backend {backend!r}. Use custom or torch_dct.")
