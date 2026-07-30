from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch
except Exception:
    torch = None


ArrayLike = Union[np.ndarray, "torch.Tensor"]


def _is_torch_tensor(x: Any) -> bool:
    if torch is None:
        return False
    return isinstance(x, torch.Tensor)


def as_float32(x: ArrayLike) -> ArrayLike:
    if _is_torch_tensor(x):
        return x.float()
    return np.asarray(x, dtype=np.float32)


def hwc_to_chw(x: ArrayLike) -> ArrayLike:
    if x.ndim != 3:
        raise ValueError(f"Expected 3D array HWC, got shape {tuple(x.shape)}")
    if _is_torch_tensor(x):
        return x.permute(2, 0, 1)
    return np.transpose(x, (2, 0, 1))


def chw_to_hwc(x: ArrayLike) -> ArrayLike:
    if x.ndim != 3:
        raise ValueError(f"Expected 3D array CHW, got shape {tuple(x.shape)}")
    if _is_torch_tensor(x):
        return x.permute(1, 2, 0)
    return np.transpose(x, (1, 2, 0))


def minmax_normalize(
    x: ArrayLike,
    *,
    data_range: Tuple[float, float] = (0.0, 1.0),
    per_channel: bool = False,
    eps: float = 1e-12,
) -> ArrayLike:
    x = as_float32(x)
    lo, hi = float(data_range[0]), float(data_range[1])
    if hi <= lo:
        raise ValueError("data_range must satisfy hi > lo")

    if per_channel:
        if x.ndim != 3:
            raise ValueError(f"per_channel expects 3D array, got shape {tuple(x.shape)}")
        if _is_torch_tensor(x):
            c = x.shape[0] if x.shape[0] <= 64 else x.shape[-1]
            if x.shape[0] == c:
                dims = (1, 2)
                x_min = x.amin(dim=dims, keepdim=True)
                x_max = x.amax(dim=dims, keepdim=True)
            else:
                dims = (0, 1)
                x_min = x.amin(dim=dims, keepdim=True)
                x_max = x.amax(dim=dims, keepdim=True)
        else:
            if x.shape[0] <= 64:
                x_min = x.min(axis=(1, 2), keepdims=True)
                x_max = x.max(axis=(1, 2), keepdims=True)
            else:
                x_min = x.min(axis=(0, 1), keepdims=True)
                x_max = x.max(axis=(0, 1), keepdims=True)
    else:
        if _is_torch_tensor(x):
            x_min = x.amin()
            x_max = x.amax()
        else:
            x_min = float(np.min(x))
            x_max = float(np.max(x))

    denom = (x_max - x_min) + eps
    y = (x - x_min) / denom
    y = y * (hi - lo) + lo
    return y


def _np_aug_8(x: np.ndarray, mode: int) -> np.ndarray:
    if mode == 0:
        return x
    if mode == 1:
        return np.flipud(x)
    if mode == 2:
        return np.rot90(x)
    if mode == 3:
        return np.flipud(np.rot90(x))
    if mode == 4:
        return np.rot90(x, k=2)
    if mode == 5:
        return np.flipud(np.rot90(x, k=2))
    if mode == 6:
        return np.rot90(x, k=3)
    if mode == 7:
        return np.flipud(np.rot90(x, k=3))
    raise ValueError("mode must be in [0, 7]")


def _torch_aug_8(x: "torch.Tensor", mode: int) -> "torch.Tensor":
    if mode == 0:
        return x
    if mode == 1:
        return torch.flip(x, dims=[-2])
    if mode == 2:
        return torch.rot90(x, k=1, dims=[-2, -1])
    if mode == 3:
        return torch.flip(torch.rot90(x, k=1, dims=[-2, -1]), dims=[-2])
    if mode == 4:
        return torch.rot90(x, k=2, dims=[-2, -1])
    if mode == 5:
        return torch.flip(torch.rot90(x, k=2, dims=[-2, -1]), dims=[-2])
    if mode == 6:
        return torch.rot90(x, k=3, dims=[-2, -1])
    if mode == 7:
        return torch.flip(torch.rot90(x, k=3, dims=[-2, -1]), dims=[-2])
    raise ValueError("mode must be in [0, 7]")


def data_augmentation_8(x: ArrayLike, mode: int) -> ArrayLike:
    if _is_torch_tensor(x):
        return _torch_aug_8(x, mode)
    return _np_aug_8(np.asarray(x), mode)


def _crop_single(x: ArrayLike, top: int, left: int, height: int, width: int) -> ArrayLike:
    if x.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape {tuple(x.shape)}")
    if _is_torch_tensor(x):
        if x.shape[0] <= 64:
            return x[:, top : top + height, left : left + width]
        return x[top : top + height, left : left + width, :]
    return x[top : top + height, left : left + width, :]


def random_crop(
    *arrays: ArrayLike,
    crop_size: Union[int, Tuple[int, int]],
    rng: Optional[np.random.Generator] = None,
) -> Tuple[ArrayLike, ...]:
    if len(arrays) == 0:
        raise ValueError("At least one array is required")

    if isinstance(crop_size, int):
        crop_h, crop_w = crop_size, crop_size
    else:
        crop_h, crop_w = int(crop_size[0]), int(crop_size[1])

    ref = arrays[0]
    if ref.ndim != 3:
        raise ValueError(f"Expected 3D arrays, got shape {tuple(ref.shape)}")

    if _is_torch_tensor(ref):
        if ref.shape[0] <= 64:
            h, w = int(ref.shape[1]), int(ref.shape[2])
        else:
            h, w = int(ref.shape[0]), int(ref.shape[1])
    else:
        h, w = int(ref.shape[0]), int(ref.shape[1])

    if crop_h > h or crop_w > w:
        raise ValueError(f"crop_size {(crop_h, crop_w)} exceeds input {(h, w)}")

    rng = rng or np.random.default_rng()
    top = int(rng.integers(0, h - crop_h + 1))
    left = int(rng.integers(0, w - crop_w + 1))

    out = tuple(_crop_single(x, top, left, crop_h, crop_w) for x in arrays)
    return out


class Compose:
    def __init__(self, transforms: Sequence[Callable[[ArrayLike], ArrayLike]]):
        self.transforms = list(transforms)

    def __call__(self, x: ArrayLike) -> ArrayLike:
        for t in self.transforms:
            x = t(x)
        return x


class JointCompose:
    def __init__(self, transforms: Sequence[Callable[[MutableMapping[str, Any]], MutableMapping[str, Any]]]):
        self.transforms = list(transforms)

    def __call__(self, sample: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
        for t in self.transforms:
            sample = t(sample)
        return sample


@dataclass
class MinMaxNormalize:
    data_range: Tuple[float, float] = (0.0, 1.0)
    per_channel: bool = False
    keys: Optional[Sequence[str]] = None

    def __call__(self, x: Any) -> Any:
        if isinstance(x, Mapping):
            keys = self.keys or [k for k in x.keys() if isinstance(x[k], (np.ndarray,)) or _is_torch_tensor(x[k])]
            out = dict(x)
            for k in keys:
                out[k] = minmax_normalize(out[k], data_range=self.data_range, per_channel=self.per_channel)
            return out
        return minmax_normalize(x, data_range=self.data_range, per_channel=self.per_channel)


@dataclass
class RandomCrop:
    crop_size: Union[int, Tuple[int, int]]
    keys: Sequence[str]
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def __call__(self, sample: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
        arrays = [sample[k] for k in self.keys]
        cropped = random_crop(*arrays, crop_size=self.crop_size, rng=self.rng)
        out = dict(sample)
        for k, v in zip(self.keys, cropped):
            out[k] = v
        return out


@dataclass
class RandomAugment8:
    keys: Sequence[str]
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def __call__(self, sample: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
        mode = int(self.rng.integers(0, 8))
        out = dict(sample)
        for k in self.keys:
            out[k] = data_augmentation_8(out[k], mode)
        return out


@dataclass
class ToTensorCHW:
    keys: Sequence[str]

    def __call__(self, sample: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
        if torch is None:
            raise RuntimeError("torch is required for ToTensorCHW")
        out = dict(sample)
        for k in self.keys:
            x = as_float32(out[k])
            if isinstance(x, np.ndarray):
                x = torch.from_numpy(x)
            if x.ndim != 3:
                raise ValueError(f"Expected 3D array for key={k}, got shape {tuple(x.shape)}")
            if x.shape[0] > 64:
                x = hwc_to_chw(x)
            out[k] = x.contiguous()
        return out

