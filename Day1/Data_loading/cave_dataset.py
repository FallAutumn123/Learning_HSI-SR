from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import scipy.io as sio

try:
    import torch
    from torch.utils.data import Dataset
except Exception:
    torch = None
    Dataset = object

try:
    from .hsi_preprocess import as_float32, hwc_to_chw
except Exception:
    from hsi_preprocess import as_float32, hwc_to_chw


def _load_mat_array(path: Path, key: Optional[str] = None) -> np.ndarray:
    data = sio.loadmat(str(path))
    keys = [k for k in data.keys() if not k.startswith("__")]
    if key is None:
        if len(keys) != 1:
            raise ValueError(f"Ambiguous mat keys in {path}: {keys}")
        key = keys[0]
    if key not in data:
        raise KeyError(f"Key '{key}' not found in {path}. Available: {keys}")
    arr = np.asarray(data[key])
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array in {path} key={key}, got shape {arr.shape}")
    return arr


def _to_tensor_chw(x: np.ndarray) -> "torch.Tensor":
    if torch is None:
        raise RuntimeError("torch is required for tensor output")
    t = torch.from_numpy(as_float32(x))
    if t.ndim != 3:
        raise ValueError(f"Expected 3D array, got {tuple(t.shape)}")
    t = hwc_to_chw(t)
    return t.contiguous()


@dataclass(frozen=True)
class CAVEKeys:
    hsi_hr: str = "msi"
    rgb: str = "RGB"
    hsi_lr: str = "Zmsi"


class CAVEFusionDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        *,
        scenes: Optional[Sequence[str]] = None,
        keys: CAVEKeys = CAVEKeys(),
        transform: Optional[Callable[[MutableMapping[str, Any]], MutableMapping[str, Any]]] = None,
        as_tensor: bool = True,
    ):
        self.root_dir = Path(root_dir)
        self.x_dir = self.root_dir / "X"
        self.y_dir = self.root_dir / "Y"
        self.z_dir = self.root_dir / "Z"
        self.keys = keys
        self.transform = transform
        self.as_tensor = as_tensor

        if not self.x_dir.exists() or not self.y_dir.exists() or not self.z_dir.exists():
            raise FileNotFoundError(f"Expected X/Y/Z folders under {self.root_dir}")

        if scenes is None:
            x_files = sorted([p.name for p in self.x_dir.glob("*_ms.mat")])
            y_files = sorted([p.name for p in self.y_dir.glob("*_ms.mat")])
            z_files = sorted([p.name for p in self.z_dir.glob("*_ms.mat")])
            common = sorted(set(x_files) & set(y_files) & set(z_files))
            self.scenes = common
        else:
            self.scenes = list(scenes)

        if len(self.scenes) == 0:
            raise ValueError(f"No matched .mat scenes found under {self.root_dir}")

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, index: int) -> MutableMapping[str, Any]:
        name = self.scenes[index]
        x_path = self.x_dir / name
        y_path = self.y_dir / name
        z_path = self.z_dir / name

        hsi_hr = _load_mat_array(x_path, key=self.keys.hsi_hr)
        rgb = _load_mat_array(y_path, key=self.keys.rgb)
        hsi_lr = _load_mat_array(z_path, key=self.keys.hsi_lr)

        sample: Dict[str, Any] = {
            "name": name,
            "hsi_hr": as_float32(hsi_hr),
            "rgb": as_float32(rgb),
            "hsi_lr": as_float32(hsi_lr),
        }

        if self.transform is not None:
            sample = dict(self.transform(sample))

        if self.as_tensor:
            sample["hsi_hr"] = _to_tensor_chw(np.asarray(sample["hsi_hr"]))
            sample["rgb"] = _to_tensor_chw(np.asarray(sample["rgb"]))
            sample["hsi_lr"] = _to_tensor_chw(np.asarray(sample["hsi_lr"]))

        return sample


def build_default_cave_transform(
    *,
    crop_size: Optional[int] = None,
    normalize_per_channel: bool = False,
    to_tensor: bool = True,
    seed: Optional[int] = None,
) -> Callable[[MutableMapping[str, Any]], MutableMapping[str, Any]]:
    from .hsi_preprocess import JointCompose, MinMaxNormalize, RandomAugment8, RandomCrop, ToTensorCHW

    crop_keys = ["hsi_hr", "rgb"]
    aug_norm_keys = ["hsi_hr", "rgb", "hsi_lr"]
    tfs: List[Callable[[MutableMapping[str, Any]], MutableMapping[str, Any]]] = []
    if crop_size is not None:
        tfs.append(RandomCrop(crop_size=crop_size, keys=crop_keys, seed=seed))
    tfs.append(RandomAugment8(keys=aug_norm_keys, seed=seed))
    tfs.append(MinMaxNormalize(per_channel=normalize_per_channel, keys=aug_norm_keys))
    if to_tensor:
        tfs.append(ToTensorCHW(keys=aug_norm_keys))
    return JointCompose(tfs)
