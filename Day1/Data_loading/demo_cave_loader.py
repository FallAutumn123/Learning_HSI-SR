from pathlib import Path

from cave_dataset import CAVEFusionDataset
from hsi_preprocess import JointCompose, MinMaxNormalize, RandomAugment8


def main() -> None:
    root = Path(__file__).resolve().parents[2] / "Dataset" / "CAVEdata"
    transform = JointCompose(
        [
            RandomAugment8(keys=["hsi_hr", "rgb", "hsi_lr"]),
            MinMaxNormalize(keys=["hsi_hr", "rgb", "hsi_lr"], per_channel=False),
        ]
    )
    ds = CAVEFusionDataset(str(root), transform=transform, as_tensor=False)
    sample = ds[0]
    for k in ["name", "hsi_hr", "rgb", "hsi_lr"]:
        v = sample[k]
        if k == "name":
            print(k, v)
        else:
            print(k, v.shape, v.dtype, float(v.min()), float(v.max()))


if __name__ == "__main__":
    main()
