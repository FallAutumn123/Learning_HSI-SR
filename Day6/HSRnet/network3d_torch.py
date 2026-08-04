import torch
import torch.nn as nn


class SRCNN3D(nn.Module):
    def __init__(self, in_channels: int = 1):
        super(SRCNN3D, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=(7, 9, 9), padding=(3, 4, 4))
        self.conv2 = nn.Conv3d(64, 32, kernel_size=1, padding=0)
        self.conv3 = nn.Conv3d(32, 9, kernel_size=1, padding=0)
        self.conv4 = nn.Conv3d(9, 1, kernel_size=(3, 5, 5), padding=(1, 2, 2))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.conv4(x)
        return x
