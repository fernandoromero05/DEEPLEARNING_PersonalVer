import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallCNNRegressor(nn.Module):
    """
    A small CNN trained from scratch for regression.
    Outputs 1 scalar (biomass) for a single (image, target_name) row.
    """

    def __init__(self, in_channels: int = 3, extra_features: int = 5):
        super().__init__()

        # Image backbone (tiny but decent)
        self.conv1 = nn.Conv2d(in_channels, 32, 5, stride=2, padding=2)
        self.conv2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(128, 256, 3, stride=2, padding=1)

        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # We also feed a small embedding for target_name + optional numeric features
        # target_name one-hot has 5 dims (Dry_Green_g, Dry_Dead_g, ...)
        self.head = nn.Sequential(
            nn.Linear(256 + extra_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x_img: torch.Tensor, x_feat: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x_img)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool(x).squeeze(-1).squeeze(-1)  # (B,256)
        x = torch.cat([x, x_feat], dim=1)
        y = self.head(x).squeeze(1)               # (B,)
        return y
