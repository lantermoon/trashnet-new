import torch
import torch.nn as nn
import torch.nn.functional as F


class AlexNetBN(nn.Module):
    """AlexNet-style model with Batch Normalization (original improved version)"""

    def __init__(self, num_classes=6, num_channels=3, scale=1.0):
        super(AlexNetBN, self).__init__()

        self.features = nn.Sequential(
            # Conv1 + BN + ReLU + Pool
            nn.Conv2d(num_channels, int(96 * scale), kernel_size=11, stride=4, padding=2),
            nn.BatchNorm2d(int(96 * scale)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # Conv2 + BN + ReLU + Pool
            nn.Conv2d(int(96 * scale), int(256 * scale), kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(int(256 * scale)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # Conv3 + BN + ReLU
            nn.Conv2d(int(256 * scale), int(384 * scale), kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(int(384 * scale)),
            nn.ReLU(inplace=True),

            # Conv4 + BN + ReLU
            nn.Conv2d(int(384 * scale), int(384 * scale), kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(int(384 * scale)),
            nn.ReLU(inplace=True),

            # Conv5 + BN + ReLU + Pool
            nn.Conv2d(int(384 * scale), int(256 * scale), kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(int(256 * scale)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(int(256 * scale) * 7 * 7, int(4096 * scale)),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(int(4096 * scale), int(4096 * scale)),
            nn.ReLU(inplace=True),
            nn.Linear(int(4096 * scale), num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class ResidualBlock(nn.Module):
    """Residual block with Batch Normalization"""

    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ImprovedResNet(nn.Module):
    """Improved ResNet-style model with Batch Normalization and Global Average Pooling"""

    def __init__(self, num_classes=6, num_channels=3, scale=1.0):
        super(ImprovedResNet, self).__init__()

        # Initial conv layer
        self.conv1 = nn.Conv2d(num_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Residual stages
        self.layer1 = self._make_layer(64, int(128 * scale), 2, stride=1)
        self.layer2 = self._make_layer(int(128 * scale), int(256 * scale), 2, stride=2)
        self.layer3 = self._make_layer(int(256 * scale), int(512 * scale), 2, stride=2)

        # Global Average Pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(int(512 * scale), num_classes)

    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def get_model(model_type='original', num_classes=6, num_channels=3, scale=1.0):
    """Factory function to get model by type"""
    if model_type == 'improved':
        return ImprovedResNet(num_classes, num_channels, scale)
    else:
        return AlexNetBN(num_classes, num_channels, scale)
