import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class CustomCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        def block(in_channels, out_channels):
            return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                                 nn.BatchNorm2d(out_channels), nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class ResNet18Linear(nn.Module):
    def __init__(self, num_classes=10, pretrained=True):
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        for param in self.backbone.parameters():
            param.requires_grad = False

        self.classifier = nn.Linear(in_features, num_classes)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        return self.classifier(self.backbone(x))


class ResNet18Partial(ResNet18Linear):
    def __init__(self, num_classes=10, pretrained=True):
        super().__init__(num_classes, pretrained)
        for param in self.backbone.layer4.parameters():
            param.requires_grad = True

    def train(self, mode=True):
        super().train(mode)
        self.backbone.layer4.train(mode)
        return self


class ResNet18Full(ResNet18Linear):
    def __init__(self, num_classes=10, pretrained=True):
        super().__init__(num_classes, pretrained)
        for param in self.backbone.parameters():
            param.requires_grad = True

    def train(self, mode=True):
        return nn.Module.train(self, mode)
