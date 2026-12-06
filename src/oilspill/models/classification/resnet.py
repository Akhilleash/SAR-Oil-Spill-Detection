"""ResNet-50 for oil vs. no-oil patch classification (transfer learning).

The network is torchvision's ResNet-50. With ``pretrained=True`` it starts
from ImageNet weights (``IMAGENET1K_V2``, downloaded by torchvision on first
use); the final 1000-class layer is replaced by a new 2-class layer.
"""

from __future__ import annotations

PRETRAINED_WEIGHTS = "IMAGENET1K_V2"


def build_resnet50(num_classes: int = 2, pretrained: bool = True):
    import torch.nn as nn
    from torchvision.models import ResNet50_Weights, resnet50

    weights = ResNet50_Weights[PRETRAINED_WEIGHTS] if pretrained else None
    model = resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)  # new head, random init
    return model
