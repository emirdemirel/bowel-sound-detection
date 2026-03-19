"""
Model architectures for bowel sound classification.

Implements four models as described in Mansour et al. (2026):
  - ResNet50  (ImageNet-pretrained, adapted for single-channel spectrograms)
  - VGG16     (ImageNet-pretrained, adapted for single-channel spectrograms)
  - AlexNet   (ImageNet-pretrained, adapted for single-channel spectrograms)
  - CNN-LSTM  (custom architecture: 2D-CNN feature extractor + LSTM temporal model)

All pretrained models average their first-layer RGB weights into a single channel
so they can accept 1-channel spectrogram input directly.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class CNN_LSTM(nn.Module):
    """
    Custom CNN-LSTM for spectrogram-based audio classification.

    Architecture:
        Conv2d(1->16) -> ReLU -> MaxPool ->
        Conv2d(16->32) -> ReLU -> MaxPool ->
        AdaptiveAvgPool2d -> LSTM(2 layers, 128 hidden) -> FC
    """

    def __init__(self, hidden_size=128, num_layers=2, num_classes=5):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.AdaptiveAvgPool2d((16, 50)),
        )
        self.lstm = nn.LSTM(
            input_size=32 * 16,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.cnn(x)
        batch, channels, height, width = x.shape
        x = x.view(batch, width, channels * height)  # (B, T, features)
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])


def _adapt_first_conv(layer, out_channels, **conv_kwargs):
    """Replace an RGB conv layer with a single-channel version, averaging weights."""
    new_conv = nn.Conv2d(1, out_channels, **conv_kwargs)
    with torch.no_grad():
        new_conv.weight = nn.Parameter(layer.weight.mean(dim=1, keepdim=True))
        if layer.bias is not None:
            new_conv.bias = nn.Parameter(layer.bias.clone())
    return new_conv


def create_model(model_type, num_classes=5):
    """
    Factory function to create a classification model.

    Args:
        model_type: One of "resnet", "vgg", "alexnet", "cnn-lstm".
        num_classes: Number of output classes (default 5: SB, MB, CRS, HS, NONE).

    Returns:
        nn.Module ready for training.
    """
    mt = model_type.lower()

    if mt == "resnet":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.conv1 = _adapt_first_conv(
            model.conv1, 64, kernel_size=7, stride=2, padding=3, bias=False,
        )
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif mt == "vgg":
        model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        model.features[0] = _adapt_first_conv(
            model.features[0], 64, kernel_size=3, stride=1, padding=1,
        )
        model.classifier[6] = nn.Linear(4096, num_classes)

    elif mt == "alexnet":
        model = models.alexnet(weights=models.AlexNet_Weights.DEFAULT)
        model.features[0] = _adapt_first_conv(
            model.features[0], 64, kernel_size=11, stride=4, padding=2,
        )
        model.classifier[6] = nn.Linear(4096, num_classes)

    elif mt == "cnn-lstm":
        model = CNN_LSTM(num_classes=num_classes)

    else:
        raise ValueError(
            f"Unknown model_type '{model_type}'. "
            "Choose from: resnet, vgg, alexnet, cnn-lstm"
        )

    return model
