import torch
import torch.nn as nn
import torchvision.models as models


class EfficientNetClassifier(nn.Module):
    def __init__(self, num_classes: int = 6, hidden_dim: int = 256):
        super().__init__()
        backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        feat_dim = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
        self.encoder = backbone

        self.temporal = nn.GRU(
            input_size=feat_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C, H, W)
        b, t, c, h, w = x.shape
        feats = self.encoder(x.view(b * t, c, h, w))  # (B * T, 1280)
        seq = feats.view(b, t, -1)  # (B, T, 1280)

        out, _ = self.temporal(seq)  # (B, T, 2 * hidden_dim)
        clip_feat = out.mean(dim=1)  # (B, 2 * hidden_dim)
        return self.head(clip_feat)  # (B, num_classes)
