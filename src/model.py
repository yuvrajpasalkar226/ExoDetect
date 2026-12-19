import torch
import torch.nn as nn


class ResBlock1D(nn.Module):
    """A 1D Residual Block with two convolutions and a skip connection."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5, stride: int = 1, dropout: float = 0.25):
        super().__init__()
        padding = kernel_size // 2

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=1, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        return self.relu(out)


class ExoDetectNet(nn.Module):
    """
    Multimodal 1D ResNet + Physics MLP for Exoplanet Transit Classification.
    - Global branch processes the full folded orbit (201 points).
    - Local branch processes the zoomed-in transit dip (61 points).
    - Physics branch processes 4 physical transit features (period, duration, depth, duty cycle).
    - Outputs a raw logit per sample (use sigmoid for probability).
    """

    def __init__(self, dropout: float = 0.25, num_phys_features: int = 4):
        super().__init__()

        # Branch 1: Global View (input shape: [batch, 1, 201])
        self.global_branch = nn.Sequential(
            nn.Conv1d(1, 128, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            ResBlock1D(128, 256, kernel_size=5, stride=2, dropout=dropout),
            ResBlock1D(256, 256, kernel_size=5, stride=1, dropout=dropout),
            ResBlock1D(256, 512, kernel_size=5, stride=2, dropout=dropout),
            ResBlock1D(512, 512, kernel_size=5, stride=1, dropout=dropout),
            ResBlock1D(512, 768, kernel_size=5, stride=2, dropout=dropout),
            ResBlock1D(768, 768, kernel_size=5, stride=1, dropout=dropout),
            nn.AdaptiveAvgPool1d(1),
        )

        # Branch 2: Local View (input shape: [batch, 1, 61])
        self.local_branch = nn.Sequential(
            nn.Conv1d(1, 128, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            ResBlock1D(128, 256, kernel_size=5, stride=2, dropout=dropout),
            ResBlock1D(256, 256, kernel_size=5, stride=1, dropout=dropout),
            ResBlock1D(256, 512, kernel_size=5, stride=2, dropout=dropout),
            ResBlock1D(512, 512, kernel_size=5, stride=1, dropout=dropout),
            nn.AdaptiveAvgPool1d(1),
        )

        # Branch 3: Physical Transit Parameters (input shape: [batch, 4])
        self.physics_branch = nn.Sequential(
            nn.Linear(num_phys_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )

        # Fusion Classifier Head (768 + 512 + 128 = 1408 combined features)
        self.classifier = nn.Sequential(
            nn.Linear(768 + 512 + 128, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize all weights randomly from scratch (Kaiming He initialization)."""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(
        self,
        global_view: torch.Tensor,
        local_view: torch.Tensor,
        phys_feats: torch.Tensor,
    ) -> torch.Tensor:
        g_feat = self.global_branch(global_view).squeeze(-1)  # [batch, 768]
        l_feat = self.local_branch(local_view).squeeze(-1)    # [batch, 512]
        p_feat = self.physics_branch(phys_feats)              # [batch, 128]
        combined = torch.cat([g_feat, l_feat, p_feat], dim=1) # [batch, 1408]
        logits = self.classifier(combined).squeeze(-1)        # [batch]
        return logits


def count_parameters(model: nn.Module) -> int:
    """Return the exact number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ExoDetectNet().to(device)

    total_params = count_parameters(model)
    print(f"Device               : {device}")
    print(f"Trainable Parameters : {total_params:,} ({total_params / 1e6:.2f}M)")

    dummy_global = torch.randn(8, 1, 201, device=device)
    dummy_local = torch.randn(8, 1, 61, device=device)
    dummy_phys = torch.randn(8, 4, device=device)
    output = model(dummy_global, dummy_local, dummy_phys)

    print(f"Input global shape   : {tuple(dummy_global.shape)}")
    print(f"Input local shape    : {tuple(dummy_local.shape)}")
    print(f"Input physics shape  : {tuple(dummy_phys.shape)}")
    print(f"Output logits shape  : {tuple(output.shape)}")
    print("Multimodal Model self-test PASSED!")