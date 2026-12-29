
import torch
import torch.nn as nn
import torch.nn.functional as F

class SelectiveSSM(nn.Module):
    def __init__(self, d_model, d_state=16):
        super().__init__()

        self.d_model = d_model
        self.d_state = d_state

        self.in_proj = nn.Linear(d_model, d_model * 2)
        self.dt_proj = nn.Linear(d_model, d_state)

        self.A_log = nn.Parameter(
            torch.randn(d_model, d_state) * 0.02
        )

        self.B_proj = nn.Linear(d_model, d_state)
        self.C_proj = nn.Linear(d_model, d_state)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        batch, seq_len, _ = x.shape

        u, gate = self.in_proj(x).chunk(2, dim=-1)

        dt = F.softplus(self.dt_proj(u))
        B = self.B_proj(u)
        C = self.C_proj(u)

        A = -torch.exp(self.A_log)

        state = torch.zeros(
            batch, self.d_model, self.d_state,
            device=x.device, dtype=x.dtype
        )

        outputs = []

        for t in range(seq_len):
            delta = dt[:, t, :].unsqueeze(1)
            decay = torch.exp(delta * A.unsqueeze(0))

            state = (
                decay * state
                + delta * B[:, t, :].unsqueeze(1)
                * u[:, t, :].unsqueeze(-1)
            )

            y_t = (
                state * C[:, t, :].unsqueeze(1)
            ).sum(dim=-1)

            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)
        y = y * torch.sigmoid(gate)

        return self.out_proj(y)


class SpectralBranch(nn.Module):
    def __init__(self, d_model=64):
        super().__init__()

        self.embedding = nn.Linear(1, d_model)
        self.ssm = SelectiveSSM(d_model, d_state=16)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, spectrum):
        x = spectrum.unsqueeze(-1)
        x = self.embedding(x)
        x = self.ssm(x)
        x = self.norm(x)
        return x.mean(dim=1)


class SpatialBranch(nn.Module):
    def __init__(self, in_channels=270):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )

    def forward(self, x):
        return self.features(x)


class HMS3FNet(nn.Module):
    def __init__(self, num_classes=9):
        super().__init__()

        self.spectral_branch = SpectralBranch(d_model=64)
        self.spatial_branch = SpatialBranch(in_channels=270)

        self.spectral_gate = nn.Linear(64, 64)
        self.spatial_gate = nn.Linear(64, 64)

        self.fusion = nn.Sequential(
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.3)
        )

        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        center = x[:, :, 7, 7]

        spectral_features = self.spectral_branch(center)
        spatial_features = self.spatial_branch(x)

        # Preserve original baseline gating behavior
        spectral_gate = torch.sigmoid(
            self.spatial_gate(spectral_features)
        )
        spatial_gate = torch.sigmoid(
            self.spatial_gate(spatial_features)
        )

        spectral_features = spectral_features * spectral_gate
        spatial_features = spatial_features * spatial_gate

        fused = torch.cat(
            [spectral_features, spatial_features], dim=1
        )

        fused = self.fusion(fused)
        return self.classifier(fused)
