import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from .losses import HistogramPriorLoss, SpatialConsistencyLoss, gamma_curve, s_curve


class CrossAttention(nn.Module):
    def __init__(self, img_channels=3, hidden_dim=128, out_dim=255):
        super(CrossAttention, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(img_channels, 64, kernel_size=3, padding=1),  # (1, 64, H, W)
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # (1, 64, H/2, W/2)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),  # (1, 128, H/2, W/2)
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),  # (1, 128, 4, 4)
        )

        self.query_fc = nn.Linear(4 * 4, hidden_dim)  # embedding -> query
        self.key_fc = nn.Linear(128, hidden_dim)  # image feature -> key
        self.value_fc = nn.Linear(128, hidden_dim)  # image feature -> value

        self.out_fc = nn.Sequential(
            nn.Linear(hidden_dim, out_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, image, embedding):

        img_feat = self.conv(image)

        img_feat = einops.rearrange(img_feat, "b c h w -> b (h w) c")

        embed_flat = embedding.view(1, -1)  # (1, 16)
        query = self.query_fc(embed_flat).unsqueeze(1)  # (1, 1, hidden_dim)

        key = self.key_fc(img_feat)  # (1, 16, hidden_dim)
        value = self.value_fc(img_feat)  # (1, 16, hidden_dim)

        attention_scores = torch.bmm(query, key.transpose(1, 2)) / (128**0.5)  # (1, 1, 16)
        attention_weights = F.softmax(attention_scores, dim=-1)  # (1, 1, 16)

        context = torch.bmm(attention_weights, value)  # (1, 1, hidden_dim)
        context = context.squeeze(1)  # (1, hidden_dim)

        output = self.out_fc(context)  # one value per output channel
        return output


def apply_lut(axis, curve):
    """Look up the learned tone curve along one projected color axis."""
    values = axis[0].clamp(0, 1)
    indices = (values * (curve.shape[-1] - 1)).long()
    return curve.reshape(-1)[indices]


def value_encode(value, max, min):
    return (value - min) / (max - min)


def value_decode(value, max, min):
    return value * (max - min) + min


def cal_min_max(normal, normal_sign, bias):
    normal_max = (
        normal[:, 0, :, :] * normal_sign[:, 0, :, :]
        + normal[:, 1, :, :] * normal_sign[:, 1, :, :]
        + normal[:, 2, :, :] * normal_sign[:, 2, :, :]
        + bias
    )
    normal_min = (
        normal[:, 0, :, :] * (1 - normal_sign[:, 0, :, :])
        + normal[:, 1, :, :] * (1 - normal_sign[:, 1, :, :])
        + normal[:, 2, :, :] * (1 - normal_sign[:, 2, :, :])
        + bias
    )
    return normal_max, normal_min


def pixel_project(img, normal, normal2, bias):

    img = img.permute(0, 2, 3, 1)  # (B, H, W, C)
    R, G, B = img[:, :, :, 0], img[:, :, :, 1], img[:, :, :, 2]

    normal2 = torch.stack(
        [
            -(normal2[:, 0] * normal[:, 1] + normal2[:, 1] * normal[:, 2]) / normal[:, 0],
            normal2[:, 0],
            normal2[:, 1],
        ],
        dim=1,
    )
    normal3 = torch.stack(
        [
            normal[:, 1] * normal2[:, 2] - normal[:, 2] * normal2[:, 1],
            normal[:, 2] * normal2[:, 0] - normal[:, 0] * normal2[:, 2],
            normal[:, 0] * normal2[:, 1] - normal[:, 1] * normal2[:, 0],
        ],
        dim=1,
    )

    normal = F.normalize(normal, dim=1).unsqueeze(-1).unsqueeze(-1)
    normal2 = F.normalize(normal2, dim=1).unsqueeze(-1).unsqueeze(-1)
    normal3 = F.normalize(normal3, dim=1).unsqueeze(-1).unsqueeze(-1)

    t1 = (
        R * normal[:, 0, :, :]
        + G * normal[:, 1, :, :]
        + B * normal[:, 2, :, :]
        + bias[:, 0].unsqueeze(-1).unsqueeze(-1)
    )
    t2 = (
        R * normal2[:, 0, :, :]
        + G * normal2[:, 1, :, :]
        + B * normal2[:, 2, :, :]
        + bias[:, 1].unsqueeze(-1).unsqueeze(-1)
    )
    t3 = (
        R * normal3[:, 0, :, :]
        + G * normal3[:, 1, :, :]
        + B * normal3[:, 2, :, :]
        + bias[:, 2].unsqueeze(-1).unsqueeze(-1)
    )

    normal_sign = torch.clip(torch.sign(normal), 0, 1)
    normal2_sign = torch.clip(torch.sign(normal2), 0, 1)
    normal3_sign = torch.clip(torch.sign(normal3), 0, 1)

    t1_max, t1_min = cal_min_max(normal, normal_sign, bias[:, 0].unsqueeze(-1).unsqueeze(-1))

    t2_max, t2_min = cal_min_max(normal2, normal2_sign, bias[:, 1].unsqueeze(-1).unsqueeze(-1))

    t3_max, t3_min = cal_min_max(normal3, normal3_sign, bias[:, 2].unsqueeze(-1).unsqueeze(-1))

    t1 = value_encode(t1, t1_max, t1_min)
    t2 = value_encode(t2, t2_max, t2_min)
    t3 = value_encode(t3, t3_max, t3_min)

    return (
        [t1, normal, t1_max, t1_min],
        [t2, normal2, t2_max, t2_min],
        [t3, normal3, t3_max, t3_min],
        bias,
    )


def pixel_project_back(t1s, t2s, t3s, bias):
    t1 = value_decode(t1s[0], t1s[2], t1s[3]) - bias[:, 0].unsqueeze(-1).unsqueeze(-1)
    t2 = value_decode(t2s[0], t2s[2], t2s[3]) - bias[:, 1].unsqueeze(-1).unsqueeze(-1)
    t3 = value_decode(t3s[0], t3s[2], t3s[3]) - bias[:, 2].unsqueeze(-1).unsqueeze(-1)

    R_new = t1 * t1s[1][:, 0, :, :] + t2 * t2s[1][:, 0, :, :] + t3 * t3s[1][:, 0, :, :]
    G_new = t1 * t1s[1][:, 1, :, :] + t2 * t2s[1][:, 1, :, :] + t3 * t3s[1][:, 1, :, :]
    B_new = t1 * t1s[1][:, 2, :, :] + t2 * t2s[1][:, 2, :, :] + t3 * t3s[1][:, 2, :, :]

    img_out = torch.stack([R_new, G_new, B_new], dim=-1).permute(0, 3, 1, 2)
    return img_out


class ToneModel(nn.Module):
    """Per-camera tone adjustment and the two Luminance-GS illumination losses."""

    def __init__(self, views, device):
        super().__init__()
        ramp = torch.linspace(0, 1, 255, device="cpu").to(device)[None]
        self.curve = nn.Parameter(ramp.clone())
        self.register_buffer("ramp", ramp)
        self.bias_net = CrossAttention().to(device)
        self.shape_net = CrossAttention(out_dim=3).to(device)
        self.axis1 = nn.ParameterList(
            [nn.Parameter(torch.zeros(3, device=device)) for _ in range(views)]
        )
        self.axis2 = nn.ParameterList(
            [nn.Parameter(torch.zeros(2, device=device)) for _ in range(views)]
        )
        self.contrast = SpatialConsistencyLoss().to(device)
        self.histogram = HistogramPriorLoss()

    def optimizers(self):
        return [
            torch.optim.Adam([self.curve], lr=1e-3, weight_decay=1e-4),
            torch.optim.Adam(
                [*self.bias_net.parameters(), *self.shape_net.parameters()],
                lr=1e-5,
                weight_decay=1e-5,
            ),
            torch.optim.Adam([*self.axis1, *self.axis2], lr=2e-4, weight_decay=1e-4),
        ]

    def forward(self, pixels, pose, render, local_id, step, exposure):
        image = pixels.permute(0, 3, 1, 2)
        curve = (self.curve + self.bias_net(image, pose)).clamp(0, 1)
        gamma, alpha, beta = self.shape_net(image, pose).unbind(1)
        guide = s_curve(
            gamma_curve(self.ramp, 1 + 0.1 * gamma), 0.5 + 0.002 * alpha, 1 + 0.002 * beta
        )
        axis1 = self.axis1[local_id] + pixels.new_tensor([1, 0, 0])
        axis2 = self.axis2[local_id] + pixels.new_tensor([1, 0])
        *axes, bias = pixel_project(image, axis1[None], axis2[None], pixels.new_zeros(1, 3))
        mapped = [[apply_lut(axis, curve), *axis[1:]] for axis in axes]
        enhanced = pixel_project_back(*mapped, bias).permute(0, 2, 3, 1)
        contrast = self.contrast(
            image,
            render.permute(0, 3, 1, 2),
            contrast=(0.5 / pixels.mean().clamp_min(1e-6)).item(),
        )
        histogram = self.histogram(curve, pixels, guide, step, exp_name=exposure)
        return enhanced, contrast + 10 * histogram
