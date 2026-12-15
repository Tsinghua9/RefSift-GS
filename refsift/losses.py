import torch
from torch import nn
import torch.nn.functional as F


def gamma_curve(x, g):
    # Power Curve, Gamma Correction Curve
    y = torch.clamp(x, 1e-3, 1)
    y = y**g
    return y


def s_curve(x, alpha=0.5, beta=1.0):
    # S-Curve, from "Personalization of image enhancement (CVPR 2010)"
    below_alpha = x <= alpha

    ratio_below_alpha = torch.clamp(x / alpha, 0, 1 - 1e-3)
    s_below_alpha = alpha - alpha * ((1 - ratio_below_alpha) ** beta)

    ratio_above_alpha = torch.clamp((x - alpha) / (1 - alpha), 0, 1 - 1e-3)
    s_above_alpha = alpha + (1 - alpha) * (ratio_above_alpha**beta)

    return torch.where(below_alpha, s_below_alpha, s_above_alpha)


class HistogramPriorLoss(nn.Module):
    def __init__(self, lambda_smooth=0.1):

        super(HistogramPriorLoss, self).__init__()
        self.lambda_smooth = lambda_smooth

    def compute_histogram_equalization(self, input):
        # Resize Images
        input = torch.mean(
            nn.functional.interpolate(input.permute(0, 3, 1, 2), scale_factor=0.25), dim=1
        )
        flat = input.flatten()
        hist = torch.histc(flat, bins=255, min=0.0, max=1.0)
        cdf = torch.cumsum(hist, dim=0)
        cdf = cdf / (cdf[-1] + 1e-8)
        return cdf.unsqueeze(0)

    def forward(self, output, input, guide_curve, step, exp_name=""):

        hist_eq_prior = self.compute_histogram_equalization(input)

        curve_loss = torch.mean((output - hist_eq_prior) ** 2)

        guide_curve_loss = torch.mean((guide_curve - output) ** 2) + 0.01 * torch.mean(
            (guide_curve - hist_eq_prior) ** 2
        )

        smooth_loss = torch.mean((output[:, 1:] - output[:, :-1]) ** 2)

        total_loss = curve_loss + self.lambda_smooth * smooth_loss + 0.5 * guide_curve_loss

        if step >= 3000:
            w = 0.1 if exp_name == "over_exp" else 0.5
            total_loss = (
                w * curve_loss + self.lambda_smooth * smooth_loss + 0.5 * guide_curve_loss
            )

        return total_loss


class SpatialConsistencyLoss(nn.Module):

    def __init__(self):
        super().__init__()

        kernel_left = (
            torch.FloatTensor([[0, 0, 0], [-1, 1, 0], [0, 0, 0]]).unsqueeze(0).unsqueeze(0)
        )
        kernel_right = (
            torch.FloatTensor([[0, 0, 0], [0, 1, -1], [0, 0, 0]]).unsqueeze(0).unsqueeze(0)
        )
        kernel_up = (
            torch.FloatTensor([[0, -1, 0], [0, 1, 0], [0, 0, 0]]).unsqueeze(0).unsqueeze(0)
        )
        kernel_down = (
            torch.FloatTensor([[0, 0, 0], [0, 1, 0], [0, -1, 0]]).unsqueeze(0).unsqueeze(0)
        )
        self.weight_left = nn.Parameter(data=kernel_left, requires_grad=False)
        self.weight_right = nn.Parameter(data=kernel_right, requires_grad=False)
        self.weight_up = nn.Parameter(data=kernel_up, requires_grad=False)
        self.weight_down = nn.Parameter(data=kernel_down, requires_grad=False)
        self.pool = nn.AvgPool2d(4)

    def forward(self, org, enhance, contrast=8):

        org_mean = torch.mean(org, 1, keepdim=True)
        enhance_mean = torch.mean(enhance, 1, keepdim=True)

        org_pool = self.pool(org_mean)
        enhance_pool = self.pool(enhance_mean)

        D_org_left = F.conv2d(org_pool, self.weight_left.to(org_pool.device), padding=1)
        D_org_right = F.conv2d(org_pool, self.weight_right.to(org_pool.device), padding=1)
        D_org_up = F.conv2d(org_pool, self.weight_up.to(org_pool.device), padding=1)
        D_org_down = F.conv2d(org_pool, self.weight_down.to(org_pool.device), padding=1)

        D_enhance_left = F.conv2d(enhance_pool, self.weight_left.to(org_pool.device), padding=1)
        D_enhance_right = F.conv2d(enhance_pool, self.weight_right.to(org_pool.device), padding=1)
        D_enhance_up = F.conv2d(enhance_pool, self.weight_up.to(org_pool.device), padding=1)
        D_enhance_down = F.conv2d(enhance_pool, self.weight_down.to(org_pool.device), padding=1)

        D_left = torch.pow(D_org_left * contrast - D_enhance_left, 2)
        D_right = torch.pow(D_org_right * contrast - D_enhance_right, 2)
        D_up = torch.pow(D_org_up * contrast - D_enhance_up, 2)
        D_down = torch.pow(D_org_down * contrast - D_enhance_down, 2)
        E = D_left + D_right + D_up + D_down

        return torch.mean(E)
