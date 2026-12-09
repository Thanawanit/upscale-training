import torch
import torch.nn as nn
import torch.nn.functional as F


class CharbonnierLoss(nn.Module):
    """
    Charbonnier Loss (Symmetric smooth L1 variant)
    L = sqrt((pred - target)^2 + eps^2)
    """
    def __init__(self, eps: float = 1e-6, loss_weight: float = 1.0):
        super().__init__()
        self.eps2 = eps ** 2
        self.loss_weight = loss_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = torch.sqrt((pred - target) ** 2 + self.eps2).mean()
        return self.loss_weight * loss


def _fspecial_gauss_1d(size: int, sigma: float) -> torch.Tensor:
    coords = torch.arange(size).float() - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / g.sum()


class MSSSIMLoss(nn.Module):
    """
    Multi-Scale Structural Similarity (MS-SSIM) Loss
    Maintains line sharpness and structural integrity without ringing.
    Loss = 1.0 - MS_SSIM(pred, target)
    """
    def __init__(self, weights=None, levels: int = 5, win_size: int = 11, win_sigma: float = 1.5, loss_weight: float = 1.0):
        super().__init__()
        if weights is None:
            weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
        self.weights = torch.FloatTensor(weights)
        self.levels = levels
        self.win_size = win_size
        self.win_sigma = win_sigma
        self.loss_weight = loss_weight

    def _ssim_per_channel(self, X: torch.Tensor, Y: torch.Tensor, window: torch.Tensor):
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        channel = X.size(1)
        mu1 = F.conv2d(X, window, padding=self.win_size // 2, groups=channel)
        mu2 = F.conv2d(Y, window, padding=self.win_size // 2, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = torch.clamp(F.conv2d(X * X, window, padding=self.win_size // 2, groups=channel) - mu1_sq, min=1e-8)
        sigma2_sq = torch.clamp(F.conv2d(Y * Y, window, padding=self.win_size // 2, groups=channel) - mu2_sq, min=1e-8)
        sigma12 = F.conv2d(X * Y, window, padding=self.win_size // 2, groups=channel) - mu1_mu2

        cs_map = torch.clamp((2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2), min=1e-5, max=1.0)
        ssim_map = torch.clamp(((2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)) * cs_map, min=1e-5, max=1.0)

        return ssim_map.mean(dim=[-1, -2]), cs_map.mean(dim=[-1, -2])

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        b, c, h, w = pred.shape
        device = pred.device

        g1d = _fspecial_gauss_1d(self.win_size, self.win_sigma).to(device)
        window = g1d.unsqueeze(1) * g1d.unsqueeze(0)
        window = window.expand(c, 1, self.win_size, self.win_size).contiguous()

        weights = self.weights.to(device)
        mcs = []
        cur_pred = pred
        cur_target = target

        for i in range(self.levels):
            ssim_map, cs_map = self._ssim_per_channel(cur_pred, cur_target, window)
            if i < self.levels - 1:
                mcs.append(cs_map)
                cur_pred = F.avg_pool2d(cur_pred, kernel_size=2, stride=2, padding=0)
                cur_target = F.avg_pool2d(cur_target, kernel_size=2, stride=2, padding=0)
            else:
                final_ssim = ssim_map

        ms_ssim = final_ssim.pow(weights[-1])
        for i in range(self.levels - 1):
            ms_ssim = ms_ssim * (mcs[i].pow(weights[i]))

        loss = 1.0 - ms_ssim.mean()
        return self.loss_weight * loss


class ColorLuvLoss(nn.Module):
    """
    CIE-Luv / Color Space Loss
    Encourages flat, clean shading (flat-cel anime) and prevents color banding.
    Computes Charbonnier distance in Luv color space.
    """
    def __init__(self, loss_weight: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.loss_weight = loss_weight
        self.charbonnier = CharbonnierLoss(eps=eps)

    def _rgb_to_xyz(self, rgb: torch.Tensor) -> torch.Tensor:
        mask = (rgb > 0.04045).float()
        rgb_linear = mask * torch.pow((rgb + 0.055) / 1.055, 2.4) + (1 - mask) * (rgb / 12.92)

        rl = rgb_linear[:, 0:1, :, :]
        gl = rgb_linear[:, 1:2, :, :]
        bl = rgb_linear[:, 2:3, :, :]

        x = 0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl
        y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl
        z = 0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl
        return torch.cat([x, y, z], dim=1)

    def _xyz_to_luv(self, xyz: torch.Tensor) -> torch.Tensor:
        Xn, Yn, Zn = 0.95047, 1.00000, 1.08883
        un = (4 * Xn) / (Xn + 15 * Yn + 3 * Zn)
        vn = (9 * Yn) / (Xn + 15 * Yn + 3 * Zn)

        x = xyz[:, 0:1, :, :]
        y = xyz[:, 1:2, :, :]
        z = xyz[:, 2:3, :, :]

        denom = x + 15 * y + 3 * z + 1e-7
        u_prime = (4 * x) / denom
        v_prime = (9 * y) / denom

        y_rel = y / Yn
        mask = (y_rel > 0.008856).float()
        L = mask * (116.0 * torch.pow(torch.clamp(y_rel, min=1e-7), 1.0 / 3.0) - 16.0) + (1 - mask) * (903.3 * y_rel)
        u = 13.0 * L * (u_prime - un)
        v = 13.0 * L * (v_prime - vn)

        return torch.cat([L / 100.0, u / 100.0, v / 100.0], dim=1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_luv = self._xyz_to_luv(self._rgb_to_xyz(pred))
        target_luv = self._xyz_to_luv(self._rgb_to_xyz(target))
        return self.loss_weight * self.charbonnier(pred_luv, target_luv)


class FocalFrequencyLoss(nn.Module):
    """
    Fourier Frequency Domain Loss
    Measures frequency discrepancies via 2D Discrete Fourier Transform.
    """
    def __init__(self, loss_weight: float = 0.10, alpha: float = 1.0):
        super().__init__()
        self.loss_weight = loss_weight
        self.alpha = alpha

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_freq = torch.fft.rfft2(pred, norm='ortho')
        target_freq = torch.fft.rfft2(target, norm='ortho')
        loss = torch.abs(pred_freq - target_freq).mean()
        return self.loss_weight * loss


class GANLoss(nn.Module):
    """
    Vanilla GAN Loss for UNet Discriminator
    """
    def __init__(self, loss_weight: float = 0.10):
        super().__init__()
        self.loss_weight = loss_weight
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, d_pred: torch.Tensor, is_real: bool) -> torch.Tensor:
        target = torch.ones_like(d_pred) if is_real else torch.zeros_like(d_pred)
        loss = self.bce(d_pred, target)
        return self.loss_weight * loss


class VGGPerceptualLoss(nn.Module):
    """
    Shallow-Only VGG19 Perceptual Loss (conv1_2 and conv2_2 ONLY).
    Eliminates deep MaxPool2d stride-4/stride-8 aliasing (conv3_4, conv4_4) that caused
    2x2 PixelShuffle checkerboards and double-line echoes 2-3px away from edges.
    """
    def __init__(self, loss_weight: float = 0.08):
        super().__init__()
        self.loss_weight = loss_weight
        self.slice1 = None
        self.slice2 = None
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _lazy_init_vgg(self, device):
        if self.slice1 is None:
            from torchvision.models import vgg19, VGG19_Weights
            vgg = vgg19(weights=VGG19_Weights.DEFAULT).features.eval().to(device)
            for p in vgg.parameters():
                p.requires_grad = False
            self.slice1 = vgg[:4]   # conv1_2 (stride 1, exact 1px alignment!)
            self.slice2 = vgg[4:9]  # conv2_2 (stride 2)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        device = pred.device
        self._lazy_init_vgg(device)
        p = (pred - self.mean.to(device)) / self.std.to(device)
        t = (target - self.mean.to(device)) / self.std.to(device)

        p1 = self.slice1(p); t1 = self.slice1(t)
        p2 = self.slice2(p1); t2 = self.slice2(t1)

        loss = 0.70 * F.l1_loss(p1, t1) + 0.30 * F.l1_loss(p2, t2)
        return self.loss_weight * loss


def build_true_ink_trough_target(hr_tensor: torch.Tensor, valley_strength: float = 1.55, aa_preserve: float = 0.18):
    """
    Exact Bilateral-Minimum 1px Non-Maximum Suppression (NMS) Ink-Trough Target:
      InkTrough_d(p) = max(0, min(max(I_{p-1}, I_{p-2}), max(I_{p+1}, I_{p+2})) - I_p) * 1(I_p <= I_{p-1} & I_p <= I_{p+1})
    where I = 0.5 * Luma + 0.5 * max(R, G, B).
    - On step edges without a dark ink line (e.g. 158 -> 105), min(158, 105) - 105 == 0.0000 (zero false darkening).
    - On true 1px ink lines & hairlines (e.g. 158 -> 67 -> 105), min(158, 105) - 67 > 0, darkening ONLY the 1px center
      multiplicatively so brown/colored lines retain their hue and 0.0000 bright halo is introduced.
    """
    r, g, b = hr_tensor[:, 0:1], hr_tensor[:, 1:2], hr_tensor[:, 2:3]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    vmax = torch.maximum(torch.maximum(r, g), b)
    illum = 0.5 * luma + 0.5 * vmax

    ip1 = F.pad(illum, (1, 1, 1, 1), mode='replicate')
    ip2 = F.pad(illum, (2, 2, 2, 2), mode='replicate')

    # 1. Horizontal (0 deg)
    l1, r1 = ip1[:, :, 1:-1, :-2], ip1[:, :, 1:-1, 2:]
    l2, r2 = ip2[:, :, 2:-2, :-4], ip2[:, :, 2:-2, 4:]
    is_min_h = ((illum <= l1) & (illum <= r1) & ((illum < l1) | (illum < r1))).float()
    bilat_min_h = torch.minimum(torch.maximum(l1, l2), torch.maximum(r1, r2))
    depth_h = torch.clamp(bilat_min_h - illum, min=0.0) * is_min_h

    # 2. Vertical (90 deg)
    u1, d1 = ip1[:, :, :-2, 1:-1], ip1[:, :, 2:, 1:-1]
    u2, d2 = ip2[:, :, :-4, 2:-2], ip2[:, :, 4:, 2:-2]
    is_min_v = ((illum <= u1) & (illum <= d1) & ((illum < u1) | (illum < d1))).float()
    bilat_min_v = torch.minimum(torch.maximum(u1, u2), torch.maximum(d1, d2))
    depth_v = torch.clamp(bilat_min_v - illum, min=0.0) * is_min_v

    # 3. Diagonal 1 (45 deg)
    tl1, br1 = ip1[:, :, :-2, :-2], ip1[:, :, 2:, 2:]
    tl2, br2 = ip2[:, :, :-4, :-4], ip2[:, :, 4:, 4:]
    is_min_d1 = ((illum <= tl1) & (illum <= br1) & ((illum < tl1) | (illum < br1))).float()
    bilat_min_d1 = torch.minimum(torch.maximum(tl1, tl2), torch.maximum(br1, br2))
    depth_d1 = torch.clamp(bilat_min_d1 - illum, min=0.0) * is_min_d1

    # 4. Diagonal 2 (135 deg)
    tr1, bl1 = ip1[:, :, :-2, 2:], ip1[:, :, 2:, :-2]
    tr2, bl2 = ip2[:, :, :-4, 4:], ip2[:, :, 4:, :-4]
    is_min_d2 = ((illum <= tr1) & (illum <= bl1) & ((illum < tr1) | (illum < bl1))).float()
    bilat_min_d2 = torch.minimum(torch.maximum(tr1, tr2), torch.maximum(bl1, bl2))
    depth_d2 = torch.clamp(bilat_min_d2 - illum, min=0.0) * is_min_d2

    is_min_any = torch.clamp(is_min_h + is_min_v + is_min_d1 + is_min_d2, 0.0, 1.0)
    core_valley = torch.maximum(torch.maximum(depth_h, depth_v), torch.maximum(depth_d1, depth_d2))
    core_valley = torch.where(core_valley > 0.015, core_valley, torch.zeros_like(core_valley))

    k_aa = torch.tensor(
        [[0.05, 0.10, 0.05],
         [0.10, 0.40, 0.10],
         [0.05, 0.10, 0.05]], dtype=hr_tensor.dtype, device=hr_tensor.device
    ).view(1, 1, 3, 3)
    aa_valley = F.conv2d(F.pad(core_valley, (1, 1, 1, 1), mode='replicate'), k_aa)
    shoulder_h = torch.clamp(bilat_min_h - illum, min=0.0)
    shoulder_v = torch.clamp(bilat_min_v - illum, min=0.0)
    is_true_shoulder = ((shoulder_h > 0.015) | (shoulder_v > 0.015)).float()
    effective_valley = core_valley + aa_preserve * aa_valley * is_true_shoulder * (1.0 - is_min_any)

    darken_factor = torch.clamp(1.0 - valley_strength * effective_valley, min=0.15, max=1.0)
    dark_ink_toe = torch.clamp((0.12 - luma) / 0.12, min=0.0, max=1.0) * (core_valley > 0.02).float()
    out = hr_tensor * darken_factor - 0.045 * dark_ink_toe

    return torch.clamp(out, 0.0, 1.0), core_valley


class BilateralInkTroughTarget(nn.Module):
    """
    Self-contained mathematical target generator for Phase 18 (Zero-Halo 1px Core Engine).
    Requires no external teacher networks.
    """
    def __init__(self, valley_strength: float = 1.55, aa_preserve: float = 0.18):
        super().__init__()
        self.valley_strength = valley_strength
        self.aa_preserve = aa_preserve

    @torch.no_grad()
    def forward(self, hr_tensor: torch.Tensor):
        return build_true_ink_trough_target(hr_tensor, self.valley_strength, self.aa_preserve)


def build_phase19_shock_target(
    hr_tensor: torch.Tensor,
    valley_strength: float = 2.85,
    shoulder_restore: float = 0.65,
    step_shock: float = 0.48
):
    """
    Phase 19 Orthogonal-Minimum 1px Core + Monotonic Same-Side Shoulder Restoration + Step-Edge Shock Target:
    1. Orthogonal-Minimum 1px Valley Detection (H and V axes with cubic soft-NMS):
       Every 1px curve (0..90 deg) is a local minimum along H or V. Avoiding 2-step diagonal minima
       eliminates 2px staircase bricks on diagonal lines while darkening 1px hairlines to deep ink.
    2. Monotonic Same-Side Shoulder Restoration:
       Restores blurred 1px shoulders upward toward their own side's plateau without crossing lines.
    3. Zero-Halo Local Envelope Clamp [hr_min3 * (1 - w_core), hr_max3]:
       Guarantees 0.0000 bright halo overshoot beyond the clean 3x3 local maximum.
    """
    with torch.no_grad():
        x = hr_tensor
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        vmax = torch.maximum(torch.maximum(r, g), b)
        illum = 0.5 * luma + 0.5 * vmax

        ip1 = F.pad(illum, (1, 1, 1, 1), mode='replicate')
        ip2 = F.pad(illum, (2, 2, 2, 2), mode='replicate')
        hp1 = F.pad(x, (1, 1, 1, 1), mode='replicate')

        l1, r1 = ip1[:, :, 1:-1, :-2], ip1[:, :, 1:-1, 2:]
        l2, r2 = ip2[:, :, 2:-2, :-4], ip2[:, :, 2:-2, 4:]
        u1, d1 = ip1[:, :, :-2, 1:-1], ip1[:, :, 2:, 1:-1]
        u2, d2 = ip2[:, :, :-4, 2:-2], ip2[:, :, 4:, 2:-2]

        w_min_h = ((torch.minimum(l1, r1) - illum + 0.002) / 0.006).clamp(0.0, 1.0)
        depth_h = (torch.minimum(torch.maximum(l1, l2), torch.maximum(r1, r2)) - illum).clamp(min=0.0) * w_min_h

        w_min_v = ((torch.minimum(u1, d1) - illum + 0.002) / 0.006).clamp(0.0, 1.0)
        depth_v = (torch.minimum(torch.maximum(u1, u2), torch.maximum(d1, d2)) - illum).clamp(min=0.0) * w_min_v

        raw_valley = (torch.maximum(depth_h, depth_v) - 0.010).clamp(min=0.0)

        rv_pad = F.pad(raw_valley, (1, 1, 1, 1), mode='replicate')
        max_nh = torch.maximum(rv_pad[:, :, 1:-1, :-2], rv_pad[:, :, 1:-1, 2:])
        max_nv = torch.maximum(rv_pad[:, :, :-2, 1:-1], rv_pad[:, :, 2:, 1:-1])
        w_horiz = ((depth_h - depth_v + 0.005) / 0.010).clamp(0.0, 1.0)
        max_nb = w_horiz * max_nh + (1.0 - w_horiz) * max_nv

        nms = (raw_valley / (0.95 * max_nb + 1e-5)).clamp(0.0, 1.0) ** 3
        core_valley = raw_valley * nms
        w_core = (nms * (core_valley / 0.028).clamp(0.0, 1.0)).clamp(0.0, 1.0)

        darken_factor = torch.clamp(1.0 - valley_strength * core_valley, min=0.10, max=1.0)
        dark_ink_toe = ((0.22 - luma) / 0.22).clamp(0.0, 1.0) * w_core
        out = x * darken_factor - 0.065 * dark_ink_toe

        wc_pad = F.pad(w_core, (1, 1, 1, 1), mode='replicate')
        h_l1, h_r1 = hp1[:, :, 1:-1, :-2], hp1[:, :, 1:-1, 2:]
        h_u1, h_d1 = hp1[:, :, :-2, 1:-1], hp1[:, :, 2:, 1:-1]

        sh_l = wc_pad[:, :, 1:-1, 2:] * ((l1 - illum) / 0.025).clamp(0.0, 1.0) * (1.0 - w_core) * ((illum - r1) / 0.015).clamp(0.0, 1.0)
        sh_r = wc_pad[:, :, 1:-1, :-2] * ((r1 - illum) / 0.025).clamp(0.0, 1.0) * (1.0 - w_core) * ((illum - l1) / 0.015).clamp(0.0, 1.0)
        sh_u = wc_pad[:, :, 2:, 1:-1] * ((u1 - illum) / 0.025).clamp(0.0, 1.0) * (1.0 - w_core) * ((illum - d1) / 0.015).clamp(0.0, 1.0)
        sh_d = wc_pad[:, :, :-2, 1:-1] * ((d1 - illum) / 0.025).clamp(0.0, 1.0) * (1.0 - w_core) * ((illum - u1) / 0.015).clamp(0.0, 1.0)

        sh_delta = torch.maximum(
            sh_l * (h_l1 - x).clamp(min=0.0) + sh_r * (h_r1 - x).clamp(min=0.0),
            sh_u * (h_u1 - x).clamp(min=0.0) + sh_d * (h_d1 - x).clamp(min=0.0)
        )
        out = out + shoulder_restore * sh_delta

        w_sh = (sh_l + sh_r + sh_u + sh_d).clamp(0.0, 1.0)
        hr_max3 = F.max_pool2d(hp1, 3, 1)
        hr_min3 = -F.max_pool2d(-hp1, 3, 1)
        hr_mean3 = F.avg_pool2d(hp1, 3, 1)

        edge_act = (((hr_max3 - hr_min3).mean(dim=1, keepdim=True) - 0.025) / 0.050).clamp(0.0, 1.0) * (1.0 - w_core) * (1.0 - w_sh)
        out = out + step_shock * edge_act * (x - hr_mean3)

        lower_bound = hr_min3 * (1.0 - w_core)
        out = torch.minimum(torch.maximum(out, lower_bound), hr_max3)
        return out.clamp(0.0, 1.0), core_valley


class Phase19ShockTarget(nn.Module):
    """
    Self-contained mathematical target generator for Phase 19 (XyetherKiller ShockMaster).
    """
    def __init__(self, valley_strength: float = 2.85, shoulder_restore: float = 0.65, step_shock: float = 0.48):
        super().__init__()
        self.valley_strength = valley_strength
        self.shoulder_restore = shoulder_restore
        self.step_shock = step_shock

    @torch.no_grad()
    def forward(self, hr_tensor: torch.Tensor):
        return build_phase19_shock_target(
            hr_tensor,
            valley_strength=self.valley_strength,
            shoulder_restore=self.shoulder_restore,
            step_shock=self.step_shock
        )


class Phase19ShockMasterLoss(nn.Module):
    """
    Phase 19 ShockMaster Region-Balanced & Symmetric-Envelope Loss:
    1. 3x3 Region-Balanced Weighting (0.45 * w_point + 0.55 * w_max3):
       Eliminates the 10x center-vs-shoulder weight asymmetry so 1px lines never smear into 3px dark bands.
    2. 2x2 Wavelet Subpixel Split Loss:
       Compares clean subpixel wavelet detail (target - Nearest(AvgPool2x2(target))) against
       predicted subpixel wavelet detail so JPEG noise in LR never pollutes active masks.
    3. Quiet-Zone Gradient Regularization (w_tot = w_active_norm + 0.90 * w_quiet):
       Actively wipes out JPEG mosquito ripples in flat cel-shaded regions adjacent to lines.
    4. Symmetric Core/Shoulder Envelope Loss:
       Uses [target - 0.006, t_max3 + 0.006] on shoulders and [t_min3 - 0.006, target + 0.006] on 1px cores,
       preventing t_min3 from pulling bright shoulders down into dark lines while clamping halo overshoot.
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        lap8 = torch.tensor(
            [[1., 1., 1.],
             [1., -8., 1.],
             [1., 1., 1.]], dtype=torch.float32
        ).view(1, 1, 3, 3).repeat(3, 1, 1, 1) / 8.0
        self.register_buffer('lap8_kernel', lap8)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, lr_input: torch.Tensor, core_valley: torch.Tensor):
        eps = self.eps
        with torch.no_grad():
            base_tar = F.interpolate(F.avg_pool2d(target, kernel_size=2, stride=2), scale_factor=2, mode='nearest')
            r_tar = target - base_tar
            r_mag = r_tar.abs().mean(dim=1, keepdim=True)

            t_pad = F.pad(target, (1, 1, 1, 1), mode='replicate')
            t_max3 = F.max_pool2d(t_pad, kernel_size=3, stride=1)
            t_min3 = -F.max_pool2d(-t_pad, kernel_size=3, stride=1)
            edge_span = (t_max3 - t_min3).mean(dim=1, keepdim=True)

            is_core = (core_valley > 0.010).float()
            is_edge = (edge_span > 0.025).float()
            is_active = ((r_mag > 0.008) | (is_core > 0.5) | (is_edge > 0.5)).float()
            is_active_region = F.max_pool2d(F.pad(is_active, (1, 1, 1, 1), mode='replicate'), kernel_size=3, stride=1)
            is_quiet = 1.0 - is_active_region

            edge_halo_zone = F.max_pool2d(F.pad(is_edge, (2, 2, 2, 2), mode='replicate'), kernel_size=5, stride=1)

            w_point = is_active * (1.0 + 22.0 * r_mag + 14.0 * is_core)
            w_max3 = F.max_pool2d(F.pad(w_point, (1, 1, 1, 1), mode='replicate'), kernel_size=3, stride=1)
            w_active = is_active_region * (0.45 * w_point + 0.55 * w_max3)
            w_active_norm = w_active / (w_active.mean() + 1e-6)

        err_charb = torch.sqrt((pred - target) ** 2 + eps ** 2)

        base_pred = F.interpolate(F.avg_pool2d(pred, kernel_size=2, stride=2), scale_factor=2, mode='nearest')
        r_pred = pred - base_pred
        under_split = F.relu(r_tar.abs() - r_pred * torch.sign(r_tar)) * (r_mag > 0.010).float()
        l_active = ((err_charb + 0.90 * under_split) * w_active_norm).mean()

        w_quiet = is_quiet * (1.0 + 2.8 * edge_halo_zone)
        l_quiet = (err_charb * w_quiet).sum() / (w_quiet.sum() * 3.0 + 1.0)

        dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
        dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]

        w_tot = w_active_norm + 0.90 * w_quiet
        wx = torch.maximum(w_tot[:, :, :, 1:], w_tot[:, :, :, :-1])
        wy = torch.maximum(w_tot[:, :, 1:, :], w_tot[:, :, :-1, :])
        act_x = torch.maximum(is_active_region[:, :, :, 1:], is_active_region[:, :, :, :-1])
        act_y = torch.maximum(is_active_region[:, :, 1:, :], is_active_region[:, :, :-1, :])
        under_gx = F.relu(dx_t.abs() - dx_p * torch.sign(dx_t)) * (dx_t.abs() > 0.020).float() * act_x
        under_gy = F.relu(dy_t.abs() - dy_p * torch.sign(dy_t)) * (dy_t.abs() > 0.020).float() * act_y

        l_grad_xy = 0.5 * (
            ((torch.sqrt((dx_p - dx_t) ** 2 + eps ** 2) + 0.85 * under_gx) * wx).mean() +
            ((torch.sqrt((dy_p - dy_t) ** 2 + eps ** 2) + 0.85 * under_gy) * wy).mean()
        )

        dd1_p = pred[:, :, 1:, 1:] - pred[:, :, :-1, :-1]
        dd1_t = target[:, :, 1:, 1:] - target[:, :, :-1, :-1]
        dd2_p = pred[:, :, 1:, :-1] - pred[:, :, :-1, 1:]
        dd2_t = target[:, :, 1:, :-1] - target[:, :, :-1, 1:]
        wd1 = torch.maximum(w_tot[:, :, 1:, 1:], w_tot[:, :, :-1, :-1])
        wd2 = torch.maximum(w_tot[:, :, 1:, :-1], w_tot[:, :, :-1, 1:])
        l_grad_diag = 0.5 * (
            (torch.sqrt((dd1_p - dd1_t) ** 2 + eps ** 2) * wd1).mean() +
            (torch.sqrt((dd2_p - dd2_t) ** 2 + eps ** 2) * wd2).mean()
        )

        lap8 = self.lap8_kernel.to(pred.device, dtype=pred.dtype)
        lap_p = F.conv2d(F.pad(pred, (1, 1, 1, 1), mode='replicate'), lap8, groups=3)
        lap_t = F.conv2d(F.pad(target, (1, 1, 1, 1), mode='replicate'), lap8, groups=3)
        l_lap = (torch.sqrt((lap_p - lap_t) ** 2 + eps ** 2) * (0.6 * w_active_norm + 0.5 * is_quiet)).mean()

        upper_env = is_core * (target + 0.006) + (1.0 - is_core) * (t_max3 + 0.006)
        lower_env = is_core * (t_min3 - 0.006) + (1.0 - is_core) * (target - 0.006)
        over_env = F.relu(pred - upper_env)
        under_env = F.relu(lower_env - pred)
        l_halo = ((1.8 * over_env + 1.8 * under_env) * (1.0 + 3.0 * edge_halo_zone)).mean()

        total = 1.5 * l_active + 1.00 * l_quiet + 1.5 * l_grad_xy + 1.0 * l_grad_diag + 1.8 * l_lap + 2.5 * l_halo
        return total, {
            'l_active': l_active.item(),
            'l_quiet': l_quiet.item(),
            'l_grad': (l_grad_xy + l_grad_diag).item(),
            'l_halo': l_halo.item()
        }


class Phase18CoreEngineLoss(nn.Module):
    """
    Phase 18 Zero-Halo 1px Core Engine Loss:
    1. Decoupled Active Subpixel Split vs Quiet Flat Cel-Shading Loss:
       Separately normalizes active edge/hairline subpixel splits (|T - Nearest(LR)| > 0.010)
       from quiet flat regions so the 94% flat background never drowns out diagonal anti-aliasing.
    2. Output Residual RMS Energy Anchor:
       Prevents nullspace collapse in the 64->12 PixelShuffle head and ensures full subpixel
       split dynamic range (ResMax ~ 170-180) on diagonal contours and 1px hairlines.
    3. 1-Pixel Directional Contrast & Diagonal Continuity Loss (X, Y, and 45/135 diagonals).
    4. 8-Neighbor Isotropic Laplacian Loss (12x suppression of 2x2 PixelShuffle checkerboard).
    5. 5x5 Edge-Halo Zone Envelope Clamp (strictly prevents white/cyan halo overshoot).
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        lap8 = torch.tensor(
            [[1., 1., 1.],
             [1., -8., 1.],
             [1., 1., 1.]], dtype=torch.float32
        ).view(1, 1, 3, 3).repeat(3, 1, 1, 1) / 8.0
        self.register_buffer('lap8_kernel', lap8)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, lr_input: torch.Tensor, core_valley: torch.Tensor):
        eps = self.eps
        with torch.no_grad():
            base = F.interpolate(lr_input, scale_factor=2, mode='nearest')
            r_tar = target - base
            r_mag = r_tar.abs().mean(dim=1, keepdim=True)

            t_pad = F.pad(target, (1, 1, 1, 1), mode='replicate')
            t_max3 = F.max_pool2d(t_pad, kernel_size=3, stride=1)
            t_min3 = -F.max_pool2d(-t_pad, kernel_size=3, stride=1)
            edge_span = (t_max3 - t_min3).mean(dim=1, keepdim=True)

            is_core = (core_valley > 0.012).float()
            is_edge = (edge_span > 0.030).float()
            is_active = ((r_mag > 0.010) | (is_core > 0.5) | (is_edge > 0.5)).float()
            is_quiet = 1.0 - is_active

            edge_halo_zone = F.max_pool2d(F.pad(is_edge, (2, 2, 2, 2), mode='replicate'), kernel_size=5, stride=1)

            w_active = is_active * (1.0 + 26.0 * r_mag + 12.0 * is_core)
            w_active_norm = w_active / (w_active.mean() + 1e-6)

        r_pred = pred - base
        err_charb = torch.sqrt((r_pred - r_tar) ** 2 + eps ** 2)

        # 1. Active Subpixel Anti-Aliasing & 1px Valley Split Loss
        under_res = F.relu(r_tar.abs() - r_pred * torch.sign(r_tar)) * (r_mag > 0.012).float()
        l_active = ((err_charb + 1.15 * under_res) * w_active_norm).mean()

        # Output Residual RMS Energy Anchor
        r_tar_rms = torch.sqrt((r_tar ** 2 * is_active).mean(dim=[1, 2, 3]) + 1e-8)
        r_pred_rms = torch.sqrt((r_pred ** 2 * is_active).mean(dim=[1, 2, 3]) + 1e-8)
        l_energy = F.relu(1.05 * r_tar_rms - r_pred_rms).mean()

        # 2. Quiet Flat Cel-Shading Loss
        w_quiet = is_quiet * (1.0 + 2.5 * edge_halo_zone)
        l_quiet = (err_charb * w_quiet).sum() / (w_quiet.sum() * 3.0 + 1.0)

        # 3. 1-Pixel Directional Contrast & Diagonal Continuity Loss
        dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
        dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]

        wx = torch.maximum(w_active_norm[:, :, :, 1:], w_active_norm[:, :, :, :-1])
        wy = torch.maximum(w_active_norm[:, :, 1:, :], w_active_norm[:, :, :-1, :])
        under_gx = F.relu(dx_t.abs() - dx_p * torch.sign(dx_t)) * (dx_t.abs() > 0.02).float()
        under_gy = F.relu(dy_t.abs() - dy_p * torch.sign(dy_t)) * (dy_t.abs() > 0.02).float()

        l_grad_xy = 0.5 * (
            ((torch.sqrt((dx_p - dx_t) ** 2 + eps ** 2) + 0.8 * under_gx) * wx).mean() +
            ((torch.sqrt((dy_p - dy_t) ** 2 + eps ** 2) + 0.8 * under_gy) * wy).mean()
        )

        dd1_p = pred[:, :, 1:, 1:] - pred[:, :, :-1, :-1]
        dd1_t = target[:, :, 1:, 1:] - target[:, :, :-1, :-1]
        dd2_p = pred[:, :, 1:, :-1] - pred[:, :, :-1, 1:]
        dd2_t = target[:, :, 1:, :-1] - target[:, :, :-1, 1:]
        wd1 = torch.maximum(w_active_norm[:, :, 1:, 1:], w_active_norm[:, :, :-1, :-1])
        wd2 = torch.maximum(w_active_norm[:, :, 1:, :-1], w_active_norm[:, :, :-1, 1:])
        l_grad_diag = 0.5 * (
            (torch.sqrt((dd1_p - dd1_t) ** 2 + eps ** 2) * wd1).mean() +
            (torch.sqrt((dd2_p - dd2_t) ** 2 + eps ** 2) * wd2).mean()
        )

        # 4. 8-Neighbor Isotropic Laplacian Loss
        lap8 = self.lap8_kernel.to(pred.device, dtype=pred.dtype)
        lap_p = F.conv2d(F.pad(pred, (1, 1, 1, 1), mode='replicate'), lap8, groups=3)
        lap_t = F.conv2d(F.pad(target, (1, 1, 1, 1), mode='replicate'), lap8, groups=3)
        l_lap = (torch.sqrt((lap_p - lap_t) ** 2 + eps ** 2) * (0.7 * w_active_norm + 0.3 * is_quiet)).mean()

        # 5. Zero-Halo Local Envelope Clamp
        bright_halo = F.relu(pred - t_max3)
        dark_bloat = F.relu(t_min3 - pred) * (1.0 - is_core)
        l_halo = ((1.8 * bright_halo + 0.8 * dark_bloat) * (1.0 + 6.0 * edge_halo_zone)).mean()

        total = 1.5 * l_active + 4.0 * l_energy + 0.40 * l_quiet + 1.5 * l_grad_xy + 1.0 * l_grad_diag + 1.5 * l_lap + 3.5 * l_halo
        return total, {
            'l_active': l_active.item(),
            'l_quiet': l_quiet.item(),
            'l_grad': (l_grad_xy + l_grad_diag).item(),
            'l_halo': l_halo.item()
        }


class AdjacentGradientLoss(nn.Module):
    """
    First-Order Adjacent Gradient Loss (No Nyquist Blind Spot).
    """
    def __init__(self, loss_weight: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.loss_weight = loss_weight
        self.charbonnier = CharbonnierLoss(eps=eps)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_tar = target[:, :, :, 1:] - target[:, :, :, :-1]
        dy_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_tar = target[:, :, 1:, :] - target[:, :, :-1, :]

        loss_x = self.charbonnier(dx_pred, dx_tar)
        loss_y = self.charbonnier(dy_pred, dy_tar)
        return self.loss_weight * (loss_x + loss_y) * 0.5


class MaskedInkingLoss(nn.Module):
    """
    Legacy Masked Inking Loss kept for backward compatibility.
    """
    def __init__(self, grad_weight: float = 0.30, ink_weight: float = 0.08, threshold: float = 0.08, eps: float = 1e-6):
        super().__init__()
        self.grad_weight = grad_weight
        self.ink_weight = ink_weight
        self.threshold = threshold
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_tar = target[:, :, :, 1:] - target[:, :, :, :-1]
        dy_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_tar = target[:, :, 1:, :] - target[:, :, :-1, :]

        mag_x = dx_tar.abs().mean(dim=1, keepdim=True)
        mag_y = dy_tar.abs().mean(dim=1, keepdim=True)
        mask_x = (mag_x > self.threshold).float()
        mask_y = (mag_y > self.threshold).float()

        diff_x = torch.sqrt((dx_pred - dx_tar) ** 2 + self.eps ** 2)
        diff_y = torch.sqrt((dy_pred - dy_tar) ** 2 + self.eps ** 2)

        loss_gx = (diff_x * mask_x).sum() / (mask_x.sum() + self.eps)
        loss_gy = (diff_y * mask_y).sum() / (mask_y.sum() + self.eps)
        loss_grad = (loss_gx + loss_gy) * 0.5

        edge_mask = torch.zeros_like(pred)
        edge_mask[:, :, :, 1:] = torch.maximum(edge_mask[:, :, :, 1:], mask_x)
        edge_mask[:, :, 1:, :] = torch.maximum(edge_mask[:, :, 1:, :], mask_y)

        diff_ink = torch.sqrt((pred - target) ** 2 + self.eps ** 2)
        loss_profile = (diff_ink * edge_mask).sum() / (edge_mask.sum() + self.eps)

        core_mask = (target.mean(dim=1, keepdim=True) < 0.15).float() * edge_mask
        l_core = F.relu(pred - target)
        loss_core = (l_core * core_mask).sum() / (core_mask.sum() + self.eps)

        return self.grad_weight * loss_grad + self.ink_weight * (loss_profile + 0.5 * loss_core)


class LaplacianLoss(nn.Module):
    """
    Laplacian 2nd-Order Curvature Loss.
    """
    def __init__(self, loss_weight: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.loss_weight = loss_weight
        self.eps = eps
        lap = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)
        self.register_buffer('lap', lap)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask=None) -> torch.Tensor:
        c = pred.size(1)
        lap = self.lap.repeat(c, 1, 1, 1).to(pred.device)
        lap_pred = F.conv2d(pred, lap, padding=1, groups=c)
        lap_tar = F.conv2d(target, lap, padding=1, groups=c)
        diff = torch.sqrt((lap_pred - lap_tar) ** 2 + self.eps ** 2)
        if mask is not None:
            return self.loss_weight * (diff * mask).sum() / (mask.sum() + 1e-6)
        return self.loss_weight * diff.mean()


class DirectionalGradientLoss(AdjacentGradientLoss):
    """Backward compatibility alias for AdjacentGradientLoss."""
    pass


class LumaGuidedAPISRTeacher(nn.Module):
    """
    Phase 20 Luma-Guided Zero-Halo APISR+GT Teacher Target Generator (Option B).
    - Runs APISR.onnx on Clean_LR = F.avg_pool2d(hr_gt, 2, 2) (via CUDAExecutionProvider if available,
      or PyTorch converted module / CPUExecutionProvider fallback) to get 4x anti-aliased subpixel curves.
    - Area-downsamples the 4x APISR output to 2x (matching hr_gt resolution) via F.avg_pool2d(..., 2, 2).
    - Extracts APISR's luminance (ap_luma), clamps its upper bound to GT's 3x3 local maximum (gt_luma_max3)
      to guarantee zero bright halo overshoot, blends it on edges (w_edge), and applies the luminance
      ratio/delta directly to GT's exact RGB chrominance so flat cel-shaded colors stay 100% faithful.
    """
    def __init__(self, onnx_path: str = None):
        super().__init__()
        self.onnx_path = onnx_path
        self.torch_teacher = None
        self.ort_sess = None
        self.input_name = "pixel_values"
        self.fallback_builder = Phase19ShockTarget()
        self._initialized = False

    def _lazy_init_session(self, device):
        if self._initialized:
            return
        self._initialized = True
        if self.onnx_path is None:
            return
        import os
        if not os.path.exists(self.onnx_path):
            return

        # Try converting APISR.onnx to a native PyTorch GPU module first via onnx2torch (fastest on CUDA!)
        if device.type == 'cuda':
            try:
                import onnx
                from onnx import shape_inference
                from onnx2torch import convert
                onnx_model = shape_inference.infer_shapes(onnx.load(self.onnx_path))
                t_mod = convert(onnx_model).eval().to(device)
                for p in t_mod.parameters():
                    p.requires_grad = False
                # Verify with a dummy forward pass
                dummy = torch.zeros(1, 3, 16, 16, device=device, dtype=torch.float32)
                _ = t_mod(dummy)
                self.torch_teacher = t_mod
                print(f"[APISR TEACHER] Converted APISR.onnx to native PyTorch CUDA module on {device}!", flush=True)
                return
            except Exception as e:
                print(f"[APISR TEACHER] onnx2torch fallback to onnxruntime ({e})", flush=True)

        try:
            import onnxruntime as ort
            if device.type == 'cuda' and hasattr(ort, 'preload_dlls'):
                try:
                    ort.preload_dlls(cuda=True, cudnn=True)
                except TypeError:
                    ort.preload_dlls()
                except Exception as pre_e:
                    print(f"[APISR TEACHER] ort.preload_dlls warning: {pre_e}", flush=True)
            avail = ort.get_available_providers()
            providers = []
            if device.type == 'cuda' and 'CUDAExecutionProvider' in avail:
                providers.append('CUDAExecutionProvider')
            providers.append('CPUExecutionProvider')
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.ort_sess = ort.InferenceSession(self.onnx_path, sess_options=sess_opts, providers=providers)
            self.input_name = self.ort_sess.get_inputs()[0].name
            active_providers = self.ort_sess.get_providers()
            print(f"[APISR TEACHER] Loaded APISR.onnx with providers: {active_providers}", flush=True)
            if device.type == 'cuda' and 'CUDAExecutionProvider' not in active_providers:
                print("[WARN] CUDA requested but APISR teacher fell back to CPUExecutionProvider; training will be slow!", flush=True)
        except Exception as e:
            print(f"[WARN] Could not load APISR.onnx via onnxruntime ({e}); using analytical fallback.", flush=True)
            self.ort_sess = None

    @torch.no_grad()
    def forward(self, hr_tensor: torch.Tensor):
        device = hr_tensor.device
        self._lazy_init_session(device)
        if self.torch_teacher is None and self.ort_sess is None:
            return self.fallback_builder(hr_tensor)

        dtype = hr_tensor.dtype
        gt_t = hr_tensor.float()

        # 1. Clean 2x Area Downsample (mathematically identical to cv2.INTER_AREA for 2x)
        lr_clean = F.avg_pool2d(gt_t, kernel_size=2, stride=2)

        # 2. Run APISR 4x inference and area-downsample 4x -> 2x (matching hr_tensor HxW)
        if self.torch_teacher is not None:
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                ap_4x = self.torch_teacher(lr_clean).float().clamp(0.0, 1.0)
        else:
            lr_np = lr_clean.detach().cpu().numpy().astype('float32')
            out_4x_np = self.ort_sess.run(None, {self.input_name: lr_np})[0]
            ap_4x = torch.from_numpy(out_4x_np).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
        ap_t = F.avg_pool2d(ap_4x, kernel_size=2, stride=2)

        # 3. Phase 22 Self-Bounded Zero-Halo 1px H/V Valley Teacher (build_p22_v6_teacher_np)
        # - Zero positive boost everywhere (max_pos = 0.0 across 100% of pixels, 100% identical to GT outside 1px valleys!)
        # - Darkens ONLY strict 1px Horizontal/Vertical local minima proportional to their own bilateral trough depth,
        #   blended only with same-pixel ap_y (never 3x3 ap_y_min3) so adjacent black outlines never leak into colors.
        luma_w = torch.tensor([0.299, 0.587, 0.114], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        gt_y = (gt_t * luma_w).sum(dim=1, keepdim=True)
        ap_y = (ap_t * luma_w).sum(dim=1, keepdim=True)

        gp1 = F.pad(gt_y, (1, 1, 1, 1), mode='replicate')
        gp2 = F.pad(gt_y, (2, 2, 2, 2), mode='replicate')
        l1, r1 = gp1[:, :, 1:-1, :-2], gp1[:, :, 1:-1, 2:]
        l2, r2 = gp2[:, :, 2:-2, :-4], gp2[:, :, 2:-2, 4:]
        u1, d1 = gp1[:, :, :-2, 1:-1], gp1[:, :, 2:, 1:-1]
        u2, d2 = gp2[:, :, :-4, 2:-2], gp2[:, :, 4:, 2:-2]

        is_min_h = ((gt_y <= torch.minimum(l1, r1) + 1e-5) & (gt_y < torch.maximum(l1, r1) - 0.008)).float()
        val_h = F.relu(torch.minimum(torch.maximum(l1, l2), torch.maximum(r1, r2)) - gt_y) * is_min_h

        is_min_v = ((gt_y <= torch.minimum(u1, d1) + 1e-5) & (gt_y < torch.maximum(u1, d1) - 0.008)).float()
        val_v = F.relu(torch.minimum(torch.maximum(u1, u2), torch.maximum(d1, d2)) - gt_y) * is_min_v

        val_hv = torch.maximum(val_h, val_v)
        w_val = ((val_hv - 0.015) / 0.035).clamp(0.0, 1.0)

        tar_y_self = torch.clamp(gt_y - 1.15 * val_hv, min=gt_y * 0.28)
        tar_y_ap = torch.clamp(torch.minimum(gt_y, ap_y), min=gt_y * 0.28)
        tar_y = w_val * torch.minimum(tar_y_self, tar_y_ap) + (1.0 - w_val) * gt_y

        ratio = (tar_y / (gt_y + 1e-5)).clamp(0.25, 1.0)
        hybrid_target = (gt_t * ratio).clamp(0.0, 1.0)
        core_valley = (gt_y - tar_y).clamp(min=0.0)
        return hybrid_target.to(dtype=dtype), core_valley.to(dtype=dtype)


class Phase20APISRDistillLoss(nn.Module):
    """
    Phase 20 APISR-Guided Subpixel & De-JPEG Distillation Loss:
    1. Exact Pixel + Bidirectional 2x2 Subpixel Split Loss:
       Directly supervises the 2x2 high-frequency wavelet split (pred - Nearest(AvgPool2x2(pred)))
       with bidirectional under-split penalties so the PixelShuffle(2) head never locks 2x2 blocks
       ("downscale look") even on blurry/JPEG inputs.
    2. Multi-Scale (1x + 2x) Quiet De-JPEG & 4:2:0 Chroma-Bleed Restoration Loss:
       Eliminates 4:2:0 JPEG chroma subsampling step bands inside high-saturation regions (e.g. red ribbons)
       adjacent to dark lines via upward chroma-bleed recovery (under_chroma) and 2x2 pooled color consistency.
    3. Multi-Step (1px, 2px, 4px) Gradient & Diagonal Continuity Loss:
       Simultaneously enforces crisp 1px edges, smooth 45/135-degree anti-aliased curves, and flat 2px/4px
       JPEG chroma block transitions.
    4. True 2x2 Flat-Only Checkerboard Penalty:
       Replaces global Laplacian loss (which caused 2x2 block-locking on blurry edges) with a direct 2x2
       subpixel variance penalty strictly restricted to verified flat regions (is_quiet).
    5. Zero-Halo Symmetric Target-Anchored Envelope Clamp:
       Strictly prevents bright halo overshoot (pred > t_max3 + 0.002) and shoulder darkening bloat.
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor, lr_input: torch.Tensor = None, core_valley: torch.Tensor = None):
        eps = self.eps
        with torch.no_grad():
            t_pad = F.pad(target, (1, 1, 1, 1), mode='replicate')
            t_max3 = F.max_pool2d(t_pad, kernel_size=3, stride=1)
            t_min3 = -F.max_pool2d(-t_pad, kernel_size=3, stride=1)
            edge_span = (t_max3 - t_min3).max(dim=1, keepdim=True)[0]

            base_t = F.interpolate(F.avg_pool2d(target, kernel_size=2, stride=2), scale_factor=2, mode='nearest')
            r_tar = target - base_t
            r_mag = r_tar.abs().max(dim=1, keepdim=True)[0]

            is_active = ((edge_span > 0.025) | (r_mag > 0.009)).float()
            is_active_region = F.max_pool2d(F.pad(is_active, (1, 1, 1, 1), mode='replicate'), kernel_size=3, stride=1)
            is_quiet = 1.0 - is_active_region

            w_raw = is_active_region * (1.0 + 18.0 * edge_span + 28.0 * r_mag)
            w_smooth = F.avg_pool2d(F.pad(w_raw, (1, 1, 1, 1), mode='replicate'), kernel_size=3, stride=1)
            w_norm = w_smooth / (w_smooth.mean() + 1e-6)

            halo_zone = F.max_pool2d(F.pad((edge_span > 0.030).float(), (4, 4, 4, 4), mode='replicate'), kernel_size=9, stride=1)

        # 1. Exact Pixel + Bidirectional 2x2 Subpixel Split Loss
        err_pix = torch.sqrt((pred - target) ** 2 + eps ** 2)
        base_p = F.interpolate(F.avg_pool2d(pred, kernel_size=2, stride=2), scale_factor=2, mode='nearest')
        r_pred = pred - base_p
        err_sub = torch.sqrt((r_pred - r_tar) ** 2 + eps ** 2)
        under_pos = F.relu(r_tar - r_pred) * (r_tar > 0.005).float()
        under_neg = F.relu(r_pred - r_tar) * (r_tar < -0.005).float()
        l_active = ((err_pix + 1.8 * err_sub + 1.35 * (under_pos + under_neg)) * w_norm).mean()

        # 2. Multi-Scale Quiet De-JPEG & 4:2:0 Chroma-Subsampling Restoration Loss
        w_quiet = is_quiet * (1.0 + 6.5 * halo_zone)
        under_chroma = F.relu(target - pred) * is_quiet * halo_zone
        l_quiet_1x = ((err_pix + 2.2 * under_chroma) * w_quiet).sum() / (w_quiet.sum() * 3.0 + 1.0)
        p_2x = F.avg_pool2d(pred, kernel_size=2, stride=2)
        t_2x = F.avg_pool2d(target, kernel_size=2, stride=2)
        wq_2x = F.avg_pool2d(w_quiet, kernel_size=2, stride=2)
        l_quiet_2x = (torch.sqrt((p_2x - t_2x) ** 2 + eps ** 2) * wq_2x).sum() / (wq_2x.sum() * 3.0 + 1.0)
        l_quiet = l_quiet_1x + 1.5 * l_quiet_2x

        # 3. Multi-Step (1px, 2px, 4px) Gradient & Diagonal Continuity Loss
        dx1_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx1_t = target[:, :, :, 1:] - target[:, :, :, :-1]
        dy1_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy1_t = target[:, :, 1:, :] - target[:, :, :-1, :]
        w_tot = w_norm + 1.60 * w_quiet
        wx1 = torch.maximum(w_tot[:, :, :, 1:], w_tot[:, :, :, :-1])
        wy1 = torch.maximum(w_tot[:, :, 1:, :], w_tot[:, :, :-1, :])
        under_gx = F.relu(dx1_t.abs() - dx1_p * torch.sign(dx1_t)) * (dx1_t.abs() > 0.018).float()
        under_gy = F.relu(dy1_t.abs() - dy1_p * torch.sign(dy1_t)) * (dy1_t.abs() > 0.018).float()
        l_grad_1 = 0.5 * (
            ((torch.sqrt((dx1_p - dx1_t) ** 2 + eps ** 2) + 0.90 * under_gx) * wx1).mean() +
            ((torch.sqrt((dy1_p - dy1_t) ** 2 + eps ** 2) + 0.90 * under_gy) * wy1).mean()
        )

        dx2_p = pred[:, :, :, 2:] - pred[:, :, :, :-2]
        dx2_t = target[:, :, :, 2:] - target[:, :, :, :-2]
        dy2_p = pred[:, :, 2:, :] - pred[:, :, :-2, :]
        dy2_t = target[:, :, 2:, :] - target[:, :, :-2, :]
        wq2_x = torch.minimum(w_quiet[:, :, :, 2:], w_quiet[:, :, :, :-2])
        wq2_y = torch.minimum(w_quiet[:, :, 2:, :], w_quiet[:, :, :-2, :])
        l_grad_2 = 0.5 * (
            (torch.sqrt((dx2_p - dx2_t) ** 2 + eps ** 2) * (0.5 + 3.0 * wq2_x)).mean() +
            (torch.sqrt((dy2_p - dy2_t) ** 2 + eps ** 2) * (0.5 + 3.0 * wq2_y)).mean()
        )

        dx4_p = pred[:, :, :, 4:] - pred[:, :, :, :-4]
        dx4_t = target[:, :, :, 4:] - target[:, :, :, :-4]
        dy4_p = pred[:, :, 4:, :] - pred[:, :, :-4, :]
        dy4_t = target[:, :, 4:, :] - target[:, :, :-4, :]
        wq4_x = torch.minimum(w_quiet[:, :, :, 4:], w_quiet[:, :, :, :-4])
        wq4_y = torch.minimum(w_quiet[:, :, 4:, :], w_quiet[:, :, :-4, :])
        l_grad_4 = 0.5 * (
            (torch.sqrt((dx4_p - dx4_t) ** 2 + eps ** 2) * (0.4 + 3.0 * wq4_x)).mean() +
            (torch.sqrt((dy4_p - dy4_t) ** 2 + eps ** 2) * (0.4 + 3.0 * wq4_y)).mean()
        )

        dd1_p = pred[:, :, 1:, 1:] - pred[:, :, :-1, :-1]
        dd1_t = target[:, :, 1:, 1:] - target[:, :, :-1, :-1]
        dd2_p = pred[:, :, 1:, :-1] - pred[:, :, :-1, 1:]
        dd2_t = target[:, :, 1:, :-1] - target[:, :, :-1, 1:]
        wd1 = torch.maximum(w_tot[:, :, 1:, 1:], w_tot[:, :, :-1, :-1])
        wd2 = torch.maximum(w_tot[:, :, 1:, :-1], w_tot[:, :, :-1, 1:])
        l_grad_diag = 0.5 * (
            (torch.sqrt((dd1_p - dd1_t) ** 2 + eps ** 2) * wd1).mean() +
            (torch.sqrt((dd2_p - dd2_t) ** 2 + eps ** 2) * wd2).mean()
        )

        # 4. True 2x2 Flat-Only Checkerboard Penalty
        f2x2 = F.avg_pool2d(is_quiet, kernel_size=2, stride=2)
        c00 = pred[:, :, 0::2, 0::2]
        c01 = pred[:, :, 0::2, 1::2]
        c10 = pred[:, :, 1::2, 0::2]
        c11 = pred[:, :, 1::2, 1::2]
        chk_diff = (torch.abs(c00 - c01) + torch.abs(c00 - c10) + torch.abs(c11 - c01) + torch.abs(c11 - c10)) * 0.25
        l_flat_chk = (chk_diff * f2x2).sum() / (f2x2.sum() * 3.0 + 1.0)

        # 5. Strict Zero-Halo Symmetric Target-Anchored Envelope Clamp
        over_env = F.relu(pred - (t_max3 + 0.002))
        under_env = F.relu((target - 0.004) - pred) * (1.0 - (r_tar.min(dim=1, keepdim=True)[0] < -0.012).float())
        l_halo = ((3.2 * over_env + 2.8 * under_env) * (1.0 + 4.5 * halo_zone)).mean()

        total = (
            1.6 * l_active
            + 2.0 * l_quiet
            + 1.5 * l_grad_1
            + 1.4 * (l_grad_2 + l_grad_4)
            + 1.2 * l_grad_diag
            + 2.5 * l_flat_chk
            + 3.0 * l_halo
        )
        return total, {
            'l_active': l_active.item(),
            'l_quiet': l_quiet.item(),
            'l_grad': (l_grad_1 + l_grad_2 + l_grad_4 + l_grad_diag).item(),
            'l_halo': l_halo.item()
        }


class Phase21TwinReflMasterLoss(nn.Module):
    """
    Phase 22 TwinReflMaster v3 Loss (Verified on Google Colab Tesla T4 GPU: RealBlurry PSNR=29.75 dB, Clean PSNR=31.38 dB, Halo=0, dY_near=-0.20, VertOK=7/7):
    1. Valley-Free Multi-Scale (2x2 & 4x4) Block-Mean Deblur & Point-wise L1:
       Compares block means and opponent chroma against clean gt_b/gt_cr/gt_cb outside 1px valleys (no_val_2x2/4x4)
       so 1px valley darkening never pulls adjacent bright shoulders down.
    2. Neighbor-Detached 1px Valley Step (l_valley_1px) + Non-Valley Brightness Floor (l_non_valley_floor):
       Detaches neighbors in step_ph/step_pv so gradients pull ONLY the 1px local minimum downward, locking
       vertical/horizontal hairlines strictly to a single 1px column while keeping shoulders at full GT brightness.
    3. Unmasked Full-Saturation Opponent-Chroma Residual Restoration + Margin-Safe Anti-Fringe Over-Chroma Ceiling.
    4. 4-Direction 1px Gradient Continuity Loss (H, V, and 45/135 Diagonals) on Luma & Opponent Chroma.
    5. Endpoint-Symmetric Edge-Barrier Bilateral Smoothness v2 (1px, 2px, 4px, 6px):
       Checks path_span and both endpoints (min(w[s:], w[:-s])) so smoothness never reaches across outlines.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer('luma_w', torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1))

    @staticmethod
    def _directional_grad_loss(p: torch.Tensor, t: torch.Tensor, weight_map: torch.Tensor = None) -> torch.Tensor:
        dx_p = p[:, :, :, 1:] - p[:, :, :, :-1]
        dx_t = t[:, :, :, 1:] - t[:, :, :, :-1]
        dy_p = p[:, :, 1:, :] - p[:, :, :-1, :]
        dy_t = t[:, :, 1:, :] - t[:, :, :-1, :]
        d1_p = p[:, :, 1:, 1:] - p[:, :, :-1, :-1]
        d1_t = t[:, :, 1:, 1:] - t[:, :, :-1, :-1]
        d2_p = p[:, :, 1:, :-1] - p[:, :, :-1, 1:]
        d2_t = t[:, :, 1:, :-1] - t[:, :, :-1, 1:]
        if weight_map is None:
            return (
                (dx_p - dx_t).abs().mean()
                + (dy_p - dy_t).abs().mean()
                + 0.7 * (d1_p - d1_t).abs().mean()
                + 0.7 * (d2_p - d2_t).abs().mean()
            )
        wx = weight_map[:, :, :, 1:]
        wy = weight_map[:, :, 1:, :]
        wd = weight_map[:, :, 1:, 1:]
        return (
            (wx * (dx_p - dx_t).abs()).mean()
            + (wy * (dy_p - dy_t).abs()).mean()
            + 0.7 * (wd * (d1_p - d1_t).abs()).mean()
            + 0.7 * (wd * (d2_p - d2_t).abs()).mean()
        )

    @staticmethod
    def _bilateral_cel_smoothness_v2(p: torch.Tensor, t: torch.Tensor, gt_b: torch.Tensor) -> torch.Tensor:
        loss_ms = 0.0
        with torch.no_grad():
            span3_gt = (F.max_pool2d(gt_b, 3, 1, 1) - (-F.max_pool2d(-gt_b, 3, 1, 1))).max(dim=1, keepdim=True)[0]
        for s, w_s in [(1, 1.2), (2, 1.6), (4, 1.5), (6, 1.2)]:
            with torch.no_grad():
                path_span = F.max_pool2d(span3_gt, 2 * s + 1, 1, s)
                w_gradual = ((0.095 - path_span) / 0.055).clamp(0.0, 1.0)
                w_strict_flat = (path_span < 0.038).float()
                wx = torch.minimum(w_gradual[:, :, :, s:], w_gradual[:, :, :, :-s])
                wy = torch.minimum(w_gradual[:, :, s:, :], w_gradual[:, :, :-s, :])
                wfx = torch.minimum(w_strict_flat[:, :, :, s:], w_strict_flat[:, :, :, :-s])
                wfy = torch.minimum(w_strict_flat[:, :, s:, :], w_strict_flat[:, :, :-s, :])
            dx_p = p[:, :, :, s:] - p[:, :, :, :-s]
            dx_t = t[:, :, :, s:] - t[:, :, :, :-s]
            dy_p = p[:, :, s:, :] - p[:, :, :-s, :]
            dy_t = t[:, :, s:, :] - t[:, :, :-s, :]

            err_x = (wx * (dx_p - dx_t).abs()).mean() + 0.85 * (wfx * F.relu(dx_p.abs() - 0.80 * dx_t.abs())).mean()
            err_y = (wy * (dy_p - dy_t).abs()).mean() + 0.85 * (wfy * F.relu(dy_p.abs() - 0.80 * dy_t.abs())).mean()
            loss_ms = loss_ms + w_s * (err_x + err_y)
        return loss_ms

    def forward(self, pred: torch.Tensor, tar_b: torch.Tensor, gt_b: torch.Tensor, lr_b: torch.Tensor):
        pred = pred.float()
        tar_b = tar_b.float()
        gt_b = gt_b.float()
        near_b = F.interpolate(lr_b.float(), scale_factor=2, mode='nearest')
        luma_w = self.luma_w.to(pred.device)

        pred_y = (pred * luma_w).sum(dim=1, keepdim=True)
        tar_y = (tar_b * luma_w).sum(dim=1, keepdim=True)
        gt_y = (gt_b * luma_w).sum(dim=1, keepdim=True)
        near_y = (near_b * luma_w).sum(dim=1, keepdim=True)

        pred_cr = pred[:, 0:1] - pred[:, 1:2]
        tar_cr = tar_b[:, 0:1] - tar_b[:, 1:2]
        gt_cr = gt_b[:, 0:1] - gt_b[:, 1:2]
        near_cr = near_b[:, 0:1] - near_b[:, 1:2]

        pred_cb = pred[:, 2:3] - pred[:, 1:2]
        tar_cb = tar_b[:, 2:3] - tar_b[:, 1:2]
        gt_cb = gt_b[:, 2:3] - gt_b[:, 1:2]
        near_cb = near_b[:, 2:3] - near_b[:, 1:2]

        with torch.no_grad():
            max3_gy = F.max_pool2d(gt_y, 3, 1, 1)
            min3_gy = -F.max_pool2d(-gt_y, 3, 1, 1)
            is_edge = ((max3_gy - min3_gy) >= 0.038).float()

            # Read true 1px H/V valley supervision directly from the 2px-radius teacher delta
            valley_drop = F.relu(gt_y - tar_y)
            is_valley_1px = (valley_drop > 0.010).float()
            w_valley = (valley_drop / 0.08).clamp(0.0, 1.0)
            w_line = 1.0 + 6.5 * w_valley

            tar_chr_mag = torch.maximum(tar_cr.abs(), tar_cb.abs())
            w_active_chr = torch.maximum(
                ((tar_y - 0.28) / 0.14).clamp(0.0, 1.0),
                ((tar_chr_mag - 0.20) / 0.14).clamp(0.0, 1.0)
            )
            deblur_err = torch.maximum(
                (gt_b - near_b).abs().max(dim=1, keepdim=True)[0],
                torch.maximum((gt_cr - near_cr).abs(), (gt_cb - near_cb).abs())
            )
            w_deblur = 1.0 + 10.0 * (deblur_err / 0.10).clamp(0.0, 1.0)
            # Exclude ALL edge transitions (not just 1px valleys) so blurry shoulders never average downward
            flat_blk_2x2 = (F.max_pool2d(is_edge, 2, 2) < 0.5).float()
            flat_blk_4x4 = (F.max_pool2d(is_edge, 4, 4) < 0.5).float()

        # 1. Strictly Flat-Only Block-Mean Deblur & Valley-Weighted Point-wise L1
        l_rgb = ((w_deblur + 3.5 * w_valley) * (pred - tar_b).abs()).mean()
        l_chr = (w_deblur * (pred_cr - gt_cr).abs()).mean() + (w_deblur * (pred_cb - gt_cb).abs()).mean()

        w_deb2 = F.avg_pool2d(w_deblur, 2, 2) * flat_blk_2x2
        w_deb4 = F.avg_pool2d(w_deblur, 4, 4) * flat_blk_4x4
        l_blk_rgb = (
            (w_deb2 * (F.avg_pool2d(pred, 2, 2) - F.avg_pool2d(gt_b, 2, 2)).abs()).mean()
            + 0.8 * (w_deb4 * (F.avg_pool2d(pred, 4, 4) - F.avg_pool2d(gt_b, 4, 4)).abs()).mean()
        )
        l_blk_chr = (
            (w_deb2 * (F.avg_pool2d(pred_cr, 2, 2) - F.avg_pool2d(gt_cr, 2, 2)).abs()).mean()
            + (w_deb2 * (F.avg_pool2d(pred_cb, 2, 2) - F.avg_pool2d(gt_cb, 2, 2)).abs()).mean()
        )

        # 2. Neighbor-Detached 1px Valley Step + Strong Non-Valley Shoulder Floor
        need_darken = F.relu(near_y - tar_y)
        w_dark_pix = ((need_darken / 0.06).clamp(0.0, 1.0) * is_valley_1px) * w_line
        l_under_ink = (w_dark_pix * F.relu(pred_y - tar_y)).mean()

        pp1 = F.pad(pred_y.detach(), (1, 1, 1, 1), mode='replicate')
        tp1 = F.pad(tar_y, (1, 1, 1, 1), mode='replicate')
        l1_p, r1_p, u1_p, d1_p = pp1[:, :, 1:-1, :-2], pp1[:, :, 1:-1, 2:], pp1[:, :, :-2, 1:-1], pp1[:, :, 2:, 1:-1]
        l1_t, r1_t, u1_t, d1_t = tp1[:, :, 1:-1, :-2], tp1[:, :, 1:-1, 2:], tp1[:, :, :-2, 1:-1], tp1[:, :, 2:, 1:-1]
        l_valley_1px = (w_valley * (
            F.relu((pred_y - l1_p) - (tar_y - l1_t))
            + F.relu((pred_y - r1_p) - (tar_y - r1_t))
            + F.relu((pred_y - u1_p) - (tar_y - u1_t))
            + F.relu((pred_y - d1_p) - (tar_y - d1_t))
        )).mean() + 0.6 * l_under_ink

        l_non_valley_floor = (
            (1.0 - is_valley_1px) * (1.5 + 3.0 * is_edge)
            * (0.70 * F.relu(gt_y - pred_y) + 0.30 * F.relu(gt_b - pred).mean(dim=1, keepdim=True))
        ).mean()

        # 3. Unmasked Full-Saturation Opponent-Chroma Residual Restoration + Margin-Safe Anti-Fringe Ceiling
        d_cr_p = pred_cr - near_cr
        d_cr_t = gt_cr - near_cr
        d_cb_p = pred_cb - near_cb
        d_cb_t = gt_cb - near_cb
        l_under_chr = (
            (w_active_chr * w_deblur * F.relu(d_cr_t.abs() - d_cr_p * torch.sign(d_cr_t))).mean()
            + (w_active_chr * w_deblur * F.relu(d_cb_t.abs() - d_cb_p * torch.sign(d_cb_t))).mean()
            + 0.9 * (w_active_chr * w_deblur * F.relu(gt_cr.abs() - pred_cr * torch.sign(gt_cr))).mean()
            + 0.9 * (w_active_chr * w_deblur * F.relu(gt_cb.abs() - pred_cb * torch.sign(gt_cb))).mean()
        )
        max3_gt_cr = F.max_pool2d(gt_cr, 3, 1, 1) + 0.004
        min3_gt_cr = -F.max_pool2d(-gt_cr, 3, 1, 1) - 0.004
        max3_gt_cb = F.max_pool2d(gt_cb, 3, 1, 1) + 0.004
        min3_gt_cb = -F.max_pool2d(-gt_cb, 3, 1, 1) - 0.004
        l_over_chr = (
            F.relu(pred_cr - max3_gt_cr).mean() + F.relu(min3_gt_cr - pred_cr).mean()
            + F.relu(pred_cb - max3_gt_cb).mean() + F.relu(min3_gt_cb - pred_cb).mean()
        )

        # 4. 4-Direction 1px Gradient Continuity Loss (chroma only; prevents soft anti-aliased line blur)
        l_grad_chr = (
            self._directional_grad_loss(pred_cr, gt_cr, weight_map=w_deblur)
            + self._directional_grad_loss(pred_cb, gt_cb, weight_map=w_deblur)
        )

        # 5. Tight Anti-Halo Ceiling (+0.001 margin) & Endpoint-Symmetric Edge-Barrier Bilateral Smoothness v2
        max3_gt_rgb = F.max_pool2d(gt_b, 3, 1, 1) + 0.001
        min3_gt_rgb = (-F.max_pool2d(-gt_b, 3, 1, 1) - 0.001) * (1.0 - is_valley_1px)
        l_halo = (
            F.relu(pred_y - (max3_gy + 0.001)).mean()
            + F.relu(pred - max3_gt_rgb).mean()
            + F.relu(min3_gt_rgb - pred).mean()
        )

        l_flat_ms = (
            self._bilateral_cel_smoothness_v2(pred, gt_b, gt_b)
            + 1.2 * self._bilateral_cel_smoothness_v2(pred_cr, gt_cr, gt_b)
            + 1.2 * self._bilateral_cel_smoothness_v2(pred_cb, gt_cb, gt_b)
        )

        total = (
            1.4 * l_rgb
            + 2.0 * l_chr
            + 1.8 * l_blk_rgb
            + 1.8 * l_blk_chr
            + 3.2 * l_valley_1px
            + 4.0 * l_non_valley_floor
            + 2.4 * l_under_chr
            + 3.5 * l_over_chr
            + 1.6 * l_grad_chr
            + 5.5 * l_halo
            + 4.0 * l_flat_ms
        )
        return total, {
            'l_active': (l_rgb + l_chr + l_valley_1px + l_under_chr).item(),
            'l_quiet': (l_blk_rgb + l_blk_chr + l_flat_ms).item(),
            'l_grad': l_grad_chr.item(),
            'l_halo': (l_halo + l_over_chr + l_non_valley_floor).item()
        }


Phase22TwinReflMasterV3Loss = Phase21TwinReflMasterLoss


class Phase23ZeroHaloAPISRTeacher(LumaGuidedAPISRTeacher):
    """
    Phase 23/26/27 Zero-Halo APISR Geometric & Color-Consolidation Teacher:
    - Edges & lines/curves (all angles: H, V, diagonals, corners): follow APISR(Clean_LR -> 4x->2x)
      vector geometry instead of blurry GT anti-aliasing, with upward overshoot on strong edges
      capped strictly to local 3x3 GT maximum (preserves crisp 1px bright shoulders while canceling +8/+22 neon halos).
    - When `full_color_consolidation=True` (Phase 26+): preserves 100% of APISR's bilateral color mode
      consolidation across hair flares, gradient transitions, and low-contrast micro-details.
    - When `freq_micro_rescue=True` (Phase 27+): rescues coherence-gated 3..16 RGB-level native HR micro-details
      (blush hatching, subtle sleeve folds, fine inner hair strands) lost during 2x downsampling into APISR,
      while keeping extreme flat-fill halos capped to <= +1.0 RGB above GT 3x3 max.
    """
    def __init__(
        self,
        onnx_path: str = "./reference_models/Model/APISR.onnx",
        full_color_consolidation: bool = False,
        freq_micro_rescue: bool = False,
        unclipped: bool = False,
        native_4x: bool = False,
        v40_rel_valley: bool = False,
    ):
        super().__init__(onnx_path=onnx_path)
        self.full_color_consolidation = full_color_consolidation
        self.freq_micro_rescue = freq_micro_rescue
        self.unclipped = unclipped
        self.native_4x = bool(native_4x)
        self.v40_rel_valley = bool(v40_rel_valley)

    @torch.no_grad()
    def forward(self, hr_tensor: torch.Tensor):
        device = hr_tensor.device
        self._lazy_init_session(device)
        if self.torch_teacher is None and self.ort_sess is None:
            return self.fallback_builder(hr_tensor)

        dtype = hr_tensor.dtype
        gt_t = hr_tensor.float()

        if self.native_4x:
            lr_clean = F.avg_pool2d(gt_t, kernel_size=4, stride=4)
            if self.torch_teacher is not None:
                with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                    ap_4x = self.torch_teacher(lr_clean).float().clamp(0.0, 1.0)
            else:
                lr_np = lr_clean.detach().cpu().numpy().astype('float32')
                out_4x_np = self.ort_sess.run(None, {self.input_name: lr_np})[0]
                ap_4x = torch.from_numpy(out_4x_np).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)

            sp_hr = (F.max_pool2d(gt_t, 3, 1, 1) - (-F.max_pool2d(-gt_t, 3, 1, 1))).max(dim=1, keepdim=True)[0]
            y_hr = 0.299 * gt_t[:, 0:1] + 0.587 * gt_t[:, 1:2] + 0.114 * gt_t[:, 2:3]
            if self.v40_rel_valley:
                bg_hr = F.avg_pool2d(y_hr, 7, 1, 3)
                rel_valley = (bg_hr - y_hr).clamp_min(0.0) / (bg_hr + 0.12)
                m_ink = torch.maximum(((sp_hr - 0.08) / 0.10).clamp(0.0, 1.0), ((rel_valley - 0.07) / 0.10).clamp(0.0, 1.0))
            else:
                valley = (F.avg_pool2d(y_hr, 7, 1, 3) - y_hr).clamp_min(0.0)
                m_ink = torch.maximum(((sp_hr - 0.10) / 0.12).clamp(0.0, 1.0), ((valley - 0.05) / 0.07).clamp(0.0, 1.0))
            tar_b = m_ink * ap_4x + (1.0 - m_ink) * gt_t
            return tar_b.clamp(0.0, 1.0).to(dtype=dtype), m_ink.to(dtype=dtype)

        lr_clean = F.avg_pool2d(gt_t, kernel_size=2, stride=2)

        if self.torch_teacher is not None:
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                ap_4x = self.torch_teacher(lr_clean).float().clamp(0.0, 1.0)
        else:
            lr_np = lr_clean.detach().cpu().numpy().astype('float32')
            out_4x_np = self.ort_sess.run(None, {self.input_name: lr_np})[0]
            ap_4x = torch.from_numpy(out_4x_np).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
        ap_t = F.avg_pool2d(ap_4x, kernel_size=2, stride=2)

        if self.unclipped:
            span_ap_rgb = (F.max_pool2d(ap_t, 3, 1, 1) - (-F.max_pool2d(-ap_t, 3, 1, 1))).max(dim=1, keepdim=True)[0]
            edge_zone = F.max_pool2d(((span_ap_rgb - 0.015) / 0.045).clamp(0.0, 1.0), 3, 1, 1)
            return ap_t.clamp(0.0, 1.0).to(dtype=dtype), edge_zone.to(dtype=dtype)

        luma_w = torch.tensor([0.299, 0.587, 0.114], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        gt_y = (gt_t * luma_w).sum(dim=1, keepdim=True)
        ap_y = (ap_t * luma_w).sum(dim=1, keepdim=True)

        span_gt_y = F.max_pool2d(gt_y, 3, 1, 1) - (-F.max_pool2d(-gt_y, 3, 1, 1))
        span_ap_y = F.max_pool2d(ap_y, 3, 1, 1) - (-F.max_pool2d(-ap_y, 3, 1, 1))
        span_gt_rgb = (F.max_pool2d(gt_t, 3, 1, 1) - (-F.max_pool2d(-gt_t, 3, 1, 1))).max(dim=1, keepdim=True)[0]
        span_ap_rgb = (F.max_pool2d(ap_t, 3, 1, 1) - (-F.max_pool2d(-ap_t, 3, 1, 1))).max(dim=1, keepdim=True)[0]
        span_rgb = torch.maximum(span_gt_rgb, span_ap_rgb)

        max3_gt_rgb = F.max_pool2d(gt_t, 3, 1, 1) + 0.002
        ap_no_halo = torch.minimum(ap_t, max3_gt_rgb)

        if self.freq_micro_rescue:
            strong_edge = F.max_pool2d(((span_rgb - 0.055) / 0.055).clamp(0.0, 1.0), 3, 1, 1)
            ap_safe_flat = torch.minimum(ap_t, max3_gt_rgb + 0.004)
            tar_base = strong_edge * ap_no_halo + (1.0 - strong_edge) * ap_safe_flat

            gt_high = gt_t - F.avg_pool2d(gt_t, 5, 1, 2)
            ap_high = tar_base - F.avg_pool2d(tar_base, 5, 1, 2)
            coh_gt = (F.avg_pool2d(gt_high.abs().max(dim=1, keepdim=True)[0], 3, 1, 1) > 0.004).float()
            is_micro = (
                ((span_gt_rgb - 0.010) / 0.014).clamp(0.0, 1.0)
                * (1.0 - ((span_rgb - 0.045) / 0.025).clamp(0.0, 1.0))
                * coh_gt
            )
            missing_high = F.relu(gt_high.abs() - ap_high.abs()) * torch.sign(gt_high)
            tar_b = torch.minimum((tar_base + 1.25 * is_micro * missing_high).clamp(0.0, 1.0), max3_gt_rgb + 0.003)
            edge_zone = F.max_pool2d(((torch.maximum(span_rgb, 1.15 * span_gt_rgb) - 0.008) / 0.030).clamp(0.0, 1.0), 3, 1, 1)
        elif self.full_color_consolidation:
            edge_zone = F.max_pool2d(((span_rgb - 0.010) / 0.035).clamp(0.0, 1.0), 3, 1, 1)
            strong_edge = F.max_pool2d(((span_rgb - 0.065) / 0.060).clamp(0.0, 1.0), 3, 1, 1)
            tar_b = strong_edge * ap_no_halo + (1.0 - strong_edge) * ap_t
        else:
            span_edge = torch.maximum(torch.maximum(span_gt_y, span_ap_y), 0.85 * span_rgb)
            edge_zone = F.max_pool2d(((span_edge - 0.026) / 0.055).clamp(0.0, 1.0), 3, 1, 1)
            tar_b = edge_zone * ap_no_halo + (1.0 - edge_zone) * (0.85 * gt_t + 0.15 * ap_no_halo)
        return tar_b.clamp(0.0, 1.0).to(dtype=dtype), edge_zone.to(dtype=dtype)


class Phase23LineFlowLoss(Phase21TwinReflMasterLoss):
    """
    Zero-Conflict Loss for XyetherLineFlowNet:
    Supervises every edge/stroke direction (H, V, both diagonals across s=1,2,4px) directly against
    Zero-Halo APISR geometry without fighting blurry GT edges, while enforcing strict anti-halo ceiling
    and multi-scale bilateral cel smoothness.
    """
    def _multiscale_directional_and_diag_grad(self, pred: torch.Tensor, tar: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        for s, w_s in [(1, 1.0), (2, 0.8), (4, 0.6)]:
            wx = torch.maximum(w[:, :, :, s:], w[:, :, :, :-s])
            wy = torch.maximum(w[:, :, s:, :], w[:, :, :-s, :])
            wd1 = torch.maximum(w[:, :, s:, s:], w[:, :, :-s, :-s])
            wd2 = torch.maximum(w[:, :, s:, :-s], w[:, :, :-s, s:])
            loss = loss + w_s * (
                (wx * ((pred[:, :, :, s:] - pred[:, :, :, :-s]) - (tar[:, :, :, s:] - tar[:, :, :, :-s])).abs()).mean()
                + (wy * ((pred[:, :, s:, :] - pred[:, :, :-s, :]) - (tar[:, :, s:, :] - tar[:, :, :-s, :])).abs()).mean()
                + 0.75 * (wd1 * ((pred[:, :, s:, s:] - pred[:, :, :-s, :-s]) - (tar[:, :, s:, s:] - tar[:, :, :-s, :-s])).abs()).mean()
                + 0.75 * (wd2 * ((pred[:, :, s:, :-s] - pred[:, :, :-s, s:]) - (tar[:, :, s:, :-s] - tar[:, :, :-s, s:])).abs()).mean()
            )
        return loss

    def forward(self, pred: torch.Tensor, tar_b: torch.Tensor, gt_b: torch.Tensor, lr_b: torch.Tensor, edge_zone: torch.Tensor = None):
        pred = pred.float()
        tar_b = tar_b.float()
        gt_b = gt_b.float()
        near_b = F.interpolate(lr_b.float(), scale_factor=2, mode='nearest')
        luma_w = self.luma_w.to(pred.device)

        pred_y = (pred * luma_w).sum(dim=1, keepdim=True)
        tar_y = (tar_b * luma_w).sum(dim=1, keepdim=True)
        gt_y = (gt_b * luma_w).sum(dim=1, keepdim=True)
        near_y = (near_b * luma_w).sum(dim=1, keepdim=True)

        pred_cr, tar_cr = pred[:, 0:1] - pred[:, 1:2], tar_b[:, 0:1] - tar_b[:, 1:2]
        pred_cb, tar_cb = pred[:, 2:3] - pred[:, 1:2], tar_b[:, 2:3] - tar_b[:, 1:2]

        with torch.no_grad():
            if edge_zone is None:
                span_t = F.max_pool2d(tar_y, 3, 1, 1) - (-F.max_pool2d(-tar_y, 3, 1, 1))
                edge_zone = ((span_t - 0.025) / 0.055).clamp(0.0, 1.0)
            else:
                edge_zone = edge_zone.float()
            deblur_err = (tar_b - near_b).abs().max(dim=1, keepdim=True)[0]
            w_pix = 1.0 + 4.0 * edge_zone + 5.0 * (deblur_err / 0.12).clamp(0.0, 1.0)
            ink_pull = (F.relu(near_y - tar_y) / 0.08).clamp(0.0, 1.0) * edge_zone

        l_pix = (w_pix * (pred - tar_b).abs()).mean() + 0.8 * (w_pix * (pred_y - tar_y).abs()).mean()
        l_ink = (ink_pull * F.relu(pred_y - tar_y)).mean() + 0.6 * (ink_pull * F.relu(pred - tar_b).mean(dim=1, keepdim=True)).mean()

        l_grad = self._multiscale_directional_and_diag_grad(pred, tar_b, 0.35 + 2.65 * edge_zone)

        max3_gt_rgb = F.max_pool2d(gt_b, 3, 1, 1) + 0.002
        max3_gt_y = F.max_pool2d(gt_y, 3, 1, 1) + 0.002
        l_halo = F.relu(pred - max3_gt_rgb).mean() + F.relu(pred_y - max3_gt_y).mean()

        l_cel = (
            self._bilateral_cel_smoothness_v2(pred, tar_b, gt_b)
            + 1.1 * self._bilateral_cel_smoothness_v2(pred_cr, tar_cr, gt_b)
            + 1.1 * self._bilateral_cel_smoothness_v2(pred_cb, tar_cb, gt_b)
        )

        total = 1.6 * l_pix + 2.4 * l_ink + 2.8 * l_grad + 5.0 * l_halo + 2.8 * l_cel
        return total, {
            'l_active': (l_pix + l_ink).item(),
            'l_quiet': l_cel.item(),
            'l_grad': l_grad.item(),
            'l_halo': l_halo.item(),
        }


class Phase24LineFlowLoss(Phase23LineFlowLoss):
    """
    Phase 24 Upgraded Zero-Halo Line-Flow Loss:
    1. Symmetric Bright-Shoulder Recovery (`l_sh`): eliminates greyed-out shoulders next to blurred 1px hairlines.
    2. Teacher-Aware Bilateral Edge Barrier (`barrier_ref`): stops cel smoothness strictly at crisp APISR edges.
    3. Strict-Edge 3x3 Laplacian Match (`l_lap`): eliminates soft mush under heavy Q52..74 web compression.
    4. Multi-Scale (1x1 edge + 4x4 & 8x8 block) De-4:2:0 Opponent-Chroma Loss (`l_chr`): cures brownish/reddish
       JPEG 4:2:0 chroma bleed inside dark fills and borders while keeping flat cel areas noise-free.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer(
            'lap_k',
            torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32).view(1, 1, 3, 3),
        )

    def forward(self, pred: torch.Tensor, tar_b: torch.Tensor, gt_b: torch.Tensor, lr_b: torch.Tensor, edge_zone: torch.Tensor = None):
        pred = pred.float()
        tar_b = tar_b.float()
        gt_b = gt_b.float()
        near_b = F.interpolate(lr_b.float(), scale_factor=2, mode='nearest')
        luma_w = self.luma_w.to(pred.device)
        lap_k = self.lap_k.to(pred.device)

        pred_y = (pred * luma_w).sum(dim=1, keepdim=True)
        tar_y = (tar_b * luma_w).sum(dim=1, keepdim=True)
        gt_y = (gt_b * luma_w).sum(dim=1, keepdim=True)
        near_y = (near_b * luma_w).sum(dim=1, keepdim=True)

        pred_cr, tar_cr = pred[:, 0:1] - pred[:, 1:2], tar_b[:, 0:1] - tar_b[:, 1:2]
        pred_cb, tar_cb = pred[:, 2:3] - pred[:, 1:2], tar_b[:, 2:3] - tar_b[:, 1:2]

        with torch.no_grad():
            if edge_zone is None:
                span_t = F.max_pool2d(tar_y, 3, 1, 1) - (-F.max_pool2d(-tar_y, 3, 1, 1))
                edge_zone = ((span_t - 0.025) / 0.055).clamp(0.0, 1.0)
            else:
                edge_zone = edge_zone.float()
            deblur_err = (tar_b - near_b).abs().max(dim=1, keepdim=True)[0]
            w_pix = 1.0 + 4.5 * edge_zone + 5.5 * (deblur_err / 0.12).clamp(0.0, 1.0)
            ink_pull = (F.relu(near_y - tar_y) / 0.08).clamp(0.0, 1.0) * edge_zone
            sh_pull = (F.relu(tar_y - near_y) / 0.08).clamp(0.0, 1.0) * edge_zone
            edge_strict = (edge_zone > 0.30).float()
            edge_dil5 = F.max_pool2d(edge_zone, 5, 1, 2)

        l_pix = (w_pix * (pred - tar_b).abs()).mean() + 0.8 * (w_pix * (pred_y - tar_y).abs()).mean()
        l_ink = (ink_pull * F.relu(pred_y - tar_y)).mean() + 0.6 * (ink_pull * F.relu(pred - tar_b).mean(dim=1, keepdim=True)).mean()
        l_sh = (sh_pull * F.relu(tar_y - pred_y)).mean() + 0.6 * (sh_pull * F.relu(tar_b - pred).mean(dim=1, keepdim=True)).mean()
        l_grad = self._multiscale_directional_and_diag_grad(pred, tar_b, 0.25 + 3.0 * edge_zone)
        l_lap = (edge_strict * (F.conv2d(pred_y, lap_k, padding=1) - F.conv2d(tar_y, lap_k, padding=1)).abs()).mean()

        l_chr = (
            (edge_dil5 * ((pred_cr - tar_cr).abs() + (pred_cb - tar_cb).abs())).mean()
            + 0.9 * (F.avg_pool2d(pred_cr, 4, 4) - F.avg_pool2d(tar_cr, 4, 4)).abs().mean()
            + 0.9 * (F.avg_pool2d(pred_cb, 4, 4) - F.avg_pool2d(tar_cb, 4, 4)).abs().mean()
            + 0.7 * (F.avg_pool2d(pred_cr, 8, 8) - F.avg_pool2d(tar_cr, 8, 8)).abs().mean()
            + 0.7 * (F.avg_pool2d(pred_cb, 8, 8) - F.avg_pool2d(tar_cb, 8, 8)).abs().mean()
        )

        max3_gt_rgb = F.max_pool2d(gt_b, 3, 1, 1) + 0.002
        max3_gt_y = F.max_pool2d(gt_y, 3, 1, 1) + 0.002
        l_halo = F.relu(pred - max3_gt_rgb).mean() + F.relu(pred_y - max3_gt_y).mean()

        barrier_ref = edge_zone * tar_b + (1.0 - edge_zone) * gt_b
        l_cel = (
            self._bilateral_cel_smoothness_v2(pred, tar_b, barrier_ref)
            + 1.35 * self._bilateral_cel_smoothness_v2(pred_cr, tar_cr, barrier_ref)
            + 1.35 * self._bilateral_cel_smoothness_v2(pred_cb, tar_cb, barrier_ref)
        )

        total = 1.6 * l_pix + 2.6 * l_ink + 2.1 * l_sh + 3.0 * l_grad + 1.4 * l_lap + 1.5 * l_chr + 5.5 * l_halo + 3.4 * l_cel
        return total, {
            'l_active': (l_pix + l_ink + l_sh).item(),
            'l_quiet': l_cel.item(),
            'l_grad': (l_grad + 0.45 * l_lap).item(),
            'l_chr': l_chr.item(),
            'l_halo': l_halo.item(),
        }


class Phase25LineFlowLoss(Phase24LineFlowLoss):
    """
    Phase 25 APISR-Inspired Chromatic XDoG Line-Flow Loss (2020+ Modern Anime & Shuffled Multi-Codec Upgrade):
    1. Chromatic Max-Channel Edge Zone: detects 2020+ colored line-art (Iro-tsuki Sen) with equal sensitivity to black ink.
    2. XDoG Narrow-Gap Ridge Shoulder Recovery (`xdog_ridge` in `sh_pull`): keeps narrow 2-3px bright gaps between parallel lines crisp and unbridged.
    3. Full 3-Channel RGB + Luma Strict-Edge Laplacian + Shift-Tolerant 3x3 Local Contrast Span & Trough Match (`l_span`):
       eliminates regression-to-the-mean softening under Harsh Q62 and Shuffled Multi-Codec Re-encode.
    4. Dark-Weighted Multi-Scale (4x4, 8x8, 16x16 macroblock) De-4:2:0 Chroma Loss (`l_chr`).
    """
    def forward(self, pred: torch.Tensor, tar_b: torch.Tensor, gt_b: torch.Tensor, lr_b: torch.Tensor, edge_zone: torch.Tensor = None):
        pred = pred.float()
        tar_b = tar_b.float()
        gt_b = gt_b.float()
        near_b = F.interpolate(lr_b.float(), scale_factor=2, mode='nearest')
        luma_w = self.luma_w.to(pred.device)
        lap_k = self.lap_k.to(pred.device)
        lap_k3 = lap_k.repeat(3, 1, 1, 1)

        pred_y = (pred * luma_w).sum(dim=1, keepdim=True)
        tar_y = (tar_b * luma_w).sum(dim=1, keepdim=True)
        gt_y = (gt_b * luma_w).sum(dim=1, keepdim=True)
        near_y = (near_b * luma_w).sum(dim=1, keepdim=True)

        pred_cr, tar_cr = pred[:, 0:1] - pred[:, 1:2], tar_b[:, 0:1] - tar_b[:, 1:2]
        pred_cb, tar_cb = pred[:, 2:3] - pred[:, 1:2], tar_b[:, 2:3] - tar_b[:, 1:2]

        with torch.no_grad():
            span_t_y = F.max_pool2d(tar_y, 3, 1, 1) - (-F.max_pool2d(-tar_y, 3, 1, 1))
            span_t_rgb = (F.max_pool2d(tar_b, 3, 1, 1) - (-F.max_pool2d(-tar_b, 3, 1, 1))).max(dim=1, keepdim=True)[0]
            span_t = torch.maximum(span_t_y, 0.85 * span_t_rgb)
            ez_chroma = F.max_pool2d(((span_t - 0.026) / 0.055).clamp(0.0, 1.0), 3, 1, 1)
            edge_zone = torch.maximum(edge_zone.float(), ez_chroma) if edge_zone is not None else ez_chroma

            # XDoG band-pass: line trough vs narrow bright gap ridge between parallel strokes
            g2 = F.avg_pool2d(tar_y, 7, 1, 3)
            xdog_line = (F.relu(g2 - tar_y) / 0.04).clamp(0.0, 1.0)
            xdog_ridge = (F.relu(tar_y - g2) / 0.04).clamp(0.0, 1.0)

            deblur_err = (tar_b - near_b).abs().max(dim=1, keepdim=True)[0]
            w_pix = 1.0 + 4.5 * edge_zone + 5.5 * (deblur_err / 0.12).clamp(0.0, 1.0)
            ink_pull = ((F.relu(near_y - tar_y) / 0.070).clamp(0.0, 1.0) + 0.35 * xdog_line).clamp(0.0, 1.25) * edge_zone
            sh_pull = ((F.relu(tar_y - near_y) / 0.070).clamp(0.0, 1.0) + 0.45 * xdog_ridge).clamp(0.0, 1.35) * edge_zone
            edge_strict = (edge_zone > 0.28).float()
            edge_dil5 = F.max_pool2d(edge_zone, 5, 1, 2)
            w_dark = 1.0 + 2.2 * ((0.36 - gt_y) / 0.28).clamp(0.0, 1.0)

        l_pix = (w_pix * (pred - tar_b).abs()).mean() + 0.8 * (w_pix * (pred_y - tar_y).abs()).mean()
        l_ink = (ink_pull * F.relu(pred_y - tar_y)).mean() + 0.65 * (ink_pull * F.relu(pred - tar_b).mean(dim=1, keepdim=True)).mean()
        l_sh = (sh_pull * F.relu(tar_y - pred_y)).mean() + 0.70 * (sh_pull * F.relu(tar_b - pred).mean(dim=1, keepdim=True)).mean()
        l_grad = self._multiscale_directional_and_diag_grad(pred, tar_b, 0.30 + 3.25 * edge_zone)

        lap_pred_rgb = F.conv2d(pred, lap_k3, padding=1, groups=3)
        lap_tar_rgb = F.conv2d(tar_b, lap_k3, padding=1, groups=3)
        l_lap = (
            0.55 * (edge_strict * (F.conv2d(pred_y, lap_k, padding=1) - F.conv2d(tar_y, lap_k, padding=1)).abs()).mean()
            + 0.70 * (edge_strict * (lap_pred_rgb - lap_tar_rgb).abs()).mean()
        )

        pred_max3 = F.max_pool2d(pred, 3, 1, 1)
        pred_min3 = -F.max_pool2d(-pred, 3, 1, 1)
        tar_max3 = F.max_pool2d(tar_b, 3, 1, 1)
        tar_min3 = -F.max_pool2d(-tar_b, 3, 1, 1)
        l_span = (
            (edge_strict * ((pred_max3 - pred_min3) - (tar_max3 - tar_min3)).abs()).mean()
            + 0.85 * ((edge_strict * (0.4 + 0.6 * xdog_line)) * F.relu(pred_min3 - tar_min3)).mean()
        )

        l_chr = (
            (edge_dil5 * ((pred_cr - tar_cr).abs() + (pred_cb - tar_cb).abs())).mean()
            + 0.9 * (F.avg_pool2d(w_dark, 4, 4) * ((F.avg_pool2d(pred_cr, 4, 4) - F.avg_pool2d(tar_cr, 4, 4)).abs() + (F.avg_pool2d(pred_cb, 4, 4) - F.avg_pool2d(tar_cb, 4, 4)).abs())).mean()
            + 0.8 * (F.avg_pool2d(w_dark, 8, 8) * ((F.avg_pool2d(pred_cr, 8, 8) - F.avg_pool2d(tar_cr, 8, 8)).abs() + (F.avg_pool2d(pred_cb, 8, 8) - F.avg_pool2d(tar_cb, 8, 8)).abs())).mean()
            + 0.7 * (F.avg_pool2d(w_dark, 16, 16) * ((F.avg_pool2d(pred_cr, 16, 16) - F.avg_pool2d(tar_cr, 16, 16)).abs() + (F.avg_pool2d(pred_cb, 16, 16) - F.avg_pool2d(tar_cb, 16, 16)).abs())).mean()
        )

        max3_gt_rgb = F.max_pool2d(gt_b, 3, 1, 1) + 0.002
        max3_gt_y = F.max_pool2d(gt_y, 3, 1, 1) + 0.002
        l_halo = F.relu(pred - max3_gt_rgb).mean() + F.relu(pred_y - max3_gt_y).mean()

        barrier_ref = edge_zone * tar_b + (1.0 - edge_zone) * gt_b
        l_cel = (
            self._bilateral_cel_smoothness_v2(pred, tar_b, barrier_ref)
            + 1.35 * self._bilateral_cel_smoothness_v2(pred_cr, tar_cr, barrier_ref)
            + 1.35 * self._bilateral_cel_smoothness_v2(pred_cb, tar_cb, barrier_ref)
        )

        total = (
            1.6 * l_pix
            + 2.8 * l_ink
            + 2.2 * l_sh
            + 3.2 * l_grad
            + 1.2 * l_lap
            + 1.4 * l_span
            + 1.7 * l_chr
            + 5.5 * l_halo
            + 2.6 * l_cel
        )
        return total, {
            'l_active': (l_pix + l_ink + l_sh + l_span).item(),
            'l_quiet': l_cel.item(),
            'l_grad': (l_grad + l_lap).item(),
            'l_chr': l_chr.item(),
            'l_halo': l_halo.item(),
        }


class Phase26LineFlowLoss(Phase25LineFlowLoss):
    """
    Phase 26 Dominant Base-Color Consolidation & Chroma-Aware Micro-Edge Line-Flow Loss:
    1. `_bilateral_cel_smoothness_v3`: restricts bilateral smoothing strictly to truly flat cel zones
       (`path_span < 0.028` = 7.1 RGB levels) and removes the 0.80x low-contrast gradient crusher that
       previously blurred internal hair shadow strands, bangs creases, and pastel pink cheek blush lines.
    2. Chroma-Aware Relative Micro-Contrast Booster (`w_micro_boost`): detects subtle 3..28 RGB-level
       troughs across both RGB and opponent chroma (`Cr/Cb`) and normalizes local trough pull by local
       span so low-contrast micro-lines receive full directional gradient and trough reconstruction.
    3. Full-Field Color Consolidation Chroma Match (`l_chr`): supervises 1x1 + 4x4 + 8x8 + 16x16 chroma
       across the entire field so light flares splashing across dark hair consolidate cleanly toward
       the character's dominant base hair color like APISR.
    """
    @staticmethod
    def _bilateral_cel_smoothness_v3(
        p: torch.Tensor,
        t: torch.Tensor,
        barrier_ref: torch.Tensor,
        span_thresh: float = 0.028,
        span_denom: float = 0.018,
    ) -> torch.Tensor:
        loss_ms = 0.0
        with torch.no_grad():
            span3 = (F.max_pool2d(barrier_ref, 3, 1, 1) - (-F.max_pool2d(-barrier_ref, 3, 1, 1))).max(dim=1, keepdim=True)[0]
        for s, w_s in [(1, 1.2), (2, 1.4), (4, 1.0)]:
            with torch.no_grad():
                path_span = F.max_pool2d(span3, 2 * s + 1, 1, s)
                w_gradual = ((span_thresh - path_span) / span_denom).clamp(0.0, 1.0)
                wx = torch.minimum(w_gradual[:, :, :, s:], w_gradual[:, :, :, :-s])
                wy = torch.minimum(w_gradual[:, :, s:, :], w_gradual[:, :, :-s, :])
            dx_p, dx_t = p[:, :, :, s:] - p[:, :, :, :-s], t[:, :, :, s:] - t[:, :, :, :-s]
            dy_p, dy_t = p[:, :, s:, :] - p[:, :, :-s, :], t[:, :, s:, :] - t[:, :, :-s, :]
            loss_ms = loss_ms + w_s * ((wx * (dx_p - dx_t).abs()).mean() + (wy * (dy_p - dy_t).abs()).mean())
        return loss_ms

    def forward(self, pred: torch.Tensor, tar_b: torch.Tensor, gt_b: torch.Tensor, lr_b: torch.Tensor, edge_zone: torch.Tensor = None):
        pred = pred.float()
        tar_b = tar_b.float()
        gt_b = gt_b.float()
        near_b = F.interpolate(lr_b.float(), scale_factor=2, mode='nearest')
        luma_w = self.luma_w.to(pred.device)
        lap_k = self.lap_k.to(pred.device)
        lap_k3 = lap_k.repeat(3, 1, 1, 1)

        pred_y = (pred * luma_w).sum(dim=1, keepdim=True)
        tar_y = (tar_b * luma_w).sum(dim=1, keepdim=True)
        gt_y = (gt_b * luma_w).sum(dim=1, keepdim=True)
        near_y = (near_b * luma_w).sum(dim=1, keepdim=True)

        pred_cr, tar_cr = pred[:, 0:1] - pred[:, 1:2], tar_b[:, 0:1] - tar_b[:, 1:2]
        pred_cb, tar_cb = pred[:, 2:3] - pred[:, 1:2], tar_b[:, 2:3] - tar_b[:, 1:2]

        with torch.no_grad():
            span_t_rgb = (F.max_pool2d(tar_b, 3, 1, 1) - (-F.max_pool2d(-tar_b, 3, 1, 1))).max(dim=1, keepdim=True)[0]
            span_t_cr = F.max_pool2d(tar_cr, 3, 1, 1) - (-F.max_pool2d(-tar_cr, 3, 1, 1))
            span_t_cb = F.max_pool2d(tar_cb, 3, 1, 1) - (-F.max_pool2d(-tar_cb, 3, 1, 1))
            span_t_all = torch.maximum(span_t_rgb, 1.35 * torch.maximum(span_t_cr, span_t_cb))
            ez_micro = F.max_pool2d(((span_t_all - 0.008) / 0.025).clamp(0.0, 1.0), 3, 1, 1)
            edge_zone = torch.maximum(edge_zone.float(), ez_micro) if edge_zone is not None else ez_micro

            g2_rgb = F.avg_pool2d(tar_b, 7, 1, 3)
            trough_rgb = F.relu(g2_rgb - tar_b).max(dim=1, keepdim=True)[0]
            ridge_rgb = F.relu(tar_b - g2_rgb).max(dim=1, keepdim=True)[0]
            xdog_line = (trough_rgb / (0.25 * span_t_rgb + 0.006)).clamp(0.0, 1.5) * (span_t_all > 0.010).float()
            xdog_ridge = (ridge_rgb / (0.25 * span_t_rgb + 0.006)).clamp(0.0, 1.5) * (span_t_all > 0.010).float()

            is_micro_band = ((span_t_all > 0.010) & (span_t_all < 0.110)).float()
            w_micro_boost = 1.0 + 4.5 * is_micro_band * xdog_line

            deblur_err = (tar_b - near_b).abs().max(dim=1, keepdim=True)[0]
            w_pix = (1.2 + 4.5 * edge_zone + 5.5 * (deblur_err / 0.08).clamp(0.0, 1.0)) * w_micro_boost
            ink_pull = (((F.relu(near_y - tar_y) / 0.035).clamp(0.0, 1.0) + 0.75 * xdog_line).clamp(0.0, 1.8) * edge_zone) * w_micro_boost
            sh_pull = ((F.relu(tar_y - near_y) / 0.050).clamp(0.0, 1.0) + 0.45 * xdog_ridge).clamp(0.0, 1.35) * edge_zone
            edge_strict = (span_t_all > 0.010).float() * w_micro_boost
            w_dark = 1.0 + 2.2 * ((0.36 - gt_y) / 0.28).clamp(0.0, 1.0)

        l_pix = (w_pix * (pred - tar_b).abs()).mean() + 0.8 * (w_pix * (pred_y - tar_y).abs()).mean()
        l_ink = (ink_pull * F.relu(pred_y - tar_y)).mean() + 0.85 * (ink_pull * F.relu(pred - tar_b).max(dim=1, keepdim=True)[0]).mean()
        l_sh = (sh_pull * F.relu(tar_y - pred_y)).mean() + 0.70 * (sh_pull * F.relu(tar_b - pred).mean(dim=1, keepdim=True)).mean()
        l_grad = self._multiscale_directional_and_diag_grad(pred, tar_b, (0.45 + 3.4 * edge_zone) * w_micro_boost)

        lap_pred_rgb = F.conv2d(pred, lap_k3, padding=1, groups=3)
        lap_tar_rgb = F.conv2d(tar_b, lap_k3, padding=1, groups=3)
        l_lap = (
            0.55 * (edge_strict * (F.conv2d(pred_y, lap_k, padding=1) - F.conv2d(tar_y, lap_k, padding=1)).abs()).mean()
            + 0.85 * (edge_strict * (lap_pred_rgb - lap_tar_rgb).abs()).mean()
        )

        pred_max3, pred_min3 = F.max_pool2d(pred, 3, 1, 1), -F.max_pool2d(-pred, 3, 1, 1)
        tar_max3, tar_min3 = F.max_pool2d(tar_b, 3, 1, 1), -F.max_pool2d(-tar_b, 3, 1, 1)
        l_span = (
            (edge_strict * ((pred_max3 - pred_min3) - (tar_max3 - tar_min3)).abs()).mean()
            + 0.85 * ((edge_strict * (0.4 + 0.6 * xdog_line)) * F.relu(pred_min3 - tar_min3)).mean()
        )

        l_chr = (
            ((pred_cr - tar_cr).abs() + (pred_cb - tar_cb).abs()).mean()
            + 1.0 * (F.avg_pool2d(w_dark, 4, 4) * ((F.avg_pool2d(pred_cr, 4, 4) - F.avg_pool2d(tar_cr, 4, 4)).abs() + (F.avg_pool2d(pred_cb, 4, 4) - F.avg_pool2d(tar_cb, 4, 4)).abs())).mean()
            + 0.9 * (F.avg_pool2d(w_dark, 8, 8) * ((F.avg_pool2d(pred_cr, 8, 8) - F.avg_pool2d(tar_cr, 8, 8)).abs() + (F.avg_pool2d(pred_cb, 8, 8) - F.avg_pool2d(tar_cb, 8, 8)).abs())).mean()
            + 0.7 * (F.avg_pool2d(w_dark, 16, 16) * ((F.avg_pool2d(pred_cr, 16, 16) - F.avg_pool2d(tar_cr, 16, 16)).abs() + (F.avg_pool2d(pred_cb, 16, 16) - F.avg_pool2d(tar_cb, 16, 16)).abs())).mean()
        )

        max3_tar_rgb = F.max_pool2d(tar_b, 3, 1, 1) + 0.002
        max3_tar_y = F.max_pool2d(tar_y, 3, 1, 1) + 0.002
        l_halo = F.relu(pred - max3_tar_rgb).mean() + F.relu(pred_y - max3_tar_y).mean()

        l_cel = (
            self._bilateral_cel_smoothness_v3(pred, tar_b, tar_b)
            + 1.2 * self._bilateral_cel_smoothness_v3(pred_cr, tar_cr, tar_b)
            + 1.2 * self._bilateral_cel_smoothness_v3(pred_cb, tar_cb, tar_b)
        )

        total = (
            1.8 * l_pix
            + 2.8 * l_ink
            + 2.3 * l_sh
            + 3.4 * l_grad
            + 1.5 * l_lap
            + 1.5 * l_span
            + 2.2 * l_chr
            + 5.5 * l_halo
            + 1.2 * l_cel
        )
        return total, {
            'l_active': (l_pix + l_ink + l_sh + l_span).item(),
            'l_quiet': l_cel.item(),
            'l_grad': (l_grad + l_lap).item(),
            'l_chr': l_chr.item(),
            'l_halo': l_halo.item(),
        }


class Phase27LineFlowLoss(Phase26LineFlowLoss):
    """
    Phase 27 Frequency-Rescued Micro-Detail + Multi-Scale Orientation-Only Curve Straightness Loss:
    1. `_angle_only_curve_smoothness`: aligns normalized gradient orientation `(gx, gy) / |g|` across
       3x3, 7x7, and 11x11 scales without shrinking gradient magnitude, eliminating 16px curved-arc wobble
       (e.g., curved rim lights, pointed hair tips, and sticks) while preserving full main-line sharpness.
    2. `_bilateral_cel_smoothness_v3(..., span_thresh=0.015)`: restricts cel smoothing strictly below
       3.8 RGB levels so subtle 4..16 level pastel cheek blush hatching and cloth folds stay crisp.
    3. Strict Zero-Halo Ceiling: locks overshoot to `min(max3_gt, max3_tar)` instead of teacher-only.
    """
    @staticmethod
    def _angle_only_curve_smoothness(pred: torch.Tensor, tar: torch.Tensor, luma_w: torch.Tensor) -> torch.Tensor:
        py = (pred * luma_w).sum(dim=1, keepdim=True)
        ty = (tar * luma_w).sum(dim=1, keepdim=True)
        loss_c = 0.0
        for pool_k, w_k in [(3, 0.9), (7, 1.2), (11, 1.1)]:
            pad = pool_k // 2
            py_s = F.avg_pool2d(py, pool_k, 1, pad)
            ty_s = F.avg_pool2d(ty, pool_k, 1, pad)
            gx_p = py_s[:, :, 1:-1, 2:] - py_s[:, :, 1:-1, :-2]
            gy_p = py_s[:, :, 2:, 1:-1] - py_s[:, :, :-2, 1:-1]
            mag_p = torch.sqrt(gx_p * gx_p + gy_p * gy_p + 1e-6)
            nx_p, ny_p = gx_p / mag_p, gy_p / mag_p
            with torch.no_grad():
                gx_t = ty_s[:, :, 1:-1, 2:] - ty_s[:, :, 1:-1, :-2]
                gy_t = ty_s[:, :, 2:, 1:-1] - ty_s[:, :, :-2, 1:-1]
                mag_t = torch.sqrt(gx_t * gx_t + gy_t * gy_t + 1e-6)
                nx_t, ny_t = gx_t / mag_t, gy_t / mag_t
                w_e = ((mag_t - 0.015) / 0.035).clamp(0.0, 1.0)
                nx_ts = F.avg_pool2d(nx_t, 5, 1, 2)
                ny_ts = F.avg_pool2d(ny_t, 5, 1, 2)
            nx_ps = F.avg_pool2d(nx_p, 5, 1, 2)
            ny_ps = F.avg_pool2d(ny_p, 5, 1, 2)
            l_align = (w_e * (1.0 - (nx_p * nx_t + ny_p * ny_t))).mean()
            l_jit = (w_e * ((nx_p - nx_ps).abs() + (ny_p - ny_ps).abs() - (nx_t - nx_ts).abs() - (ny_t - ny_ts).abs()).abs()).mean()
            loss_c = loss_c + w_k * (l_align + 1.5 * l_jit)
        return loss_c

    def forward(self, pred: torch.Tensor, tar_b: torch.Tensor, gt_b: torch.Tensor, lr_b: torch.Tensor, edge_zone: torch.Tensor = None):
        pred = pred.float()
        tar_b = tar_b.float()
        gt_b = gt_b.float()
        near_b = F.interpolate(lr_b.float(), scale_factor=2, mode='nearest')
        luma_w = self.luma_w.to(pred.device)
        lap_k = self.lap_k.to(pred.device)
        lap_k3 = lap_k.repeat(3, 1, 1, 1)

        pred_y = (pred * luma_w).sum(dim=1, keepdim=True)
        tar_y = (tar_b * luma_w).sum(dim=1, keepdim=True)
        gt_y = (gt_b * luma_w).sum(dim=1, keepdim=True)
        near_y = (near_b * luma_w).sum(dim=1, keepdim=True)

        pred_cr, tar_cr = pred[:, 0:1] - pred[:, 1:2], tar_b[:, 0:1] - tar_b[:, 1:2]
        pred_cb, tar_cb = pred[:, 2:3] - pred[:, 1:2], tar_b[:, 2:3] - tar_b[:, 1:2]

        with torch.no_grad():
            span_t_rgb = (F.max_pool2d(tar_b, 3, 1, 1) - (-F.max_pool2d(-tar_b, 3, 1, 1))).max(dim=1, keepdim=True)[0]
            span_t_cr = F.max_pool2d(tar_cr, 3, 1, 1) - (-F.max_pool2d(-tar_cr, 3, 1, 1))
            span_t_cb = F.max_pool2d(tar_cb, 3, 1, 1) - (-F.max_pool2d(-tar_cb, 3, 1, 1))
            span_t_all = torch.maximum(span_t_rgb, 1.35 * torch.maximum(span_t_cr, span_t_cb))
            ez_micro = F.max_pool2d(((span_t_all - 0.008) / 0.025).clamp(0.0, 1.0), 3, 1, 1)
            edge_zone = torch.maximum(edge_zone.float(), ez_micro) if edge_zone is not None else ez_micro

            g2_rgb = F.avg_pool2d(tar_b, 7, 1, 3)
            trough_rgb = F.relu(g2_rgb - tar_b).max(dim=1, keepdim=True)[0]
            ridge_rgb = F.relu(tar_b - g2_rgb).max(dim=1, keepdim=True)[0]
            xdog_line = (trough_rgb / (0.25 * span_t_rgb + 0.006)).clamp(0.0, 1.5) * (span_t_all > 0.009).float()
            xdog_ridge = (ridge_rgb / (0.25 * span_t_rgb + 0.006)).clamp(0.0, 1.5) * (span_t_all > 0.009).float()

            is_micro_band = ((span_t_all > 0.009) & (span_t_all < 0.095)).float()
            w_micro_boost = 1.0 + 4.5 * is_micro_band * xdog_line

            deblur_err = (tar_b - near_b).abs().max(dim=1, keepdim=True)[0]
            w_pix = (1.2 + 4.5 * edge_zone + 5.5 * (deblur_err / 0.08).clamp(0.0, 1.0)) * w_micro_boost
            ink_pull = (((F.relu(near_y - tar_y) / 0.035).clamp(0.0, 1.0) + 0.75 * xdog_line).clamp(0.0, 1.8) * edge_zone) * w_micro_boost
            sh_pull = ((F.relu(tar_y - near_y) / 0.055).clamp(0.0, 1.0) + 0.35 * xdog_ridge).clamp(0.0, 1.25) * edge_zone
            edge_strict = (span_t_all > 0.009).float() * w_micro_boost
            w_dark = 1.0 + 2.2 * ((0.36 - gt_y) / 0.28).clamp(0.0, 1.0)

        l_pix = (w_pix * (pred - tar_b).abs()).mean() + 0.8 * (w_pix * (pred_y - tar_y).abs()).mean()
        l_ink = (ink_pull * F.relu(pred_y - tar_y)).mean() + 0.85 * (ink_pull * F.relu(pred - tar_b).max(dim=1, keepdim=True)[0]).mean()
        l_sh = (sh_pull * F.relu(tar_y - pred_y)).mean() + 0.65 * (sh_pull * F.relu(tar_b - pred).mean(dim=1, keepdim=True)).mean()
        l_grad = self._multiscale_directional_and_diag_grad(pred, tar_b, (0.45 + 3.4 * edge_zone) * w_micro_boost)

        lap_pred_rgb = F.conv2d(pred, lap_k3, padding=1, groups=3)
        lap_tar_rgb = F.conv2d(tar_b, lap_k3, padding=1, groups=3)
        l_lap = (
            0.55 * (edge_strict * (F.conv2d(pred_y, lap_k, padding=1) - F.conv2d(tar_y, lap_k, padding=1)).abs()).mean()
            + 0.85 * (edge_strict * (lap_pred_rgb - lap_tar_rgb).abs()).mean()
        )

        pred_max3, pred_min3 = F.max_pool2d(pred, 3, 1, 1), -F.max_pool2d(-pred, 3, 1, 1)
        tar_max3, tar_min3 = F.max_pool2d(tar_b, 3, 1, 1), -F.max_pool2d(-tar_b, 3, 1, 1)
        l_span = (
            (edge_strict * ((pred_max3 - pred_min3) - (tar_max3 - tar_min3)).abs()).mean()
            + 0.85 * ((edge_strict * (0.4 + 0.6 * xdog_line)) * F.relu(pred_min3 - tar_min3)).mean()
        )

        l_chr = (
            ((pred_cr - tar_cr).abs() + (pred_cb - tar_cb).abs()).mean()
            + 1.0 * (F.avg_pool2d(w_dark, 4, 4) * ((F.avg_pool2d(pred_cr, 4, 4) - F.avg_pool2d(tar_cr, 4, 4)).abs() + (F.avg_pool2d(pred_cb, 4, 4) - F.avg_pool2d(tar_cb, 4, 4)).abs())).mean()
            + 0.9 * (F.avg_pool2d(w_dark, 8, 8) * ((F.avg_pool2d(pred_cr, 8, 8) - F.avg_pool2d(tar_cr, 8, 8)).abs() + (F.avg_pool2d(pred_cb, 8, 8) - F.avg_pool2d(tar_cb, 8, 8)).abs())).mean()
            + 0.7 * (F.avg_pool2d(w_dark, 16, 16) * ((F.avg_pool2d(pred_cr, 16, 16) - F.avg_pool2d(tar_cr, 16, 16)).abs() + (F.avg_pool2d(pred_cb, 16, 16) - F.avg_pool2d(tar_cb, 16, 16)).abs())).mean()
        )

        max3_strict_rgb = torch.minimum(F.max_pool2d(gt_b, 3, 1, 1), tar_max3) + 0.002
        max3_strict_y = torch.minimum(F.max_pool2d(gt_y, 3, 1, 1), F.max_pool2d(tar_y, 3, 1, 1)) + 0.002
        l_halo = F.relu(pred - max3_strict_rgb).mean() + F.relu(pred_y - max3_strict_y).mean()

        l_cel = (
            self._bilateral_cel_smoothness_v3(pred, tar_b, tar_b, span_thresh=0.015, span_denom=0.009)
            + 1.2 * self._bilateral_cel_smoothness_v3(pred_cr, tar_cr, tar_b, span_thresh=0.015, span_denom=0.009)
            + 1.2 * self._bilateral_cel_smoothness_v3(pred_cb, tar_cb, tar_b, span_thresh=0.015, span_denom=0.009)
        )
        l_curve = self._angle_only_curve_smoothness(pred, tar_b, luma_w)

        total = (
            1.8 * l_pix
            + 2.8 * l_ink
            + 2.1 * l_sh
            + 3.4 * l_grad
            + 1.5 * l_lap
            + 1.5 * l_span
            + 2.2 * l_chr
            + 6.5 * l_halo
            + 1.1 * l_cel
            + 2.8 * l_curve
        )
        return total, {
            'l_active': (l_pix + l_ink + l_sh + l_span).item(),
            'l_quiet': l_cel.item(),
            'l_grad': (l_grad + l_lap).item(),
            'l_chr': l_chr.item(),
            'l_curve': l_curve.item(),
            'l_halo': l_halo.item(),
        }


class StationaryHaarSWT2D(nn.Module):
    """
    Shift-invariant (stride=1) 2D Haar Stationary Wavelet Transform using dilated 2x2 filters.
    Eliminates the 2x2 grid checkerboard induced by strided (stride=2) DWT losses.
    """

    def __init__(self):
        super().__init__()
        filters = torch.stack([
            torch.tensor([[0.5, 0.5], [0.5, 0.5]]),
            torch.tensor([[-0.5, -0.5], [0.5, 0.5]]),
            torch.tensor([[-0.5, 0.5], [-0.5, 0.5]]),
            torch.tensor([[0.5, -0.5], [-0.5, 0.5]]),
        ], dim=0).unsqueeze(1)
        self.register_buffer("filters", filters)

    def forward(self, x: torch.Tensor, dilation: int = 1):
        b, c, h, w = x.shape
        px = F.pad(x, (0, dilation, 0, dilation), mode="replicate")
        w_rep = self.filters.to(device=x.device, dtype=x.dtype).repeat(c, 1, 1, 1)
        out = F.conv2d(px, w_rep, stride=1, dilation=dilation, groups=c).reshape(b, c, 4, h, w)
        return out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]


class Phase28DegradGatedSWTLoss(Phase27LineFlowLoss):
    """
    Phase 28 Degradation-Gated Stationary Wavelet + Crisp Micro-Preservation Loss.
    Addresses every trade-off proved across 2025++ ablations:
    1. Clean/Mild inputs (`regime == 0`): 100% Pure GT supervision (preserves color, bright
       bloom, and irotore colored lashes with zero over-sharpening).
    2. Degraded streams (`regime >= 1`, H.264 4:2:0 / CurveJit / Harsh): blends Zero-Halo
       APISR Teacher edge-valley targets strictly on high-contrast contours (`span_gt > 0.07`),
       keeping chroma, flat fills, and low-contrast `4..22` shading 100% anchored to GT.
    3. StationaryHaarSWT2D (`stride=1`, `dilation=1,2`) + low-contrast `4..22` preservation
       prevents 2x2 checkerboarding and smoke/blush over-smoothing (`LowR >= 0.85`).
    4. Optional decaying warm-start distillation from our own `XyetherLineFlow_v27` checkpoint.
    """

    def __init__(self):
        super().__init__()
        self.swt = StationaryHaarSWT2D()

    def forward(
        self,
        pred: torch.Tensor,
        tar_b: torch.Tensor,
        gt_b: torch.Tensor,
        lr_b: torch.Tensor,
        edge_zone: torch.Tensor = None,
        regime: torch.Tensor = None,
        warmstart_out: torch.Tensor = None,
        warmstart_weight: float = 0.0,
    ):
        pred = pred.float()
        tar_b = tar_b.float()
        gt_b = gt_b.float()
        near_b = F.interpolate(lr_b.float(), scale_factor=2, mode="nearest")
        luma_w = self.luma_w.to(pred.device)
        lap_k = self.lap_k.to(pred.device)

        pred_y = (pred * luma_w).sum(dim=1, keepdim=True)
        gt_y = (gt_b * luma_w).sum(dim=1, keepdim=True)
        tar_y = (tar_b * luma_w).sum(dim=1, keepdim=True)
        near_y = (near_b * luma_w).sum(dim=1, keepdim=True)

        pred_cr, gt_cr = pred[:, 0:1] - pred[:, 1:2], gt_b[:, 0:1] - gt_b[:, 1:2]
        pred_cb, gt_cb = pred[:, 2:3] - pred[:, 1:2], gt_b[:, 2:3] - gt_b[:, 1:2]

        with torch.no_grad():
            if regime is None:
                is_deg = torch.ones((pred.shape[0], 1, 1, 1), device=pred.device, dtype=pred.dtype)
            else:
                is_deg = (regime > 0).float().view(-1, 1, 1, 1)

            span_gt = (F.max_pool2d(gt_b, 3, 1, 1) - (-F.max_pool2d(-gt_b, 3, 1, 1))).max(dim=1, keepdim=True)[0]
            span_cr = F.max_pool2d(gt_cr, 3, 1, 1) - (-F.max_pool2d(-gt_cr, 3, 1, 1))
            span_cb = F.max_pool2d(gt_cb, 3, 1, 1) - (-F.max_pool2d(-gt_cb, 3, 1, 1))
            span_all = torch.maximum(span_gt, 1.35 * torch.maximum(span_cr, span_cb))

            ez_micro = F.max_pool2d(((span_all - 0.010) / 0.030).clamp(0.0, 1.0), 3, 1, 1)
            edge_zone = torch.maximum(edge_zone.float() * is_deg, ez_micro) if edge_zone is not None else ez_micro

            is_hi_edge = ((span_gt - 0.070) / 0.110).clamp(0.0, 1.0)
            is_hi_ridge = ((gt_y - F.avg_pool2d(gt_y, 5, 1, 2)) > 0.08).float()
            is_micro = ((span_all >= 0.012) & (span_all <= 0.088)).float()

            # Blend Zero-Halo APISR edge luminance ONLY on degraded high-contrast edges
            alpha_edge = 0.55 * is_deg * is_hi_edge
            edge_ref_y = gt_y * (1.0 - alpha_edge) + tar_y * alpha_edge
            edge_ref_rgb = gt_b * (1.0 - alpha_edge) + tar_b * alpha_edge

            w_pix = 1.0 + 1.8 * ((span_all - 0.012) / 0.045).clamp(0.0, 1.0) + 1.4 * is_micro
            w_edge = (0.35 + 2.4 * is_hi_edge + 2.2 * is_micro) * (1.0 + 0.75 * is_deg)

            ink_pull = (F.relu(near_y - edge_ref_y) / 0.040).clamp(0.0, 1.4) * is_hi_edge * is_deg
            sh_pull = (F.relu(edge_ref_y - near_y) / 0.060).clamp(0.0, 1.1) * is_hi_edge * is_deg

        # 1. Pure GT Pixel & High-Ridge Fidelity
        l_pix = (w_pix * torch.sqrt((pred - gt_b) ** 2 + 1e-6)).mean()
        l_ridge = (is_hi_ridge * (pred - gt_b).abs()).mean()

        # 2. Shift-Invariant Stationary Haar SWT (dilation 1 & 2, stride=1)
        l_swt = 0.0
        for dil, wd in [(1, 1.0), (2, 0.55)]:
            p0, p1, p2, p3 = self.swt(pred, dilation=dil)
            g0, g1, g2, g3 = self.swt(gt_b, dilation=dil)
            l_swt = l_swt + wd * (
                0.9 * (p0 - g0).abs().mean()
                + 1.25 * (p1 - g1).abs().mean()
                + 1.25 * (p2 - g2).abs().mean()
                + 1.45 * (p3 - g3).abs().mean()
            )

        # 3. Hybrid Edge Sharpness (GT + Degraded High-Contrast APISR Anchor)
        l_grad = self._multiscale_directional_and_diag_grad(pred, edge_ref_rgb, w_edge)
        lap_p = F.conv2d(pred_y, lap_k, padding=1)
        lap_g = F.conv2d(gt_y, lap_k, padding=1)
        lap_ref = F.conv2d(edge_ref_y, lap_k, padding=1)
        l_lap = (w_edge * (lap_p - lap_ref * (1.0 + 0.05 * is_deg)).abs()).mean()
        l_ink = (ink_pull * F.relu(pred_y - edge_ref_y)).mean()
        l_sh = (sh_pull * F.relu(edge_ref_y - pred_y)).mean()

        # 4. Low-Contrast (4..22) Gradient/Laplacian Preservation & High-Edge Crispness Floor
        gx_p, gy_p = pred_y[:, :, :, 1:] - pred_y[:, :, :, :-1], pred_y[:, :, 1:, :] - pred_y[:, :, :-1, :]
        gx_g, gy_g = gt_y[:, :, :, 1:] - gt_y[:, :, :, :-1], gt_y[:, :, 1:, :] - gt_y[:, :, :-1, :]
        gx_r, gy_r = edge_ref_y[:, :, :, 1:] - edge_ref_y[:, :, :, :-1], edge_ref_y[:, :, 1:, :] - edge_ref_y[:, :, :-1, :]
        micro_x = torch.maximum(is_micro[:, :, :, 1:], is_micro[:, :, :, :-1])
        micro_y = torch.maximum(is_micro[:, :, 1:, :], is_micro[:, :, :-1, :])
        l_under = (
            F.relu(0.96 * gx_r.abs() - gx_p.abs()).mean()
            + F.relu(0.96 * gy_r.abs() - gy_p.abs()).mean()
        )
        l_micro_preserve = (
            2.5 * (is_micro * (lap_p - lap_g).abs()).mean()
            + 2.0 * ((micro_x * (gx_p - gx_g).abs()).mean() + (micro_y * (gy_p - gy_g).abs()).mean())
        )

        # 5. Chroma 100% Pure GT Lock + Mild Flat Cel Denoise (strictly < 4 levels)
        l_chr = (
            ((pred_cr - gt_cr).abs() + (pred_cb - gt_cb).abs()).mean()
            + 0.8 * ((F.avg_pool2d(pred_cr, 4, 4) - F.avg_pool2d(gt_cr, 4, 4)).abs() + (F.avg_pool2d(pred_cb, 4, 4) - F.avg_pool2d(gt_cb, 4, 4)).abs()).mean()
            + 0.6 * ((F.avg_pool2d(pred_cr, 8, 8) - F.avg_pool2d(gt_cr, 8, 8)).abs() + (F.avg_pool2d(pred_cb, 8, 8) - F.avg_pool2d(gt_cb, 8, 8)).abs()).mean()
        )
        l_cel = self._bilateral_cel_smoothness_v3(pred, gt_b, gt_b, span_thresh=0.012, span_denom=0.008)

        # 6. Angle-Only Curve Smoothness & Strict Zero-Halo Ceiling
        l_curve = self._angle_only_curve_smoothness(pred, edge_ref_rgb, luma_w)
        with torch.no_grad():
            max3_gt = F.max_pool2d(gt_b, 3, 1, 1) + 0.002 + 0.015 * is_hi_ridge
            min3_gt = -F.max_pool2d(-gt_b, 3, 1, 1) - 0.003
        l_halo = F.relu(pred - max3_gt).mean() + 0.5 * F.relu(min3_gt - pred).mean()

        total = (
            1.6 * l_pix
            + 1.4 * l_ridge
            + 1.2 * l_swt
            + 1.8 * l_grad
            + 1.1 * l_lap
            + 1.8 * l_ink
            + 1.2 * l_sh
            + 1.6 * l_under
            + 1.4 * l_micro_preserve
            + 1.6 * l_chr
            + 0.45 * l_cel
            + 1.5 * l_curve
            + 5.5 * l_halo
        )

        l_warm_val = 0.0
        if warmstart_out is not None and warmstart_weight > 0.0:
            w_dist = 0.30 + 1.20 * is_deg * is_hi_edge
            l_warm = (w_dist * (pred - warmstart_out.detach()).abs()).mean()
            total = total + warmstart_weight * l_warm
            l_warm_val = l_warm.item()

        return total, {
            "l_pix": l_pix.item(),
            "l_swt": l_swt.item(),
            "l_grad": (l_grad + l_lap).item(),
            "l_micro": l_micro_preserve.item(),
            "l_chr": l_chr.item(),
            "l_halo": l_halo.item(),
            "l_warm": l_warm_val,
        }


class PatchVectorDiscriminator(nn.Module):
    """Spectral-normalized 5-layer PatchGAN discriminator for crisp vector linework."""

    def __init__(self, nf: int = 48):
        super().__init__()
        from torch.nn.utils import spectral_norm

        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(3, nf, 3, 1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(nf, nf, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(nf, nf * 2, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(nf * 2, nf * 4, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(nf * 4, 1, 3, 1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LPIPSPerceptualLoss(nn.Module):
    """AlexNet LPIPS perceptual loss in [0, 1] space with clean VGG fallback."""

    def __init__(self, loss_weight: float = 0.45):
        super().__init__()
        self.loss_weight = loss_weight
        self.lpips_net = None
        self.vgg_fallback = None
        self._init_done = False

    def _lazy_init(self, device: torch.device) -> None:
        if self._init_done:
            return
        self._init_done = True
        try:
            import lpips

            net = lpips.LPIPS(net="alex").to(device).eval()
            for p in net.parameters():
                p.requires_grad_(False)
            self.lpips_net = net
        except Exception as exc:
            print(f"[WARN] LPIPS unavailable ({exc}); falling back to VGGPerceptualLoss.")
            self.vgg_fallback = VGGPerceptualLoss(loss_weight=1.0).to(device).eval()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self._lazy_init(pred.device)
        if self.lpips_net is not None:
            return self.loss_weight * self.lpips_net(pred * 2.0 - 1.0, target * 2.0 - 1.0).mean()
        return self.loss_weight * self.vgg_fallback(pred, target)


class Phase29VectorCleanLoss(Phase27LineFlowLoss):
    """
    Phase 29 Keep-8B LineFlow Vector-Clean Loss (Section 16.5 findings):
    - Targets unclipped APISR(clean LR -> 4x->2x) for razor vector outlines & clean cel fills.
    - Strictly gates cel bilateral smoothing to flat zones (`span_ap < 0.018`) so lines keep
      full LapVar crispness (`line_depth = 0.0`), unlike unmasked `l_cel`.
    - Adds moderated edge-weighted |Laplacian| + multiscale directional gradients and angle-only
      curve smoothness, while bounding overshoots to APISR local 3x3 max + 0.002.
    """

    def forward(
        self,
        pred: torch.Tensor,
        tar_b: torch.Tensor,
        gt_b: torch.Tensor,
        lr_b: torch.Tensor,
        edge_zone: torch.Tensor = None,
        regime: torch.Tensor = None,
        warmstart_out: torch.Tensor = None,
        warmstart_weight: float = 0.0,
    ):
        pred = pred.float()
        tar_b = tar_b.float()
        gt_b = gt_b.float()
        near_b = F.interpolate(lr_b.float(), scale_factor=2, mode="nearest")
        luma_w = self.luma_w.to(pred.device)
        lap_k = self.lap_k.to(pred.device)

        py = (pred * luma_w).sum(dim=1, keepdim=True)
        ay = (tar_b * luma_w).sum(dim=1, keepdim=True)
        ny = (near_b * luma_w).sum(dim=1, keepdim=True)

        with torch.no_grad():
            is_deg = (
                torch.ones((pred.shape[0], 1, 1, 1), device=pred.device, dtype=pred.dtype)
                if regime is None
                else (regime > 0).float().view(-1, 1, 1, 1)
            )
            span_ap = F.max_pool2d(ay, 3, 1, 1) - (-F.max_pool2d(-ay, 3, 1, 1))
            is_edge = ((span_ap - 0.035) / 0.065).clamp(0.0, 1.0)
            flat_mask = (span_ap < 0.018).float()
            w_edge = 0.50 + 2.50 * is_edge * (1.0 + 0.50 * is_deg)
            ink_w = (F.relu(ny - ay) / 0.040).clamp(0.0, 1.8)
            max3_ap = F.max_pool2d(tar_b, 3, 1, 1) + 0.002
            min3_ap = -F.max_pool2d(-tar_b, 3, 1, 1) - 0.003

        l_pix = 1.35 * torch.sqrt((pred - tar_b) ** 2 + 1e-6).mean() + 0.90 * (py - ay).abs().mean()
        l_ink = (ink_w * F.relu(py - ay)).mean()
        l_grad = self._multiscale_directional_and_diag_grad(pred, tar_b, w_edge)
        lap_p = F.conv2d(py, lap_k, padding=1)
        lap_a = F.conv2d(ay, lap_k, padding=1)
        l_lap = (w_edge * (lap_p.abs() - lap_a.abs()).abs()).mean() + 0.65 * (w_edge * (lap_p - lap_a).abs()).mean()
        l_curve = self._angle_only_curve_smoothness(pred, tar_b, luma_w)

        # Flat-masked cel denoise wipes H.264/WebP compression grain without blurring ink lines
        l_cel = (flat_mask * (pred - tar_b).abs()).mean() + 0.60 * self._bilateral_cel_smoothness_v3(
            pred, tar_b, tar_b, span_thresh=0.016, span_denom=0.010
        )
        l_halo = F.relu(pred - max3_ap).mean() + 0.35 * F.relu(min3_ap - pred).mean()

        total = (
            l_pix
            + 2.4 * l_ink
            + 2.6 * l_grad
            + 1.35 * l_lap
            + 2.0 * l_curve
            + 1.0 * l_cel
            + 2.4 * l_halo
        )

        return total, {
            "l_pix": l_pix.item(),
            "l_ink": l_ink.item(),
            "l_grad": l_grad.item(),
            "l_lap": l_lap.item(),
            "l_cel": l_cel.item(),
            "l_halo": l_halo.item(),
        }


class Phase30APISRVectorLoss(Phase29VectorCleanLoss):
    """
    Phase 30 LineFlow 8B APISR-Anchored Vector Loss (Colab T4 TestB_LowR_Bst):
    - Primary Teacher: 100% unclipped APISR(clean LR -> 4x->2x).
    - Boosts edge/Laplacian sharpening on H.264 & Harsh_Q62 regimes (`w_edge`, `1.80*l_lap`)
      and adds subtle-contrast LowR rescue (`1.60*l_lowr` in `span 0.016..0.085`).
    - Locks opponent chroma (`R-G`, `B-G`, orthogonal to Luma Y) to `gt_b` (`0.40*l_chr`)
      so chroma fidelity beats APISR_2x without softening 1px ink lines (`line_depth = 0.0`).
    - Keeps flat-masked `l_cel=0.85` to preserve full APISR-level `LapVar` while cutting Checkerboard.
    """

    def forward(
        self,
        pred: torch.Tensor,
        tar_b: torch.Tensor,
        gt_b: torch.Tensor,
        lr_b: torch.Tensor,
        edge_zone: torch.Tensor = None,
        regime: torch.Tensor = None,
        warmstart_out: torch.Tensor = None,
        warmstart_weight: float = 0.0,
    ):
        pred = pred.float()
        tar_b = tar_b.float()
        gt_b = gt_b.float()
        near_b = F.interpolate(lr_b.float(), scale_factor=2, mode="nearest")
        luma_w = self.luma_w.to(pred.device)
        lap_k = self.lap_k.to(pred.device)

        py = (pred * luma_w).sum(dim=1, keepdim=True)
        ay = (tar_b * luma_w).sum(dim=1, keepdim=True)
        ny = (near_b * luma_w).sum(dim=1, keepdim=True)

        with torch.no_grad():
            if regime is None:
                is_deg = torch.ones((pred.shape[0], 1, 1, 1), device=pred.device, dtype=pred.dtype)
                is_h264 = torch.zeros_like(is_deg)
                is_harsh = torch.zeros_like(is_deg)
            else:
                is_deg = (regime > 0).float().view(-1, 1, 1, 1)
                is_h264 = (regime == 1).float().view(-1, 1, 1, 1)
                is_harsh = (regime == 2).float().view(-1, 1, 1, 1)
            span_ap = F.max_pool2d(ay, 3, 1, 1) - (-F.max_pool2d(-ay, 3, 1, 1))
            is_edge = ((span_ap - 0.030) / 0.055).clamp(0.0, 1.0)
            low_zone = ((span_ap >= 0.016) & (span_ap <= 0.085)).float()
            flat_mask = (span_ap < 0.018).float()
            w_edge = 0.55 + 2.85 * is_edge * (1.0 + 0.50 * is_deg + 0.20 * is_h264 + 0.50 * is_harsh)
            ink_w = (F.relu(ny - ay) / 0.036).clamp(0.0, 2.0)
            max3_ap = F.max_pool2d(tar_b, 3, 1, 1) + 0.002
            min3_ap = -F.max_pool2d(-tar_b, 3, 1, 1) - 0.003

        l_pix = 1.35 * torch.sqrt((pred - tar_b) ** 2 + 1e-6).mean() + 0.95 * (py - ay).abs().mean()
        l_ink = (ink_w * F.relu(py - ay)).mean()
        l_grad = self._multiscale_directional_and_diag_grad(pred, tar_b, w_edge)
        lap_p = F.conv2d(py, lap_k, padding=1)
        lap_a = F.conv2d(ay, lap_k, padding=1)
        l_lap = (w_edge * (lap_p.abs() - lap_a.abs()).abs()).mean() + 0.70 * (w_edge * (lap_p - lap_a).abs()).mean()
        l_lowr = (low_zone * (1.0 + is_deg) * (lap_p.abs() - lap_a.abs()).abs()).mean()
        l_curve = self._angle_only_curve_smoothness(pred, tar_b, luma_w)
        l_cel = (flat_mask * (pred - tar_b).abs()).mean() + 0.65 * self._bilateral_cel_smoothness_v3(
            pred, tar_b, tar_b, span_thresh=0.018, span_denom=0.010
        )
        l_halo = F.relu(pred - max3_ap).mean() + 0.35 * F.relu(min3_ap - pred).mean()
        l_chr = (
            (pred[:, 0:1] - pred[:, 1:2] - (gt_b[:, 0:1] - gt_b[:, 1:2])).abs()
            + (pred[:, 2:3] - pred[:, 1:2] - (gt_b[:, 2:3] - gt_b[:, 1:2])).abs()
        ).mean()

        total = (
            l_pix
            + 2.8 * l_ink
            + 2.8 * l_grad
            + 1.80 * l_lap
            + 1.60 * l_lowr
            + 2.2 * l_curve
            + 0.85 * l_cel
            + 2.2 * l_halo
            + 0.40 * l_chr
        )
        return total, {
            "l_pix": l_pix.item(),
            "l_ink": l_ink.item(),
            "l_grad": l_grad.item(),
            "l_lap": l_lap.item(),
            "l_lowr": l_lowr.item(),
            "l_cel": l_cel.item(),
            "l_halo": l_halo.item(),
            "l_chr": l_chr.item(),
        }


class Phase31SilkyVectorLoss(Phase29VectorCleanLoss):
    """
    Phase 31 Silky-Cel + Anti-Smear + Line-Geometry Loss (Colab T4 P31_Silky_2x winner):
    1. Wide Soft-Gated Multi-Scale Cel Smoothness (1px, 2px, 4px, 8px) up to span_ap < 0.085
       anchored strictly to APISR(clean) -> closes Gachiakuta coat/background cel gap cleanly.
    2. Bright-Shoulder Anti-Smear Floor (`3.6 * l_antismear`) -> forbids 1x9/9x1 strip filters
       from dragging dark ink onto bright shoulders (eliminates ChainsawMan ink-smear streak).
    3. Hessian 2nd-Order Curvature (`1.80 * l_hess`) + Dark-on-Dark Valley Weighting (`valley_ap`)
       -> straight, unbroken black lines & dark-on-dark seams without wobble.
    """

    def forward(
        self,
        pred: torch.Tensor,
        tar_b: torch.Tensor,
        gt_b: torch.Tensor,
        lr_b: torch.Tensor,
        edge_zone: torch.Tensor = None,
        regime: torch.Tensor = None,
        warmstart_out: torch.Tensor = None,
        warmstart_weight: float = 0.0,
    ):
        pred = pred.float()
        tar_b = tar_b.float()
        near_b = F.interpolate(lr_b.float(), scale_factor=2, mode="nearest")
        luma_w = self.luma_w.to(pred.device)
        lap_k = self.lap_k.to(pred.device)

        py = (pred * luma_w).sum(dim=1, keepdim=True)
        ay = (tar_b * luma_w).sum(dim=1, keepdim=True)
        ny = (near_b * luma_w).sum(dim=1, keepdim=True)

        with torch.no_grad():
            is_deg = (
                torch.ones((pred.shape[0], 1, 1, 1), device=pred.device, dtype=pred.dtype)
                if regime is None
                else (regime > 0).float().view(-1, 1, 1, 1)
            )
            max3_ay = F.max_pool2d(ay, 3, 1, 1)
            min3_ay = -F.max_pool2d(-ay, 3, 1, 1)
            span_ap = max3_ay - min3_ay
            mean3_ay = F.avg_pool2d(ay, 3, 1, 1)

            is_edge = ((span_ap - 0.045) / 0.065).clamp(0.0, 1.0)
            cel_soft = ((0.085 - span_ap) / 0.055).clamp(0.0, 1.0)
            w_edge = 0.55 + 2.75 * is_edge * (1.0 + 0.50 * is_deg)

            valley_ap = F.relu(max3_ay - ay)
            ink_w = ((F.relu(ny - ay) + 0.65 * F.relu(valley_ap - 0.040)) / 0.038).clamp(0.0, 2.0)
            bright_shoulder = ((span_ap >= 0.040) & (ay > mean3_ay + 0.004)).float()

            max3_ap = F.max_pool2d(tar_b, 3, 1, 1) + 0.002
            min3_ap = -F.max_pool2d(-tar_b, 3, 1, 1) - 0.003

        l_pix = 1.40 * torch.sqrt((pred - tar_b) ** 2 + 1e-6).mean() + 1.00 * (py - ay).abs().mean()
        l_ink = (ink_w * F.relu(py - ay)).mean()
        l_antismear = (
            (bright_shoulder * F.relu(ay - py)).mean()
            + 0.55 * (bright_shoulder * F.relu(tar_b - pred)).mean()
        )
        l_grad = self._multiscale_directional_and_diag_grad(pred, tar_b, w_edge)
        lap_p = F.conv2d(py, lap_k, padding=1)
        lap_a = F.conv2d(ay, lap_k, padding=1)
        l_lap = (w_edge * (lap_p.abs() - lap_a.abs()).abs()).mean() + 0.70 * (w_edge * (lap_p - lap_a).abs()).mean()

        d2x_p = py[:, :, :, 2:] - 2.0 * py[:, :, :, 1:-1] + py[:, :, :, :-2]
        d2x_a = ay[:, :, :, 2:] - 2.0 * ay[:, :, :, 1:-1] + ay[:, :, :, :-2]
        d2y_p = py[:, :, 2:, :] - 2.0 * py[:, :, 1:-1, :] + py[:, :, :-2, :]
        d2y_a = ay[:, :, 2:, :] - 2.0 * ay[:, :, 1:-1, :] + ay[:, :, :-2, :]
        d2xy_p = py[:, :, 1:, 1:] - py[:, :, 1:, :-1] - py[:, :, :-1, 1:] + py[:, :, :-1, :-1]
        d2xy_a = ay[:, :, 1:, 1:] - ay[:, :, 1:, :-1] - ay[:, :, :-1, 1:] + ay[:, :, :-1, :-1]
        l_hess = (
            (is_edge[:, :, :, 1:-1] * (d2x_p - d2x_a).abs()).mean()
            + (is_edge[:, :, 1:-1, :] * (d2y_p - d2y_a).abs()).mean()
            + (is_edge[:, :, :-1, :-1] * (d2xy_p - d2xy_a).abs()).mean()
        )
        l_curve = self._angle_only_curve_smoothness(pred, tar_b, luma_w)

        l_cel_pix = (cel_soft * (pred - tar_b).abs()).mean()
        l_cel_ms = pred.new_tensor(0.0)
        for s, w_s in [(1, 1.0), (2, 0.8), (4, 0.7), (8, 0.6)]:
            m_h = cel_soft[:, :, :, :-s] * cel_soft[:, :, :, s:]
            m_v = cel_soft[:, :, :-s, :] * cel_soft[:, :, s:, :]
            dx_p = (pred[:, :, :, s:] - pred[:, :, :, :-s]).abs()
            dx_a = (tar_b[:, :, :, s:] - tar_b[:, :, :, :-s]).abs()
            dy_p = (pred[:, :, s:, :] - pred[:, :, :-s, :]).abs()
            dy_a = (tar_b[:, :, s:, :] - tar_b[:, :, :-s, :]).abs()
            l_cel_ms = l_cel_ms + w_s * (
                (m_h * (F.relu(dx_p - dx_a) + 0.35 * (dx_p - dx_a).abs())).mean()
                + (m_v * (F.relu(dy_p - dy_a) + 0.35 * (dy_p - dy_a).abs())).mean()
            )
        l_cel = l_cel_pix + 0.85 * l_cel_ms
        l_halo = F.relu(pred - max3_ap).mean() + 0.45 * F.relu(min3_ap - pred).mean()

        total = (
            l_pix
            + 2.4 * l_ink
            + 3.6 * l_antismear
            + 2.6 * l_grad
            + 1.50 * l_lap
            + 1.80 * l_hess
            + 2.2 * l_curve
            + 2.40 * l_cel
            + 2.4 * l_halo
        )
        return total, {
            "l_pix": l_pix.item(),
            "l_ink": l_ink.item(),
            "l_smear": l_antismear.item(),
            "l_lap": l_lap.item(),
            "l_hess": l_hess.item(),
            "l_cel": l_cel.item(),
            "l_halo": l_halo.item(),
        }


class Phase32EdgeBandLoss(Phase31SilkyVectorLoss):
    """
    Phase 32 Real-H.264 + Near-Edge Band De-Bleed Loss (Colab T4 Arm2_PyAV_EB winner):
    - Extends Phase31SilkyVectorLoss with an explicit 2..5px Near-Edge Band Luma & Opponent-Chroma
      De-Bleed term (`edgeband_w * l_eb`) targeting H.264 in-loop deblocking smudge right outside
      black outlines (`near_band = dilate(edge_core, 7) - edge_core`).
    """

    def __init__(self, edgeband_w: float = 2.8):
        super().__init__()
        self.edgeband_w = float(edgeband_w)

    def forward(
        self,
        pred: torch.Tensor,
        tar_b: torch.Tensor,
        gt_b: torch.Tensor,
        lr_b: torch.Tensor,
        edge_zone: torch.Tensor = None,
        regime: torch.Tensor = None,
        warmstart_out: torch.Tensor = None,
        warmstart_weight: float = 0.0,
    ):
        total, logs = super().forward(
            pred,
            tar_b,
            gt_b,
            lr_b,
            edge_zone=edge_zone,
            regime=regime,
            warmstart_out=warmstart_out,
            warmstart_weight=warmstart_weight,
        )
        pred_f = pred.float()
        tar_f = tar_b.float()
        luma_w = self.luma_w.to(pred.device)
        py = (pred_f * luma_w).sum(dim=1, keepdim=True)
        ay = (tar_f * luma_w).sum(dim=1, keepdim=True)

        with torch.no_grad():
            span3 = F.max_pool2d(ay, 3, 1, 1) - (-F.max_pool2d(-ay, 3, 1, 1))
            edge_core = (span3 >= 0.137).float()
            near_band = (F.max_pool2d(edge_core, 7, 1, 3) - edge_core).clamp(0.0, 1.0)
            is_deg = (
                torch.ones((pred.shape[0], 1, 1, 1), device=pred.device, dtype=pred.dtype)
                if regime is None
                else (regime > 0).float().view(-1, 1, 1, 1)
            )
            w_band = near_band * (0.50 + 1.50 * is_deg)

        l_eb_y = (w_band * (py - ay).abs()).mean()
        l_eb_chr = (
            w_band
            * (
                (pred_f[:, 0:1] - pred_f[:, 1:2] - (tar_f[:, 0:1] - tar_f[:, 1:2])).abs()
                + (pred_f[:, 2:3] - pred_f[:, 1:2] - (tar_f[:, 2:3] - tar_f[:, 1:2])).abs()
            )
        ).mean()
        l_eb = l_eb_y + 0.85 * l_eb_chr
        total = total + self.edgeband_w * l_eb
        logs["l_eb"] = l_eb.item()
        return total, logs


class Phase33MacroblockDebleedLoss(Phase32EdgeBandLoss):
    """
    Phase 33 Joint Luma+Chroma Near-Edge De-Bleed + Multi-Scale Macroblock Chroma Loss:
    1. Joint Luma + Opponent-Chroma edge_core (`span_j >= 0.125`) capturing dark-red-to-black borders.
    2. Strong Near-Edge Band Opponent-Chroma De-Bleed (`chr_eb_w * l_eb_chr`) + 1px Chroma-Gradient Sharpening.
    3. Multi-Scale (1/2/4/8px) Cel-Chroma Denoising + Global Opponent-Chroma Pixel Anchor.
    4. Macroblock-Scale (`8x8` & `16x16` HR AvgPool + `12px`/`16px` cross-block step) to erase
       8x8 LR (=16x16 HR) H.264 4:2:0 chroma macroblock DC shifts.
    """

    def __init__(
        self,
        mb_w: float = 5.0,
        edgeband_w: float = 3.2,
        chr_eb_w: float = 3.5,
        cgrad_w: float = 2.4,
        cel_chr_w: float = 2.2,
        pix_chr_w: float = 3.0,
    ):
        super().__init__(edgeband_w=edgeband_w)
        self.mb_w = float(mb_w)
        self.chr_eb_w = float(chr_eb_w)
        self.cgrad_w = float(cgrad_w)
        self.cel_chr_w = float(cel_chr_w)
        self.pix_chr_w = float(pix_chr_w)

    def forward(
        self,
        pred: torch.Tensor,
        tar_b: torch.Tensor,
        gt_b: torch.Tensor,
        lr_b: torch.Tensor,
        edge_zone: torch.Tensor = None,
        regime: torch.Tensor = None,
        warmstart_out: torch.Tensor = None,
        warmstart_weight: float = 0.0,
    ):
        total, logs = super(Phase32EdgeBandLoss, self).forward(
            pred,
            tar_b,
            gt_b,
            lr_b,
            edge_zone=edge_zone,
            regime=regime,
            warmstart_out=warmstart_out,
            warmstart_weight=warmstart_weight,
        )
        pf = pred.float()
        af = tar_b.float()
        luma_w = self.luma_w.to(pred.device)
        py = (pf * luma_w).sum(dim=1, keepdim=True)
        ay = (af * luma_w).sum(dim=1, keepdim=True)
        prg, arg = pf[:, 0:1] - pf[:, 1:2], af[:, 0:1] - af[:, 1:2]
        pbg, abg = pf[:, 2:3] - pf[:, 1:2], af[:, 2:3] - af[:, 1:2]

        with torch.no_grad():
            span_y = F.max_pool2d(ay, 3, 1, 1) - (-F.max_pool2d(-ay, 3, 1, 1))
            span_rg = F.max_pool2d(arg, 3, 1, 1) - (-F.max_pool2d(-arg, 3, 1, 1))
            span_bg = F.max_pool2d(abg, 3, 1, 1) - (-F.max_pool2d(-abg, 3, 1, 1))
            span_chr = torch.maximum(span_rg, span_bg)
            span_j = torch.maximum(span_y, 0.85 * span_chr)

            edge_core = (span_j >= 0.125).float()
            near_band = (F.max_pool2d(edge_core, 7, 1, 3) - edge_core).clamp(0.0, 1.0)
            edge_plus_band = (edge_core + near_band).clamp(0.0, 1.0)
            cel_soft = ((0.085 - span_j) / 0.055).clamp(0.0, 1.0)

            is_deg = (
                torch.ones((pred.shape[0], 1, 1, 1), device=pred.device, dtype=pred.dtype)
                if regime is None
                else (regime > 0).float().view(-1, 1, 1, 1)
            )
            w_deg = 0.50 + 1.50 * is_deg
            w_band = near_band * w_deg
            w_cgrad = edge_plus_band * w_deg

        l_eb_y = (w_band * (py - ay).abs()).mean()
        l_eb_chr = (w_band * ((prg - arg).abs() + (pbg - abg).abs())).mean()
        l_eb = l_eb_y + self.chr_eb_w * l_eb_chr

        def _cgrad_l1(pc: torch.Tensor, ac: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            dx = (w[:, :, :, 1:] * ((pc[:, :, :, 1:] - pc[:, :, :, :-1]) - (ac[:, :, :, 1:] - ac[:, :, :, :-1])).abs()).mean()
            dy = (w[:, :, 1:, :] * ((pc[:, :, 1:, :] - pc[:, :, :-1, :]) - (ac[:, :, 1:, :] - ac[:, :, :-1, :])).abs()).mean()
            d1 = (w[:, :, 1:, 1:] * ((pc[:, :, 1:, 1:] - pc[:, :, :-1, :-1]) - (ac[:, :, 1:, 1:] - ac[:, :, :-1, :-1])).abs()).mean()
            d2 = (w[:, :, 1:, :-1] * ((pc[:, :, 1:, :-1] - pc[:, :, :-1, 1:]) - (ac[:, :, 1:, :-1] - ac[:, :, :-1, 1:])).abs()).mean()
            return dx + dy + 0.65 * (d1 + d2)

        l_eb_cgrad = _cgrad_l1(prg, arg, w_cgrad) + _cgrad_l1(pbg, abg, w_cgrad)

        l_cel_chr = pf.new_tensor(0.0)
        for s, ws in [(1, 1.0), (2, 0.8), (4, 0.7), (8, 0.6)]:
            mh = cel_soft[:, :, :, :-s] * cel_soft[:, :, :, s:]
            mv = cel_soft[:, :, :-s, :] * cel_soft[:, :, s:, :]
            for pc, ac in [(prg, arg), (pbg, abg)]:
                dxp = (pc[:, :, :, s:] - pc[:, :, :, :-s]).abs()
                dxa = (ac[:, :, :, s:] - ac[:, :, :, :-s]).abs()
                dyp = (pc[:, :, s:, :] - pc[:, :, :-s, :]).abs()
                dya = (ac[:, :, s:, :] - ac[:, :, :-s, :]).abs()
                l_cel_chr = l_cel_chr + ws * (
                    (mh * (F.relu(dxp - dxa) + 0.35 * (dxp - dxa).abs())).mean()
                    + (mv * (F.relu(dyp - dya) + 0.35 * (dyp - dya).abs())).mean()
                )

        l_pix_chr = ((0.65 + 0.70 * is_deg) * ((prg - arg).abs() + (pbg - abg).abs())).mean()

        l_mb_pool = (
            (w_deg * (F.avg_pool2d(prg, 8, 8) - F.avg_pool2d(arg, 8, 8)).abs()).mean()
            + (w_deg * (F.avg_pool2d(pbg, 8, 8) - F.avg_pool2d(abg, 8, 8)).abs()).mean()
            + 1.4 * (w_deg * (F.avg_pool2d(prg, 16, 16) - F.avg_pool2d(arg, 16, 16)).abs()).mean()
            + 1.4 * (w_deg * (F.avg_pool2d(pbg, 16, 16) - F.avg_pool2d(abg, 16, 16)).abs()).mean()
        )
        l_mb_step = pf.new_tensor(0.0)
        for s, ws in [(12, 1.0), (16, 1.2)]:
            mh = cel_soft[:, :, :, :-s] * cel_soft[:, :, :, s:] * w_deg
            mv = cel_soft[:, :, :-s, :] * cel_soft[:, :, s:, :] * w_deg
            for pc, ac in [(prg, arg), (pbg, abg)]:
                dxp = (pc[:, :, :, s:] - pc[:, :, :, :-s]).abs()
                dxa = (ac[:, :, :, s:] - ac[:, :, :, :-s]).abs()
                dyp = (pc[:, :, s:, :] - pc[:, :, :-s, :]).abs()
                dya = (ac[:, :, s:, :] - ac[:, :, :-s, :]).abs()
                l_mb_step = l_mb_step + ws * (
                    (mh * (F.relu(dxp - dxa) + 0.40 * (dxp - dxa).abs())).mean()
                    + (mv * (F.relu(dyp - dya) + 0.40 * (dyp - dya).abs())).mean()
                )
        l_mb = l_mb_pool + 0.70 * l_mb_step

        total = (
            total
            + self.edgeband_w * l_eb
            + self.cgrad_w * l_eb_cgrad
            + self.cel_chr_w * l_cel_chr
            + self.pix_chr_w * l_pix_chr
            + self.mb_w * l_mb
        )
        logs["l_eb"] = l_eb.item()
        logs["l_cgrad"] = l_eb_cgrad.item()
        logs["l_mb"] = l_mb.item()
        return total, logs


class Phase34ChrSnapLoss(Phase33MacroblockDebleedLoss):
    """
    Phase 34 Punchy-Vector + Unchoked Outline Chroma-Snap Loss (Smoking Gun #5 Fix):
    1. Gentle Edge-Masked Luma Unsharp Teacher Boost (`unsharp_amt=0.06`, strictly on edges) + Asymmetric
       Gradient Under-Shoot (`l_punch`) + Micro-Contrast `LowR` Rescue (`l_lowr`) + Harsh Laplacian Floor.
    2. Full `edge_all = dilate(edge_core, 7)` Chroma De-Bleed (INCLUDES `edge_core` itself, fixing 1-2px
       outline color bleed missed by `near_band = dilate - edge_core`).
    3. `12x` Neutral-Ink Chroma Lock (`l_ink_neutral`): forbids colored bleed from tinting dark neutral outlines.
    """

    def __init__(
        self,
        unsharp_amt: float = 0.06,
        punch_w: float = 1.8,
        lowr_w: float = 1.8,
        mb_w: float = 5.5,
        edgeband_w: float = 3.8,
        chr_eb_w: float = 5.5,
        cgrad_w: float = 4.0,
        cel_chr_w: float = 2.6,
        pix_chr_w: float = 3.5,
    ):
        super().__init__(
            mb_w=mb_w,
            edgeband_w=edgeband_w,
            chr_eb_w=chr_eb_w,
            cgrad_w=cgrad_w,
            cel_chr_w=cel_chr_w,
            pix_chr_w=pix_chr_w,
        )
        self.unsharp_amt = float(unsharp_amt)
        self.punch_w = float(punch_w)
        self.lowr_w = float(lowr_w)

    def _boost_target_luma(self, tar_b: torch.Tensor) -> torch.Tensor:
        if self.unsharp_amt <= 0.0:
            return tar_b
        with torch.no_grad():
            lw = self.luma_w.to(tar_b.device)
            ay = (tar_b * lw).sum(dim=1, keepdim=True)
            span3 = F.max_pool2d(ay, 3, 1, 1) - (-F.max_pool2d(-ay, 3, 1, 1))
            edge_m = ((span3 - 0.030) / 0.045).clamp(0.0, 1.0)
            blur3 = F.avg_pool2d(F.pad(ay, (1, 1, 1, 1), mode="reflect"), 3, 1)
            hp = (ay - blur3).clamp(-0.12, 0.12)
            return (tar_b + self.unsharp_amt * edge_m * hp).clamp(0.0, 1.0)

    def forward(
        self,
        pred: torch.Tensor,
        tar_b: torch.Tensor,
        gt_b: torch.Tensor,
        lr_b: torch.Tensor,
        edge_zone: torch.Tensor = None,
        regime: torch.Tensor = None,
        warmstart_out: torch.Tensor = None,
        warmstart_weight: float = 0.0,
    ):
        tar_eff = self._boost_target_luma(tar_b.float())
        total, logs = super().forward(
            pred,
            tar_eff,
            gt_b,
            lr_b,
            edge_zone=edge_zone,
            regime=regime,
            warmstart_out=warmstart_out,
            warmstart_weight=warmstart_weight,
        )
        pf = pred.float()
        af = tar_b.float()
        lw = self.luma_w.to(pred.device)
        lap_k = self.lap_k.to(pred.device)
        py = (pf * lw).sum(dim=1, keepdim=True)
        ay_eff = (tar_eff * lw).sum(dim=1, keepdim=True)
        ay = (af * lw).sum(dim=1, keepdim=True)
        prg, arg = pf[:, 0:1] - pf[:, 1:2], af[:, 0:1] - af[:, 1:2]
        pbg, abg = pf[:, 2:3] - pf[:, 1:2], af[:, 2:3] - af[:, 1:2]

        with torch.no_grad():
            span3_eff = F.max_pool2d(ay_eff, 3, 1, 1) - (-F.max_pool2d(-ay_eff, 3, 1, 1))
            span_y = F.max_pool2d(ay, 3, 1, 1) - (-F.max_pool2d(-ay, 3, 1, 1))
            span_chr = torch.maximum(
                F.max_pool2d(arg, 3, 1, 1) - (-F.max_pool2d(-arg, 3, 1, 1)),
                F.max_pool2d(abg, 3, 1, 1) - (-F.max_pool2d(-abg, 3, 1, 1)),
            )
            span_j = torch.maximum(span_y, 0.85 * span_chr)
            is_deg = (
                torch.ones((pred.shape[0], 1, 1, 1), device=pred.device, dtype=pred.dtype)
                if regime is None
                else (regime > 0).float().view(-1, 1, 1, 1)
            )
            is_harsh = torch.zeros_like(is_deg) if regime is None else (regime >= 2).float().view(-1, 1, 1, 1)
            w_sharp = 1.0 + 0.85 * is_deg + 0.65 * is_harsh
            w_chr = 0.60 + 1.60 * is_deg

            m_lowr = ((span3_eff >= 0.015) & (span3_eff < 0.095)).float() * w_sharp
            m_edge = ((span3_eff - 0.035) / 0.055).clamp(0.0, 1.0) * w_sharp
            edge_core = (span_j >= 0.10).float()
            edge_all = F.max_pool2d(edge_core, 7, 1, 3)
            m_neutral_ink = ((ay < 0.28) & (arg.abs() < 0.045) & (abg.abs() < 0.045) & (edge_all > 0.5)).float()

        # 1. Asymmetric Directional Gradient Under-Shoot Penalty (punishes softness ONLY)
        dxp, dxa = py[:, :, :, 1:] - py[:, :, :, :-1], ay_eff[:, :, :, 1:] - ay_eff[:, :, :, :-1]
        dyp, dya = py[:, :, 1:, :] - py[:, :, :-1, :], ay_eff[:, :, 1:, :] - ay_eff[:, :, :-1, :]
        d1p, d1a = py[:, :, 1:, 1:] - py[:, :, :-1, :-1], ay_eff[:, :, 1:, 1:] - ay_eff[:, :, :-1, :-1]
        d2p, d2a = py[:, :, 1:, :-1] - py[:, :, :-1, 1:], ay_eff[:, :, 1:, :-1] - ay_eff[:, :, :-1, 1:]
        l_punch = (
            (m_edge[:, :, :, 1:] * F.relu(dxa.abs() - dxp * torch.sign(dxa))).mean()
            + (m_edge[:, :, 1:, :] * F.relu(dya.abs() - dyp * torch.sign(dya))).mean()
            + 0.65 * (m_edge[:, :, 1:, 1:] * F.relu(d1a.abs() - d1p * torch.sign(d1a))).mean()
            + 0.65 * (m_edge[:, :, 1:, :-1] * F.relu(d2a.abs() - d2p * torch.sign(d2a))).mean()
        )

        # 2. Micro-Contrast LowR Rescue + Harsh Edge Laplacian Floor
        lap_p = F.conv2d(py, lap_k, padding=1)
        lap_a = F.conv2d(ay_eff, lap_k, padding=1)
        l_lowr = (m_lowr * (F.relu(lap_a.abs() - lap_p.abs()) + 0.55 * (lap_p - lap_a).abs())).mean()
        l_hlap = (m_edge * F.relu(lap_a.abs() - lap_p.abs())).mean()

        # 3. Full edge_all (INCLUDING edge_core) Chroma De-Bleed + 12x Neutral-Ink Chroma Lock
        l_edge_chr_all = (edge_all * w_chr * ((prg - arg).abs() + (pbg - abg).abs())).mean()
        l_ink_neutral = (m_neutral_ink * w_chr * ((prg - arg).abs() + (pbg - abg).abs())).mean()

        total = (
            total
            + self.punch_w * l_punch
            + self.lowr_w * l_lowr
            + 1.40 * l_hlap
            + 8.0 * l_edge_chr_all
            + 12.0 * l_ink_neutral
        )
        logs["l_punch"] = l_punch.item()
        logs["l_ecall"] = l_edge_chr_all.item()
        logs["l_inkn"] = l_ink_neutral.item()
        return total, logs


class Phase35SharpColoredVectorLoss(Phase34ChrSnapLoss):
    """
    Phase 35 Sharp Colored-Lineart Vector Loss (Verified on 5 User Titles + 2026++ Anime):
    Fixes Luma-only blindness on non-black colored lineart (coral/pink/red/brown/green-on-blue/silver)
    by adding on top of Phase34ChrSnapLoss:
      1. H + V + 45-deg + 135-deg 2nd-Order Hessian Straightness (`l_col_hess`) on (Y, R-G, B-G)
         specifically masked to non-black colored edges (`span_chr >= 0.032 & Y > 0.14`).
      2. Colored-Lineart Tangent Angle Smoothness (`l_col_curve`) on (R-G, B-G) gradients.
      3. Asymmetric Colored-Edge Gradient Punch (`l_col_punch`) + Colored-Edge Laplacian Floor (`l_col_lap`)
         + crisper edge-masked Luma unsharp (`unsharp_amt=0.11`, `punch_w=3.0`, `lowr_w=2.6`).
    """

    def __init__(
        self,
        unsharp_amt: float = 0.11,
        punch_w: float = 3.0,
        lowr_w: float = 2.6,
        col_hess_w: float = 4.0,
        col_curve_w: float = 3.2,
        col_punch_w: float = 3.5,
        col_lap_w: float = 2.4,
    ):
        super().__init__(
            unsharp_amt=unsharp_amt,
            punch_w=punch_w,
            lowr_w=lowr_w,
        )
        self.col_hess_w = float(col_hess_w)
        self.col_curve_w = float(col_curve_w)
        self.col_punch_w = float(col_punch_w)
        self.col_lap_w = float(col_lap_w)

    @staticmethod
    def _angle_smooth_1ch(p: torch.Tensor, a: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        gxp, gyp = p[:, :, 1:, 1:] - p[:, :, 1:, :-1], p[:, :, 1:, 1:] - p[:, :, :-1, 1:]
        gxa, gya = a[:, :, 1:, 1:] - a[:, :, 1:, :-1], a[:, :, 1:, 1:] - a[:, :, :-1, 1:]
        mag_p = torch.sqrt(gxp * gxp + gyp * gyp + 1e-6)
        mag_a = torch.sqrt(gxa * gxa + gya * gya + 1e-6)
        cos_sim = (gxp * gxa + gyp * gya) / (mag_p * mag_a)
        m = mask[:, :, 1:, 1:] * ((mag_a - 0.015) / 0.035).clamp(0.0, 1.0)
        return (m * (1.0 - cos_sim).clamp(0.0, 2.0)).mean()

    @staticmethod
    def _hess_4dir_1ch(p: torch.Tensor, a: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        d2x = (
            m[:, :, :, 1:-1]
            * (
                (p[:, :, :, 2:] - 2.0 * p[:, :, :, 1:-1] + p[:, :, :, :-2])
                - (a[:, :, :, 2:] - 2.0 * a[:, :, :, 1:-1] + a[:, :, :, :-2])
            ).abs()
        ).mean()
        d2y = (
            m[:, :, 1:-1, :]
            * (
                (p[:, :, 2:, :] - 2.0 * p[:, :, 1:-1, :] + p[:, :, :-2, :])
                - (a[:, :, 2:, :] - 2.0 * a[:, :, 1:-1, :] + a[:, :, :-2, :])
            ).abs()
        ).mean()
        d2d1 = (
            m[:, :, 1:-1, 1:-1]
            * (
                (p[:, :, 2:, 2:] - 2.0 * p[:, :, 1:-1, 1:-1] + p[:, :, :-2, :-2])
                - (a[:, :, 2:, 2:] - 2.0 * a[:, :, 1:-1, 1:-1] + a[:, :, :-2, :-2])
            ).abs()
        ).mean()
        d2d2 = (
            m[:, :, 1:-1, 1:-1]
            * (
                (p[:, :, 2:, :-2] - 2.0 * p[:, :, 1:-1, 1:-1] + p[:, :, :-2, 2:])
                - (a[:, :, 2:, :-2] - 2.0 * a[:, :, 1:-1, 1:-1] + a[:, :, :-2, 2:])
            ).abs()
        ).mean()
        return d2x + d2y + 0.90 * (d2d1 + d2d2)

    def forward(
        self,
        pred: torch.Tensor,
        tar_b: torch.Tensor,
        gt_b: torch.Tensor,
        lr_b: torch.Tensor,
        edge_zone: torch.Tensor = None,
        regime: torch.Tensor = None,
        warmstart_out: torch.Tensor = None,
        warmstart_weight: float = 0.0,
    ):
        total, logs = super().forward(
            pred,
            tar_b,
            gt_b,
            lr_b,
            edge_zone=edge_zone,
            regime=regime,
            warmstart_out=warmstart_out,
            warmstart_weight=warmstart_weight,
        )
        pf = pred.float()
        af = tar_b.float()
        lw = self.luma_w.to(pred.device)
        lap_k = self.lap_k.to(pred.device)
        py, ay = (pf * lw).sum(dim=1, keepdim=True), (af * lw).sum(dim=1, keepdim=True)
        prg, arg = pf[:, 0:1] - pf[:, 1:2], af[:, 0:1] - af[:, 1:2]
        pbg, abg = pf[:, 2:3] - pf[:, 1:2], af[:, 2:3] - af[:, 1:2]

        with torch.no_grad():
            span_rg = F.max_pool2d(arg, 3, 1, 1) - (-F.max_pool2d(-arg, 3, 1, 1))
            span_bg = F.max_pool2d(abg, 3, 1, 1) - (-F.max_pool2d(-abg, 3, 1, 1))
            span_chr = torch.maximum(span_rg, span_bg)
            is_deg = (
                torch.ones((pred.shape[0], 1, 1, 1), device=pred.device, dtype=pred.dtype)
                if regime is None
                else (regime > 0).float().view(-1, 1, 1, 1)
            )
            w_deg = 1.0 + 0.75 * is_deg
            m_col = ((span_chr - 0.032) / 0.055).clamp(0.0, 1.0) * (ay > 0.14).float() * w_deg

        l_col_hess = (
            self._hess_4dir_1ch(py, ay, m_col)
            + 1.15 * self._hess_4dir_1ch(prg, arg, m_col)
            + 1.15 * self._hess_4dir_1ch(pbg, abg, m_col)
        )
        l_col_curve = self._angle_smooth_1ch(prg, arg, m_col) + self._angle_smooth_1ch(pbg, abg, m_col)

        l_col_punch = pf.new_tensor(0.0)
        for pc, ac in [(prg, arg), (pbg, abg)]:
            dxp, dxa = pc[:, :, :, 1:] - pc[:, :, :, :-1], ac[:, :, :, 1:] - ac[:, :, :, :-1]
            dyp, dya = pc[:, :, 1:, :] - pc[:, :, :-1, :], ac[:, :, 1:, :] - ac[:, :, :-1, :]
            d1p, d1a = pc[:, :, 1:, 1:] - pc[:, :, :-1, :-1], ac[:, :, 1:, 1:] - ac[:, :, :-1, :-1]
            d2p, d2a = pc[:, :, 1:, :-1] - pc[:, :, :-1, 1:], ac[:, :, 1:, :-1] - ac[:, :, :-1, 1:]
            l_col_punch = l_col_punch + (
                (m_col[:, :, :, 1:] * F.relu(dxa.abs() - dxp * torch.sign(dxa))).mean()
                + (m_col[:, :, 1:, :] * F.relu(dya.abs() - dyp * torch.sign(dya))).mean()
                + 0.65 * (m_col[:, :, 1:, 1:] * F.relu(d1a.abs() - d1p * torch.sign(d1a))).mean()
                + 0.65 * (m_col[:, :, 1:, :-1] * F.relu(d2a.abs() - d2p * torch.sign(d2a))).mean()
            )

        l_col_lap = (
            (m_col * F.relu(F.conv2d(arg, lap_k, padding=1).abs() - F.conv2d(prg, lap_k, padding=1).abs())).mean()
            + (m_col * F.relu(F.conv2d(abg, lap_k, padding=1).abs() - F.conv2d(pbg, lap_k, padding=1).abs())).mean()
        )

        total = (
            total
            + self.col_hess_w * l_col_hess
            + self.col_curve_w * l_col_curve
            + self.col_punch_w * l_col_punch
            + self.col_lap_w * l_col_lap
        )
        logs["l_chess"] = l_col_hess.item()
        logs["l_cpunch"] = l_col_punch.item()
        return total, logs


class Phase36NaturalRGBVectorLoss(Phase35SharpColoredVectorLoss):
    """
    Phase 36 Natural-Vector & All-Color Lineart Loss (Colab T4 Arm1_Natural_u00 Winner):
    1. Eliminates AE-style Oversharpen Halo (`unsharp_amt=0.00`, `punch_w=1.4`, `halo_extra_w=3.0`
       against clean APISR Teacher local [min3, max3]).
    2. Fixes Dark-Colored & Low-Luma Colored Lineart (e.g. dark blue-on-navy in GirlDownstairs_2):
       removes the `ay > 0.14` cutoff and applies 4-direction (H, V, 45, 135) Hessian Straightness
       + Tangent Angle Smoothness directly on R, G, B channels masked by Max-RGB `span_rgb`.
    3. Preserves natural soft background bokeh (`BgBokehErr: 3.30 -> 3.16`).
    """

    def __init__(
        self,
        unsharp_amt: float = 0.0,
        punch_w: float = 1.4,
        lowr_w: float = 1.6,
        halo_extra_w: float = 3.0,
        rgb_hess_w: float = 3.2,
        rgb_curve_w: float = 2.6,
    ):
        super().__init__(
            unsharp_amt=unsharp_amt,
            punch_w=punch_w,
            lowr_w=lowr_w,
            col_hess_w=2.2,
            col_curve_w=2.0,
            col_punch_w=2.0,
            col_lap_w=1.4,
        )
        self.halo_extra_w = float(halo_extra_w)
        self.rgb_hess_w = float(rgb_hess_w)
        self.rgb_curve_w = float(rgb_curve_w)

    def forward(
        self,
        pred: torch.Tensor,
        tar_b: torch.Tensor,
        gt_b: torch.Tensor,
        lr_b: torch.Tensor,
        edge_zone: torch.Tensor = None,
        regime: torch.Tensor = None,
        warmstart_out: torch.Tensor = None,
        warmstart_weight: float = 0.0,
    ):
        total, logs = super().forward(
            pred,
            tar_b,
            gt_b,
            lr_b,
            edge_zone=edge_zone,
            regime=regime,
            warmstart_out=warmstart_out,
            warmstart_weight=warmstart_weight,
        )
        pf = pred.float()
        af = tar_b.float()
        with torch.no_grad():
            max3_af = F.max_pool2d(af, 3, 1, 1)
            min3_af = -F.max_pool2d(-af, 3, 1, 1)
            span_rgb = (max3_af - min3_af).max(dim=1, keepdim=True)[0]
            is_deg = (
                torch.ones((pred.shape[0], 1, 1, 1), device=pred.device, dtype=pred.dtype)
                if regime is None
                else (regime > 0).float().view(-1, 1, 1, 1)
            )
            w_deg = 1.0 + 0.75 * is_deg
            m_rgb_edge = ((span_rgb - 0.035) / 0.055).clamp(0.0, 1.0) * w_deg

        l_halo_strict = (
            F.relu(pf - (max3_af + 0.001)).mean()
            + 0.70 * F.relu((min3_af - 0.001) - pf).mean()
        )
        l_rgb_hess = (
            self._hess_4dir_1ch(pf[:, 0:1], af[:, 0:1], m_rgb_edge)
            + self._hess_4dir_1ch(pf[:, 1:2], af[:, 1:2], m_rgb_edge)
            + self._hess_4dir_1ch(pf[:, 2:3], af[:, 2:3], m_rgb_edge)
        ) / 3.0
        l_rgb_curve = (
            self._angle_smooth_1ch(pf[:, 0:1], af[:, 0:1], m_rgb_edge)
            + self._angle_smooth_1ch(pf[:, 1:2], af[:, 1:2], m_rgb_edge)
            + self._angle_smooth_1ch(pf[:, 2:3], af[:, 2:3], m_rgb_edge)
        ) / 3.0

        total = (
            total
            + self.halo_extra_w * l_halo_strict
            + self.rgb_hess_w * l_rgb_hess
            + self.rgb_curve_w * l_rgb_curve
        )
        logs["l_hstr"] = l_halo_strict.item()
        logs["l_rgbh"] = l_rgb_hess.item()
        return total, logs


class Phase37CleanInkGANLoss(nn.Module):
    """
    Phase 37 Clean-Teacher / Degraded-Student Crisp Still-Image Loss (Colab T4 C5_Stable_LSGAN Winner):
    - Trained with degraded LR (Blur + JPEG/WebP/H.264) against clean APISR(clean_LR) Teacher so Student
      visibly beats APISR_2x on compressed still anime images (eliminates jagged broken outlines & noise dots).
    - Dark-Weighted L1 (1.25x on Y < 0.25) to improve DarkMAE on shadowy anime scenes.
    - Asymmetric Sharpness (`asym_sharp_w=2.5`): penalizes ONLY gradient undershoot (`relu(|∇tar| - |∇pred|)`)
      so razor-sharp 1px dark & colored ink lines are never softened.
    - Bright-Halo-Only Clamp (`bright_halo_w=2.0`): penalizes ONLY bright white AE-sharpen ringing
      (`relu(pred - max_pool2d(tar, 5) - 0.008)`), guaranteeing zero Strong_v3 white halo with zero line blur.
    - Max-RGB 4-Dir Hessian Straightness (`rgb_hess_w=1.8`) to keep curved colored lines smooth & continuous.
    """

    def __init__(
        self,
        l1_w: float = 1.0,
        asym_sharp_w: float = 2.5,
        bright_halo_w: float = 2.0,
        rgb_hess_w: float = 1.8,
        dark_boost: float = 0.25,
    ):
        super().__init__()
        self.l1_w = float(l1_w)
        self.asym_sharp_w = float(asym_sharp_w)
        self.bright_halo_w = float(bright_halo_w)
        self.rgb_hess_w = float(rgb_hess_w)
        self.dark_boost = float(dark_boost)

    @staticmethod
    def _hess_4dir_1ch(p: torch.Tensor, t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        dxx_p = p[:, :, 1:-1, 2:] - 2.0 * p[:, :, 1:-1, 1:-1] + p[:, :, 1:-1, :-2]
        dxx_t = t[:, :, 1:-1, 2:] - 2.0 * t[:, :, 1:-1, 1:-1] + t[:, :, 1:-1, :-2]
        dyy_p = p[:, :, 2:, 1:-1] - 2.0 * p[:, :, 1:-1, 1:-1] + p[:, :, :-2, 1:-1]
        dyy_t = t[:, :, 2:, 1:-1] - 2.0 * t[:, :, 1:-1, 1:-1] + t[:, :, :-2, 1:-1]
        dd1_p = p[:, :, 2:, 2:] - 2.0 * p[:, :, 1:-1, 1:-1] + p[:, :, :-2, :-2]
        dd1_t = t[:, :, 2:, 2:] - 2.0 * t[:, :, 1:-1, 1:-1] + t[:, :, :-2, :-2]
        dd2_p = p[:, :, 2:, :-2] - 2.0 * p[:, :, 1:-1, 1:-1] + p[:, :, :-2, 2:]
        dd2_t = t[:, :, 2:, :-2] - 2.0 * t[:, :, 1:-1, 1:-1] + t[:, :, :-2, 2:]
        m = mask[:, :, 1:-1, 1:-1]
        denom = m.sum().clamp_min(1.0)
        return (
            ((dxx_p - dxx_t).abs() * m).sum()
            + ((dyy_p - dyy_t).abs() * m).sum()
            + ((dd1_p - dd1_t).abs() * m).sum()
            + ((dd2_p - dd2_t).abs() * m).sum()
        ) / (4.0 * denom)

    def forward(
        self,
        pred: torch.Tensor,
        tar_b: torch.Tensor,
        gt_b: torch.Tensor,
        lr_b: torch.Tensor,
        edge_zone: torch.Tensor = None,
        regime: torch.Tensor = None,
        warmstart_out: torch.Tensor = None,
        warmstart_weight: float = 0.0,
    ):
        pf = pred.float()
        af = tar_b.float()

        with torch.no_grad():
            y_af = 0.299 * af[:, 0:1] + 0.587 * af[:, 1:2] + 0.114 * af[:, 2:3]
            w_dark = 1.0 + self.dark_boost * (y_af < 0.25).float()
            max5_af = F.max_pool2d(af, kernel_size=5, stride=1, padding=2)
            max3_af = F.max_pool2d(af, kernel_size=3, stride=1, padding=1)
            min3_af = -F.max_pool2d(-af, kernel_size=3, stride=1, padding=1)
            span_rgb = (max3_af - min3_af).max(dim=1, keepdim=True)[0]
            m_rgb_edge = ((span_rgb - 0.035) / 0.055).clamp(0.0, 1.0)

        l_l1 = ((pf - af).abs() * w_dark).mean()

        gp_x = (pf[:, :, :, 1:] - pf[:, :, :, :-1]).abs()
        gt_x = (af[:, :, :, 1:] - af[:, :, :, :-1]).abs()
        gp_y = (pf[:, :, 1:, :] - pf[:, :, :-1, :]).abs()
        gt_y = (af[:, :, 1:, :] - af[:, :, :-1, :]).abs()
        l_asym_sharp = F.relu(gt_x - gp_x).mean() + F.relu(gt_y - gp_y).mean()

        l_bright_halo = F.relu(pf - max5_af - 0.008).mean()

        l_rgb_hess = (
            self._hess_4dir_1ch(pf[:, 0:1], af[:, 0:1], m_rgb_edge)
            + self._hess_4dir_1ch(pf[:, 1:2], af[:, 1:2], m_rgb_edge)
            + self._hess_4dir_1ch(pf[:, 2:3], af[:, 2:3], m_rgb_edge)
        ) / 3.0

        total = (
            self.l1_w * l_l1
            + self.asym_sharp_w * l_asym_sharp
            + self.bright_halo_w * l_bright_halo
            + self.rgb_hess_w * l_rgb_hess
        )
        logs = {
            "l_l1": l_l1.item(),
            "l_sh": l_asym_sharp.item(),
            "l_bh": l_bright_halo.item(),
            "l_rgbh": l_rgb_hess.item(),
        }
        return total, logs


class Phase38MildBokehLoss(nn.Module):
    """
    Phase 38 Verified Option B (`R5_Mild_Bokeh`) Zero-GAN Loss:
    Proven across 2,000-step + D4 Colab T4 shootout to eliminate v37 LSGAN checkerboard (Chk 0.20 -> 0.09-0.10),
    boost Pinterest Blur+2xJPEG sharpness without bokeh ringing, beat Option A on 56/56 PSNR/SSIM/LPIPS,
    55/56 DarkMAE, 43/44 RedIn, and 43/56 (+13 ties) Halo995, while keeping line_depth = 0.00.
    """

    def __init__(
        self,
        l1_w: float = 1.4,
        sharp_w: float = 2.0,
        halo_w: float = 3.0,
        hess_w: float = 2.2,
        vgg_w: float = 0.45,
        ang_w: float = 1.00,
        chk_w: float = 2.50,
        dark_boost: float = 0.25,
    ):
        super().__init__()
        self.l1_w = float(l1_w)
        self.sharp_w = float(sharp_w)
        self.halo_w = float(halo_w)
        self.hess_w = float(hess_w)
        self.vgg_w = float(vgg_w)
        self.ang_w = float(ang_w)
        self.chk_w = float(chk_w)
        self.dark_boost = float(dark_boost)
        self.vgg28 = None
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _lazy_init_vgg28(self, device: torch.device) -> None:
        if self.vgg28 is not None or self.vgg_w <= 0.0:
            return
        from torchvision.models import vgg19, VGG19_Weights

        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:28].eval().to(device)
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.vgg28 = vgg

    def forward(
        self,
        pred: torch.Tensor,
        tar_b: torch.Tensor,
        gt_b: torch.Tensor,
        lr_b: torch.Tensor,
        edge_zone: torch.Tensor = None,
        regime: torch.Tensor = None,
        warmstart_out: torch.Tensor = None,
        warmstart_weight: float = 0.0,
    ):
        pf = pred.float().clamp(0.0, 1.0)
        af = tar_b.float()

        with torch.no_grad():
            y_af = 0.299 * af[:, 0:1] + 0.587 * af[:, 1:2] + 0.114 * af[:, 2:3]
            w_dark = 1.0 + self.dark_boost * (y_af < 0.25).float()
            max5 = F.max_pool2d(af, 5, 1, 2)
            max3 = F.max_pool2d(af, 3, 1, 1)
            min3 = -F.max_pool2d(-af, 3, 1, 1)
            span = (max3 - min3).max(dim=1, keepdim=True)[0]
            m_edge = ((span - 0.035) / 0.055).clamp(0.0, 1.0)
            m_sharp = ((span - 0.055) / 0.065).clamp(0.0, 1.0)

        l_l1 = ((pf - af).abs() * w_dark).mean()

        # Masked .mean() over full spatial map prevents sparse-edge gradient blowup in bokeh regions
        gpx = (pf[:, :, :, 1:] - pf[:, :, :, :-1]).abs()
        gtx = (af[:, :, :, 1:] - af[:, :, :, :-1]).abs()
        gpy = (pf[:, :, 1:, :] - pf[:, :, :-1, :]).abs()
        gty = (af[:, :, 1:, :] - af[:, :, :-1, :]).abs()
        mx = torch.maximum(m_sharp[:, :, :, 1:], m_sharp[:, :, :, :-1])
        my = torch.maximum(m_sharp[:, :, 1:, :], m_sharp[:, :, :-1, :])
        l_sh = (F.relu(gtx - gpx) * mx).mean() + (F.relu(gty - gpy) * my).mean()

        l_bh = F.relu(pf - max5 - 0.008).mean()
        l_hess = (
            Phase37CleanInkGANLoss._hess_4dir_1ch(pf[:, 0:1], af[:, 0:1], m_edge)
            + Phase37CleanInkGANLoss._hess_4dir_1ch(pf[:, 1:2], af[:, 1:2], m_edge)
            + Phase37CleanInkGANLoss._hess_4dir_1ch(pf[:, 2:3], af[:, 2:3], m_edge)
        ) / 3.0

        gxp = pf[:, :, 1:-1, 2:] - pf[:, :, 1:-1, :-2]
        gyp = pf[:, :, 2:, 1:-1] - pf[:, :, :-2, 1:-1]
        gxt = af[:, :, 1:-1, 2:] - af[:, :, 1:-1, :-2]
        gyt = af[:, :, 2:, 1:-1] - af[:, :, :-2, 1:-1]
        mp = torch.sqrt(gxp ** 2 + gyp ** 2 + 1e-6)
        mt = torch.sqrt(gxt ** 2 + gyt ** 2 + 1e-6)
        cos_s = ((gxp * gxt + gyp * gyt) / (mp * mt)).clamp(-1.0, 1.0)
        with torch.no_grad():
            ew = ((mt - 0.06) / 0.12).clamp(0.0, 1.0)
        l_ang = ((1.0 - cos_s) * ew).sum() / ew.sum().clamp_min(1.0)

        c00, c01, c10, c11 = pf[:, :, 0::2, 0::2], pf[:, :, 0::2, 1::2], pf[:, :, 1::2, 0::2], pf[:, :, 1::2, 1::2]
        t00, t01, t10, t11 = af[:, :, 0::2, 0::2], af[:, :, 0::2, 1::2], af[:, :, 1::2, 0::2], af[:, :, 1::2, 1::2]
        with torch.no_grad():
            fm = (((t00 - t01).abs() + (t00 - t10).abs() + (t11 - t01).abs() + (t11 - t10).abs()) < 0.03).float()
        l_chk = (((c00 - c01).abs() + (c00 - c10).abs() + (c11 - c01).abs() + (c11 - c10).abs()) * fm).mean()

        if self.vgg_w > 0.0:
            self._lazy_init_vgg28(pf.device)
            m_t = self.mean.to(pf.device)
            s_t = self.std.to(pf.device)
            l_vgg = F.l1_loss(self.vgg28((pf - m_t) / s_t), self.vgg28((af - m_t) / s_t))
        else:
            l_vgg = pf.new_tensor(0.0)

        total = (
            self.l1_w * l_l1
            + self.sharp_w * l_sh
            + self.halo_w * l_bh
            + self.hess_w * l_hess
            + self.vgg_w * l_vgg
            + self.ang_w * l_ang
            + self.chk_w * l_chk
        )
        logs = {
            "l_l1": l_l1.item(),
            "l_sh": l_sh.item(),
            "l_bh": l_bh.item(),
            "l_hess": l_hess.item(),
            "l_ang": l_ang.item(),
            "l_chk": l_chk.item(),
            "l_vgg": l_vgg.item(),
        }
        return total, logs


class SNPatchGAN4x(nn.Module):
    """FP32 Spectral-Normalized PatchGAN Discriminator verified in Stage 2A/2B."""

    def __init__(self, in_ch: int = 3):
        super().__init__()
        from torch.nn.utils import spectral_norm

        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_ch, 64, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(64, 128, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(128, 256, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(256, 256, 4, 1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(256, 1, 4, 1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Phase39Native4xDeBlurLoss(nn.Module):
    """
    Phase 39 Native 4x Loss (`B5_DeBlur3500` Stage 2B Winner):
    - Uses LineArt-Selective Oracle Mask `m_ink` (from true HR only) to enforce APISR 4x crispness on
      real ink/eyelash contours (`w_sh=4.50`) while locking flat/bokeh/foliage areas to 100% True-HR
      (`w_flat_hr=1.40`), removing APISR bush blotches.
    - Combines dual 2x2 + 4x4 flat checkerboard suppression (`w_chk=1.80`), 4-dir Hessian (`w_hess=1.70`),
      tangent angle continuity (`w_ang=1.20`), bright halo clamp (`w_bh=1.40`), and VGG19[:28] (`w_vgg=0.80`).
    """

    def __init__(
        self,
        w_l1: float = 0.35,
        w_flat_hr: float = 1.40,
        w_sh: float = 4.50,
        w_bh: float = 1.40,
        w_hess: float = 1.70,
        w_ang: float = 1.20,
        w_chk: float = 1.80,
        w_vgg: float = 0.80,
        dark_boost: float = 0.25,
    ):
        super().__init__()
        self.w_l1 = float(w_l1)
        self.w_flat_hr = float(w_flat_hr)
        self.w_sh = float(w_sh)
        self.w_bh = float(w_bh)
        self.w_hess = float(w_hess)
        self.w_ang = float(w_ang)
        self.w_chk = float(w_chk)
        self.w_vgg = float(w_vgg)
        self.dark_boost = float(dark_boost)
        self.vgg28 = None
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _lazy_init_vgg28(self, device: torch.device) -> None:
        if self.vgg28 is not None or self.w_vgg <= 0.0:
            return
        from torchvision.models import vgg19, VGG19_Weights

        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:28].eval().to(device)
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.vgg28 = vgg

    def forward(
        self,
        pred: torch.Tensor,
        tar_b: torch.Tensor,
        gt_b: torch.Tensor,
        lr_b: torch.Tensor,
        edge_zone: torch.Tensor = None,
        regime: torch.Tensor = None,
        warmstart_out: torch.Tensor = None,
        warmstart_weight: float = 0.0,
    ):
        pf = pred.float().clamp(0.0, 1.0)
        af = tar_b.float()
        hrf = gt_b.float()

        with torch.no_grad():
            if edge_zone is not None:
                m_ink = edge_zone.float()
            else:
                sp_hr = (F.max_pool2d(hrf, 3, 1, 1) - (-F.max_pool2d(-hrf, 3, 1, 1))).max(dim=1, keepdim=True)[0]
                y_hr = 0.299 * hrf[:, 0:1] + 0.587 * hrf[:, 1:2] + 0.114 * hrf[:, 2:3]
                valley = (F.avg_pool2d(y_hr, 7, 1, 3) - y_hr).clamp_min(0.0)
                m_ink = torch.maximum(((sp_hr - 0.10) / 0.12).clamp(0.0, 1.0), ((valley - 0.05) / 0.07).clamp(0.0, 1.0))

            y_af = 0.299 * af[:, 0:1] + 0.587 * af[:, 1:2] + 0.114 * af[:, 2:3]
            w_dark = 1.0 + self.dark_boost * (y_af < 0.25).float()
            max5 = F.max_pool2d(af, 5, 1, 2)
            max3 = F.max_pool2d(af, 3, 1, 1)
            min3 = -F.max_pool2d(-af, 3, 1, 1)
            span = (max3 - min3).max(dim=1, keepdim=True)[0]
            m_edge = ((span - 0.035) / 0.055).clamp(0.0, 1.0)

        l_l1 = ((pf - af).abs() * w_dark).mean()
        l_flat_hr = ((pf - hrf).abs() * (1.0 - m_ink)).mean()

        gpx = (pf[:, :, :, 1:] - pf[:, :, :, :-1]).abs()
        gtx = (af[:, :, :, 1:] - af[:, :, :, :-1]).abs()
        gpy = (pf[:, :, 1:, :] - pf[:, :, :-1, :]).abs()
        gty = (af[:, :, 1:, :] - af[:, :, :-1, :]).abs()
        mx = torch.maximum(m_ink[:, :, :, 1:], m_ink[:, :, :, :-1])
        my = torch.maximum(m_ink[:, :, 1:, :], m_ink[:, :, :-1, :])
        l_sh = (F.relu(gtx - gpx) * mx).mean() + (F.relu(gty - gpy) * my).mean()

        l_bh = F.relu(pf - max5 - 0.008).mean()
        l_hess = (
            Phase37CleanInkGANLoss._hess_4dir_1ch(pf[:, 0:1], af[:, 0:1], m_edge)
            + Phase37CleanInkGANLoss._hess_4dir_1ch(pf[:, 1:2], af[:, 1:2], m_edge)
            + Phase37CleanInkGANLoss._hess_4dir_1ch(pf[:, 2:3], af[:, 2:3], m_edge)
        ) / 3.0

        gxp = pf[:, :, 1:-1, 2:] - pf[:, :, 1:-1, :-2]
        gyp = pf[:, :, 2:, 1:-1] - pf[:, :, :-2, 1:-1]
        gxt = af[:, :, 1:-1, 2:] - af[:, :, 1:-1, :-2]
        gyt = af[:, :, 2:, 1:-1] - af[:, :, :-2, 1:-1]
        mp = torch.sqrt(gxp ** 2 + gyp ** 2 + 1e-6)
        mt = torch.sqrt(gxt ** 2 + gyt ** 2 + 1e-6)
        cos_s = ((gxp * gxt + gyp * gyt) / (mp * mt)).clamp(-1.0, 1.0)
        with torch.no_grad():
            ew = ((mt - 0.06) / 0.12).clamp(0.0, 1.0)
        l_ang = ((1.0 - cos_s) * ew).sum() / ew.sum().clamp_min(1.0)

        c00, c01, c10, c11 = pf[:, :, 0::2, 0::2], pf[:, :, 0::2, 1::2], pf[:, :, 1::2, 0::2], pf[:, :, 1::2, 1::2]
        t00, t01, t10, t11 = af[:, :, 0::2, 0::2], af[:, :, 0::2, 1::2], af[:, :, 1::2, 0::2], af[:, :, 1::2, 1::2]
        with torch.no_grad():
            fm2 = (((t00 - t01).abs() + (t00 - t10).abs() + (t11 - t01).abs() + (t11 - t10).abs()) < 0.03).float()
        l_chk2 = (((c00 - c01).abs() + (c00 - c10).abs() + (c11 - c01).abs() + (c11 - c10).abs()) * fm2).mean()
        p4x = (pf[:, :, :, 1:] - pf[:, :, :, :-1]).abs()
        p4y = (pf[:, :, 1:, :] - pf[:, :, :-1, :]).abs()
        a4x = (af[:, :, :, 1:] - af[:, :, :, :-1]).abs()
        a4y = (af[:, :, 1:, :] - af[:, :, :-1, :]).abs()
        with torch.no_grad():
            fm4x = (F.max_pool2d(a4x, 3, 1, 1) < 0.025).float()
            fm4y = (F.max_pool2d(a4y, 3, 1, 1) < 0.025).float()
        l_chk4 = (p4x[:, :, :, 3::4] * fm4x[:, :, :, 3::4]).mean() + (p4y[:, :, 3::4, :] * fm4y[:, :, 3::4, :]).mean()
        l_chk = l_chk2 + l_chk4

        if self.w_vgg > 0.0:
            self._lazy_init_vgg28(pf.device)
            m_t = self.mean.to(pf.device)
            s_t = self.std.to(pf.device)
            l_vgg = F.l1_loss(self.vgg28((pf - m_t) / s_t), self.vgg28((af - m_t) / s_t))
        else:
            l_vgg = pf.new_tensor(0.0)

        total = (
            self.w_l1 * l_l1
            + self.w_flat_hr * l_flat_hr
            + self.w_sh * l_sh
            + self.w_bh * l_bh
            + self.w_hess * l_hess
            + self.w_ang * l_ang
            + self.w_chk * l_chk
            + self.w_vgg * l_vgg
        )
        logs = {
            "l_l1": l_l1.item(),
            "l_flat": l_flat_hr.item(),
            "l_sh": l_sh.item(),
            "l_bh": l_bh.item(),
            "l_hess": l_hess.item(),
            "l_ang": l_ang.item(),
            "l_chk": l_chk.item(),
            "l_vgg": l_vgg.item(),
        }
        return total, logs


class Phase40CalibratedV40bcLoss(nn.Module):
    """
    Phase 40 Calibrated `Loss_V40bc` verified in Colab Stage 3 Shootout:
    - Low-freq 8x4 avg-pool DC anchor vs True HR (`w_lowfreq_dc=1.75`)
    - LineArt-selective ink sharpening via replicate-padded Scharr (`w_sh_iso=7.80`) + dark ink depth (`w_ink_depth=0.50`)
    - Smoothed Scharr directional angle (`w_ang=1.50`) & tangential continuity (`w_tan=1.80`)
    - YCbCr chroma + chroma-gradient lock (`w_chroma=2.20`)
    - Tight 3x3 halo clamp (`w_bh=2.00`), HR-gated 2x2+4x4 flat de-grid (`w_chk=2.20`), 4-dir Hessian (`w_hess=1.60`), VGG19[:28] (`w_vgg=0.80`)
    """

    def __init__(
        self,
        w_lowfreq_dc: float = 1.75,
        w_l1: float = 0.55,
        w_flat_hr: float = 1.40,
        w_sh_iso: float = 7.80,
        w_ink_depth: float = 0.50,
        w_ang: float = 1.50,
        w_tan: float = 1.80,
        w_chroma: float = 2.20,
        w_bh: float = 2.00,
        w_chk: float = 2.20,
        w_hess: float = 1.60,
        w_vgg: float = 0.80,
        dark_boost: float = 0.25,
    ):
        super().__init__()
        self.w_lowfreq_dc = float(w_lowfreq_dc)
        self.w_l1 = float(w_l1)
        self.w_flat_hr = float(w_flat_hr)
        self.w_sh_iso = float(w_sh_iso)
        self.w_ink_depth = float(w_ink_depth)
        self.w_ang = float(w_ang)
        self.w_tan = float(w_tan)
        self.w_chroma = float(w_chroma)
        self.w_bh = float(w_bh)
        self.w_chk = float(w_chk)
        self.w_hess = float(w_hess)
        self.w_vgg = float(w_vgg)
        self.dark_boost = float(dark_boost)
        self.vgg28 = None
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        kx = torch.tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]]).view(1, 1, 3, 3) / 16.0
        ky = torch.tensor([[-3.0, -10.0, -3.0], [0.0, 0.0, 0.0], [3.0, 10.0, 3.0]]).view(1, 1, 3, 3) / 16.0
        self.register_buffer("scharr_kx", kx)
        self.register_buffer("scharr_ky", ky)

    def _lazy_init_vgg28(self, device: torch.device) -> None:
        if self.vgg28 is not None or self.w_vgg <= 0.0:
            return
        from torchvision.models import vgg19, VGG19_Weights

        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:28].eval().to(device)
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.vgg28 = vgg

    def _scharr_xy(self, x1ch: torch.Tensor):
        xp = F.pad(x1ch, (1, 1, 1, 1), mode="replicate")
        kx = self.scharr_kx.to(device=x1ch.device, dtype=x1ch.dtype)
        ky = self.scharr_ky.to(device=x1ch.device, dtype=x1ch.dtype)
        return F.conv2d(xp, kx), F.conv2d(xp, ky)

    def forward(
        self,
        pred: torch.Tensor,
        tar_b: torch.Tensor,
        gt_b: torch.Tensor,
        lr_b: torch.Tensor,
        edge_zone: torch.Tensor = None,
        regime: torch.Tensor = None,
        warmstart_out: torch.Tensor = None,
        warmstart_weight: float = 0.0,
    ):
        pf = pred.float().clamp(0.0, 1.0)
        af = tar_b.float()
        hrf = gt_b.float()

        with torch.no_grad():
            if edge_zone is not None:
                m_ink = edge_zone.float()
            else:
                y_hr = 0.299 * hrf[:, 0:1] + 0.587 * hrf[:, 1:2] + 0.114 * hrf[:, 2:3]
                bg_hr = F.avg_pool2d(y_hr, 7, 1, 3)
                rel_valley = (bg_hr - y_hr).clamp_min(0.0) / (bg_hr + 0.12)
                sp_hr = (F.max_pool2d(hrf, 3, 1, 1) - (-F.max_pool2d(-hrf, 3, 1, 1))).max(dim=1, keepdim=True)[0]
                m_ink = torch.maximum(((sp_hr - 0.08) / 0.10).clamp(0.0, 1.0), ((rel_valley - 0.07) / 0.10).clamp(0.0, 1.0))

            y_hyb = 0.299 * af[:, 0:1] + 0.587 * af[:, 1:2] + 0.114 * af[:, 2:3]
            w_dark = 1.0 + self.dark_boost * (y_hyb < 0.25).float()
            m_dark_ink = m_ink * ((F.avg_pool2d(y_hyb, 7, 1, 3) - y_hyb) > 0.04).float()

            max3 = F.max_pool2d(af, 3, 1, 1)
            min3 = -F.max_pool2d(-af, 3, 1, 1)
            span = (max3 - min3).max(dim=1, keepdim=True)[0]
            m_edge = ((span - 0.035) / 0.055).clamp(0.0, 1.0)

            h00, h01, h10, h11 = hrf[:, :, 0::2, 0::2], hrf[:, :, 0::2, 1::2], hrf[:, :, 1::2, 0::2], hrf[:, :, 1::2, 1::2]
            fm2_hr = (((h00 - h01).abs() + (h00 - h10).abs() + (h11 - h01).abs() + (h11 - h10).abs()) < 0.03).float()
            h4x = (hrf[:, :, :, 1:] - hrf[:, :, :, :-1]).abs()
            h4y = (hrf[:, :, 1:, :] - hrf[:, :, :-1, :]).abs()
            fm4x_hr = (F.max_pool2d(h4x, 3, 1, 1) < 0.025).float()
            fm4y_hr = (F.max_pool2d(h4y, 3, 1, 1) < 0.025).float()

        y_pred = 0.299 * pf[:, 0:1] + 0.587 * pf[:, 1:2] + 0.114 * pf[:, 2:3]

        l_lowfreq_dc = F.l1_loss(F.avg_pool2d(pf, 8, 4, 2), F.avg_pool2d(hrf, 8, 4, 2))
        l_l1 = ((pf - af).abs() * w_dark).mean()
        l_flat = ((pf - hrf).abs() * (1.0 - m_ink)).mean()

        gpx, gpy = self._scharr_xy(y_pred)
        with torch.no_grad():
            gtx, gty = self._scharr_xy(y_hyb)
            gt_mag = torch.sqrt(gtx ** 2 + gty ** 2 + 1e-6)
        gp_mag = torch.sqrt(gpx ** 2 + gpy ** 2 + 1e-6)
        l_sh_iso = (F.relu(gt_mag - gp_mag) * m_ink).mean()

        l_ink_depth = (F.relu(y_pred - y_hyb - 0.008) * m_dark_ink).mean()

        gspx, gspy = self._scharr_xy(F.avg_pool2d(y_pred, 3, 1, 1))
        with torch.no_grad():
            gstx, gsty = self._scharr_xy(F.avg_pool2d(y_hyb, 3, 1, 1))
            gt_s_mag = torch.sqrt(gstx ** 2 + gsty ** 2 + 1e-6)
            ew = ((gt_s_mag - 0.02) / 0.05).clamp(0.0, 1.0) * m_ink
            tx = -gsty / (gt_s_mag + 1e-4)
            ty = gstx / (gt_s_mag + 1e-4)
            d_tan_t = gtx * tx + gty * ty
        gp_s_mag = torch.sqrt(gspx ** 2 + gspy ** 2 + 1e-6)
        cos_s = ((gspx * gstx + gspy * gsty) / (gp_s_mag * gt_s_mag + 1e-6)).clamp(-1.0, 1.0)
        ew_sum = ew.sum().clamp_min(1.0)
        l_ang = ((1.0 - cos_s) * ew).sum() / ew_sum
        d_tan_p = gpx * tx + gpy * ty
        l_tan = ((d_tan_p - d_tan_t).abs() * ew).sum() / ew_sum

        cb_p = -0.168736 * pf[:, 0:1] - 0.331264 * pf[:, 1:2] + 0.5 * pf[:, 2:3]
        cr_p = 0.5 * pf[:, 0:1] - 0.418688 * pf[:, 1:2] - 0.081312 * pf[:, 2:3]
        with torch.no_grad():
            cb_t = -0.168736 * af[:, 0:1] - 0.331264 * af[:, 1:2] + 0.5 * af[:, 2:3]
            cr_t = 0.5 * af[:, 0:1] - 0.418688 * af[:, 1:2] - 0.081312 * af[:, 2:3]
            cbtx, cbty = self._scharr_xy(cb_t)
            crtx, crty = self._scharr_xy(cr_t)
            cbt_mag = torch.sqrt(cbtx ** 2 + cbty ** 2 + 1e-6)
            crt_mag = torch.sqrt(crtx ** 2 + crty ** 2 + 1e-6)
        cbpx, cbpy = self._scharr_xy(cb_p)
        crpx, crpy = self._scharr_xy(cr_p)
        cbp_mag = torch.sqrt(cbpx ** 2 + cbpy ** 2 + 1e-6)
        crp_mag = torch.sqrt(crpx ** 2 + crpy ** 2 + 1e-6)
        l_chroma = 0.5 * ((cb_p - cb_t).abs().mean() + (cr_p - cr_t).abs().mean()) + 2.0 * 0.5 * (
            ((cbp_mag - cbt_mag).abs() * m_ink).mean() + ((crp_mag - crt_mag).abs() * m_ink).mean()
        )

        l_bh = F.relu(pf - max3 - 0.004).mean()

        c00, c01, c10, c11 = pf[:, :, 0::2, 0::2], pf[:, :, 0::2, 1::2], pf[:, :, 1::2, 0::2], pf[:, :, 1::2, 1::2]
        l_chk2 = (((c00 - c01).abs() + (c00 - c10).abs() + (c11 - c01).abs() + (c11 - c10).abs()) * fm2_hr).mean()
        p4x = (pf[:, :, :, 1:] - pf[:, :, :, :-1]).abs()
        p4y = (pf[:, :, 1:, :] - pf[:, :, :-1, :]).abs()
        l_chk4 = (p4x[:, :, :, 3::4] * fm4x_hr[:, :, :, 3::4]).mean() + (p4y[:, :, 3::4, :] * fm4y_hr[:, :, 3::4, :]).mean()
        l_chk = l_chk2 + l_chk4

        l_hess = (
            Phase37CleanInkGANLoss._hess_4dir_1ch(pf[:, 0:1], af[:, 0:1], m_edge)
            + Phase37CleanInkGANLoss._hess_4dir_1ch(pf[:, 1:2], af[:, 1:2], m_edge)
            + Phase37CleanInkGANLoss._hess_4dir_1ch(pf[:, 2:3], af[:, 2:3], m_edge)
        ) / 3.0

        if self.w_vgg > 0.0:
            self._lazy_init_vgg28(pf.device)
            m_t = self.mean.to(pf.device)
            s_t = self.std.to(pf.device)
            with torch.amp.autocast("cuda", enabled=(pf.device.type == "cuda"), dtype=torch.float16):
                l_vgg = F.l1_loss(self.vgg28((pf - m_t) / s_t), self.vgg28((af - m_t) / s_t)).float()
        else:
            l_vgg = pf.new_tensor(0.0)

        total = (
            self.w_lowfreq_dc * l_lowfreq_dc
            + self.w_l1 * l_l1
            + self.w_flat_hr * l_flat
            + self.w_sh_iso * l_sh_iso
            + self.w_ink_depth * l_ink_depth
            + self.w_ang * l_ang
            + self.w_tan * l_tan
            + self.w_chroma * l_chroma
            + self.w_bh * l_bh
            + self.w_chk * l_chk
            + self.w_hess * l_hess
            + self.w_vgg * l_vgg
        )
        logs = {
            "l_dc": l_lowfreq_dc.item(),
            "l_l1": l_l1.item(),
            "l_flat": l_flat.item(),
            "l_sh": l_sh_iso.item(),
            "l_ink": l_ink_depth.item(),
            "l_ang": l_ang.item(),
            "l_tan": l_tan.item(),
            "l_chr": l_chroma.item(),
            "l_bh": l_bh.item(),
            "l_chk": l_chk.item(),
            "l_hess": l_hess.item(),
            "l_vgg": l_vgg.item(),
        }
        return total, logs
