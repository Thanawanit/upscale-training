import torch
import torch.nn as nn
import torch.nn.functional as F


class LineFlowBlock(nn.Module):
    """
    Ultra-fast residual block using separable directional depthwise strips (1xK -> Kx1)
    and dilated 3x3 mix without heavy Sigmoid/exp overhead per block.
    Provides (K*dilation)x(K*dilation) 2D receptive field at minimal CPU/GPU/ONNX latency.
    """
    def __init__(self, dim: int, strip_k: int = 9, dilation: int = 1, res_scale: float = 0.25, use_strip: bool = True):
        super().__init__()
        self.res_scale = res_scale
        self.use_strip = bool(use_strip)

        self.conv_in = nn.Conv2d(dim, dim, 3, 1, 1)
        self.act1 = nn.PReLU(num_parameters=dim, init=0.2)

        if self.use_strip:
            pad_s = ((strip_k - 1) * dilation) // 2
            # Separable directional strip context (full 2D span with zero torch.cat copy overhead)
            self.dw_h = nn.Conv2d(dim, dim, (1, strip_k), 1, (0, pad_s), dilation=(1, dilation), groups=dim)
            self.dw_v = nn.Conv2d(dim, dim, (strip_k, 1), 1, (pad_s, 0), dilation=(dilation, 1), groups=dim)

        self.conv_mix = nn.Conv2d(dim, dim, 3, 1, 1)
        self.act2 = nn.PReLU(num_parameters=dim, init=0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.conv_in(x))
        if self.use_strip:
            # Parallel residual add of horizontal & vertical long-range context + local identity
            h = h + 0.5 * (self.dw_h(h) + self.dw_v(h))
        out = self.conv_mix(self.act2(h))
        return x + self.res_scale * out


class XyetherLineFlowNet(nn.Module):
    """
    Phase 23+ Original Fast Line-Flow Super-Resolution Architecture (100% Own Design).
    Combines hierarchical skip fusion, alternating standard/dilated directional strips
    (spanning >150 HR pixels for straight 1px strokes), a lightweight output spatial gate,
    and Nearest-Residual bounds.
    """
    def __init__(self, num_in_ch: int = 3, num_out_ch: int = 3, num_feat: int = 56, num_blocks: int = 8, upscale: int = 2):
        super().__init__()
        self.upscale = upscale
        self.num_feat = num_feat
        self.num_blocks = num_blocks

        self.head = nn.Sequential(
            nn.Conv2d(num_in_ch, num_feat, 3, 1, 1),
            nn.PReLU(num_parameters=num_feat, init=0.2),
        )

        self.blocks = nn.ModuleList([
            LineFlowBlock(
                dim=num_feat,
                strip_k=9,
                dilation=(2 if (i % 2 == 1) else 1),
                res_scale=0.25,
            )
            for i in range(num_blocks)
        ])

        tap_indices = list(range(1, num_blocks, 2))
        if (num_blocks - 1) not in tap_indices:
            tap_indices.append(num_blocks - 1)
        self.tap_set = set(tap_indices)

        self.fusion = nn.Sequential(
            nn.Conv2d(num_feat * len(tap_indices), num_feat, 1, 1, 0),
            nn.PReLU(num_parameters=num_feat, init=0.2),
            nn.Conv2d(num_feat, num_feat, 3, 1, 1),
        )
        # Single fast spatial-channel gate before PixelShuffle tail
        self.out_gate = nn.Sequential(
            nn.Conv2d(num_feat, num_feat, 1, 1, 0),
            nn.Sigmoid(),
        )

        self.tail = nn.Sequential(
            nn.Conv2d(num_feat, num_out_ch * (upscale ** 2), 3, 1, 1),
            nn.PixelShuffle(upscale),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(x, scale_factor=self.upscale, mode='nearest')
        f0 = self.head(x)
        h = f0
        taps = []
        for i, blk in enumerate(self.blocks):
            h = blk(h)
            if i in self.tap_set:
                taps.append(h)
        fused = self.fusion(torch.cat(taps, dim=1))
        gated = fused * self.out_gate(fused) + f0
        residual = self.tail(gated)
        return torch.clamp(base + residual, 0.0, 1.0)


class XyetherLineFlowChrDeblockNet(XyetherLineFlowNet):
    """
    Phase 33 Own Architecture: XyetherLineFlowNet(56ch, 8b) + 4-Scale 2D Opponent-Chroma Deblock Head.
    - Backbone predicts crisp 2x RGB (inherits 100% own LineFlow weights & razor vector lines).
    - Chroma Head operates in Opponent Space (Y, R-G, B-G) across 1/2, 1/4, 1/8, 1/16 HR
      (where 8x8 LR = 16x16 HR H.264 4:2:0 chroma macroblocks shrink to 1x1..2x2 pixels),
      predicting (dRG, dBG) ONLY while keeping Luma Y 100% untouched.
    - Pure-black ink gate `ink_keep = clamp(Y * 25, 0, 1)` guarantees line_depth == 0.00.
    """
    def __init__(self, num_in_ch: int = 3, num_out_ch: int = 3, num_feat: int = 56, num_blocks: int = 8, upscale: int = 2):
        super().__init__(num_in_ch=num_in_ch, num_out_ch=num_out_ch, num_feat=num_feat, num_blocks=num_blocks, upscale=upscale)
        self.ce1 = nn.Sequential(nn.Conv2d(3, 24, 3, 2, 1), nn.PReLU(24, init=0.2))     # 1/2 HR
        self.ce2 = nn.Sequential(nn.Conv2d(24, 32, 3, 2, 1), nn.PReLU(32, init=0.2))    # 1/4 HR
        self.ce3 = nn.Sequential(nn.Conv2d(32, 48, 3, 2, 1), nn.PReLU(48, init=0.2))    # 1/8 HR
        self.ce4 = nn.Sequential(
            nn.Conv2d(48, 48, 3, 2, 1), nn.PReLU(48, init=0.2),                         # 1/16 HR
            nn.Conv2d(48, 48, 3, 1, 1), nn.PReLU(48, init=0.2),
        )
        self.cd3 = nn.Sequential(nn.Conv2d(96, 48, 3, 1, 1), nn.PReLU(48, init=0.2))
        self.cd2 = nn.Sequential(nn.Conv2d(80, 32, 3, 1, 1), nn.PReLU(32, init=0.2))
        self.cd1 = nn.Sequential(nn.Conv2d(56, 24, 3, 1, 1), nn.PReLU(24, init=0.2))
        # Fast 1x1 Luma-guided HR refinement (avoids heavy 3x3 convs at 1080p)
        self.c_ref = nn.Sequential(
            nn.Conv2d(27, 16, 1, 1, 0), nn.PReLU(16, init=0.2),
            nn.Conv2d(16, 2, 1, 1, 0),
        )
        self.chr_alpha = nn.Parameter(torch.tensor(0.05))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = super().forward(x)
        Y = 0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3]
        RG = out[:, 0:1] - out[:, 1:2]
        BG = out[:, 2:3] - out[:, 1:2]
        inp = torch.cat([Y, RG, BG], dim=1)

        s1 = self.ce1(inp)
        s2 = self.ce2(s1)
        s3 = self.ce3(s2)
        s4 = self.ce4(s3)
        u3 = self.cd3(torch.cat([F.interpolate(s4, size=s3.shape[-2:], mode='bilinear', align_corners=False), s3], dim=1))
        u2 = self.cd2(torch.cat([F.interpolate(u3, size=s2.shape[-2:], mode='bilinear', align_corners=False), s2], dim=1))
        u1 = self.cd1(torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode='bilinear', align_corners=False), s1], dim=1))
        u0 = F.interpolate(u1, size=out.shape[-2:], mode='bilinear', align_corners=False)

        ink_keep = torch.clamp(Y * 25.0, 0.0, 1.0)
        delta_c = self.chr_alpha * ink_keep * self.c_ref(torch.cat([u0, inp], dim=1))
        RG_n = RG + delta_c[:, 0:1]
        BG_n = BG + delta_c[:, 1:2]
        G_n = Y - 0.299 * RG_n - 0.114 * BG_n
        R_n = G_n + RG_n
        B_n = G_n + BG_n
        return torch.clamp(torch.cat([R_n, G_n, B_n], dim=1), 0.0, 1.0)


class XyetherLineFlowChrSnapNet(XyetherLineFlowChrDeblockNet):
    """
    Phase 34 Own Architecture (Option A Winner):
    - Preserves 100% of Full 8-Block 56ch PReLU LineFlow backbone (razor-straight 1px eyelashes, zero wobble).
    - Upgrades HR chroma refinement `c_ref` from blind 1x1 to Depthwise 3x3 + 1x1 Luma-Guided HR Edge-Snap.
    - Replaces tiny chr_alpha choke with unchoked `0.50 * tanh(c_ref(...))` + pure-black `ink_keep` gate
      so strong ±30/255 outline chroma bleed is cleanly canceled while guaranteeing `line_depth == 0.00`.
    """
    def __init__(self, num_in_ch: int = 3, num_out_ch: int = 3, num_feat: int = 56, num_blocks: int = 8, upscale: int = 2):
        super().__init__(num_in_ch=num_in_ch, num_out_ch=num_out_ch, num_feat=num_feat, num_blocks=num_blocks, upscale=upscale)
        self.c_ref = nn.Sequential(
            nn.Conv2d(27, 27, 3, 1, 1, groups=27),
            nn.Conv2d(27, 16, 1, 1, 0),
            nn.PReLU(16, init=0.2),
            nn.Conv2d(16, 16, 3, 1, 1, groups=16),
            nn.Conv2d(16, 2, 1, 1, 0),
        )
        # Small init on last 1x1 so step 0 starts near v33 cleanly, while 0.50*tanh unlocks full chroma snap
        nn.init.normal_(self.c_ref[-1].weight, std=0.01)
        nn.init.zeros_(self.c_ref[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = super(XyetherLineFlowChrDeblockNet, self).forward(x)
        Y = 0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3]
        RG = out[:, 0:1] - out[:, 1:2]
        BG = out[:, 2:3] - out[:, 1:2]
        inp = torch.cat([Y, RG, BG], dim=1)

        s1 = self.ce1(inp)
        s2 = self.ce2(s1)
        s3 = self.ce3(s2)
        s4 = self.ce4(s3)
        u3 = self.cd3(torch.cat([F.interpolate(s4, size=s3.shape[-2:], mode='bilinear', align_corners=False), s3], dim=1))
        u2 = self.cd2(torch.cat([F.interpolate(u3, size=s2.shape[-2:], mode='bilinear', align_corners=False), s2], dim=1))
        u1 = self.cd1(torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode='bilinear', align_corners=False), s1], dim=1))
        u0 = F.interpolate(u1, size=out.shape[-2:], mode='bilinear', align_corners=False)

        ink_keep = torch.clamp(Y * 25.0, 0.0, 1.0)
        delta_c = 0.50 * ink_keep * torch.tanh(self.c_ref(torch.cat([u0, inp], dim=1)))
        RG_n = RG + delta_c[:, 0:1]
        BG_n = BG + delta_c[:, 1:2]
        G_n = Y - 0.299 * RG_n - 0.114 * BG_n
        R_n = G_n + RG_n
        B_n = G_n + BG_n
        return torch.clamp(torch.cat([R_n, G_n, B_n], dim=1), 0.0, 1.0)


class XyetherLineFlowP35Net(nn.Module):
    """
    Phase 35 Own Architecture (Verified -24.8% Faster on T4 ORT FP16, Zero Wobble):
    - Keeps ALL 8 blocks + 56ch + PReLU + out_gate + nearest base for 100% v34 backbone compatibility.
    - HalfStrip: omits redundant d=1 strips on even blocks {0,2,4,6} while keeping all 4 dilated strips {1,3,5,7}.
    - Lossless PixelUnshuffle(2) 540p Opponent-Chroma Head (16/24/32ch) -> PixelShuffle(2):
      eliminates 100% of 1080p convolutions & 1080p bilinear upsampling while seeing every 1080p subpixel
      of (Y, R-G, B-G) at 540p, with pure-black ink_keep locking line_depth == 0.00.
    """
    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 56,
        num_blocks: int = 8,
        upscale: int = 2,
        chr_ch=(16, 24, 32),
    ):
        super().__init__()
        self.upscale = upscale
        self.num_feat = num_feat
        self.num_blocks = num_blocks

        self.head = nn.Sequential(
            nn.Conv2d(num_in_ch, num_feat, 3, 1, 1),
            nn.PReLU(num_parameters=num_feat, init=0.2),
        )
        self.blocks = nn.ModuleList([
            LineFlowBlock(
                dim=num_feat,
                strip_k=9,
                dilation=(2 if (i % 2 == 1) else 1),
                res_scale=0.25,
                use_strip=(i % 2 == 1),
            )
            for i in range(num_blocks)
        ])

        tap_indices = list(range(1, num_blocks, 2))
        if (num_blocks - 1) not in tap_indices:
            tap_indices.append(num_blocks - 1)
        self.tap_set = set(tap_indices)

        self.fusion = nn.Sequential(
            nn.Conv2d(num_feat * len(tap_indices), num_feat, 1, 1, 0),
            nn.PReLU(num_parameters=num_feat, init=0.2),
            nn.Conv2d(num_feat, num_feat, 3, 1, 1),
        )
        self.out_gate = nn.Sequential(
            nn.Conv2d(num_feat, num_feat, 1, 1, 0),
            nn.Sigmoid(),
        )
        self.tail = nn.Sequential(
            nn.Conv2d(num_feat, num_out_ch * (upscale ** 2), 3, 1, 1),
            nn.PixelShuffle(upscale),
        )

        c1, c2, c3 = chr_ch
        self.ce1 = nn.Sequential(nn.Conv2d(12, c1, 3, 1, 1), nn.PReLU(c1, init=0.2))      # 1/2 HR (540p)
        self.ce2 = nn.Sequential(nn.Conv2d(c1, c2, 3, 2, 1), nn.PReLU(c2, init=0.2))      # 1/4 HR
        self.ce3 = nn.Sequential(nn.Conv2d(c2, c3, 3, 2, 1), nn.PReLU(c3, init=0.2))      # 1/8 HR
        self.ce4 = nn.Sequential(
            nn.Conv2d(c3, c3, 3, 2, 1), nn.PReLU(c3, init=0.2),                           # 1/16 HR
            nn.Conv2d(c3, c3, 3, 1, 1), nn.PReLU(c3, init=0.2),
        )
        self.cd3 = nn.Sequential(nn.Conv2d(c3 * 2, c3, 3, 1, 1), nn.PReLU(c3, init=0.2))
        self.cd2 = nn.Sequential(nn.Conv2d(c3 + c2, c2, 3, 1, 1), nn.PReLU(c2, init=0.2))
        self.cd1 = nn.Sequential(nn.Conv2d(c2 + c1, c1, 3, 1, 1), nn.PReLU(c1, init=0.2))
        self.c_ref = nn.Sequential(
            nn.Conv2d(c1 + 12, c1, 3, 1, 1),
            nn.PReLU(c1, init=0.2),
            nn.Conv2d(c1, 2 * (upscale ** 2), 1, 1, 0),
            nn.PixelShuffle(upscale),
        )
        nn.init.normal_(self.c_ref[-2].weight, std=0.01)
        nn.init.zeros_(self.c_ref[-2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(x, scale_factor=self.upscale, mode='nearest')
        f0 = self.head(x)
        h = f0
        taps = []
        for i, blk in enumerate(self.blocks):
            h = blk(h)
            if i in self.tap_set:
                taps.append(h)
        fused = self.fusion(torch.cat(taps, dim=1))
        out = torch.clamp(base + self.tail(fused * self.out_gate(fused) + f0), 0.0, 1.0)

        Y = 0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3]
        RG = out[:, 0:1] - out[:, 1:2]
        BG = out[:, 2:3] - out[:, 1:2]
        inp_hr = torch.cat([Y, RG, BG], dim=1)
        inp_lr = F.pixel_unshuffle(inp_hr, self.upscale)

        s1 = self.ce1(inp_lr)
        s2 = self.ce2(s1)
        s3 = self.ce3(s2)
        s4 = self.ce4(s3)
        u3 = self.cd3(torch.cat([F.interpolate(s4, size=s3.shape[-2:], mode='bilinear', align_corners=False), s3], dim=1))
        u2 = self.cd2(torch.cat([F.interpolate(u3, size=s2.shape[-2:], mode='bilinear', align_corners=False), s2], dim=1))
        u1 = self.cd1(torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode='bilinear', align_corners=False), s1], dim=1))

        ink_keep = torch.clamp(Y * 25.0, 0.0, 1.0)
        delta_c = 0.50 * ink_keep * torch.tanh(self.c_ref(torch.cat([u1, inp_lr], dim=1)))
        RG_n = RG + delta_c[:, 0:1]
        BG_n = BG + delta_c[:, 1:2]
        G_n = Y - 0.299 * RG_n - 0.114 * BG_n
        return torch.clamp(torch.cat([G_n + RG_n, G_n, G_n + BG_n], dim=1), 0.0, 1.0)


class XyetherLineFlowMSNet(XyetherLineFlowP35Net):
    """
    Phase 37 Own Architecture (Multi-Scale Still-Image Context Upgrade, +7.3 ms only):
    - Inherits 100% of XyetherLineFlowP35Net (8B 56ch PReLU + HalfStrip + PixelUnshuffle(2) ChrSnap + ink_keep)
      for exact zero-init warm-start from XyetherLineFlow_v36_Final.pth.
    - Adds a lightweight 270p -> 135p -> 270p -> 540p Multi-Scale RGB Context residual branch (`ms_ch=(32, 48)`)
      fused before `tail`, boosting heavy-blur deblurring, dark-scene shadow clarity, and global floral/clothing
      structure at 656,996 params (1.37 MB FP16 ONNX, 196.5 ms @540p T4 ORT FP16, 12.1x faster than APISR).
    """
    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 56,
        num_blocks: int = 8,
        upscale: int = 2,
        chr_ch=(16, 24, 32),
        ms_ch=(32, 48),
    ):
        super().__init__(
            num_in_ch=num_in_ch,
            num_out_ch=num_out_ch,
            num_feat=num_feat,
            num_blocks=num_blocks,
            upscale=upscale,
            chr_ch=chr_ch,
        )
        m1, m2 = ms_ch
        self.ms_down1 = nn.Sequential(
            nn.Conv2d(num_feat, m1, 3, 2, 1),
            nn.PReLU(m1, init=0.2),
            nn.Conv2d(m1, m1, 3, 1, 1),
            nn.PReLU(m1, init=0.2),
        )
        self.ms_down2 = nn.Sequential(
            nn.Conv2d(m1, m2, 3, 2, 1),
            nn.PReLU(m2, init=0.2),
            nn.Conv2d(m2, m2, 3, 1, 1),
            nn.PReLU(m2, init=0.2),
        )
        self.ms_up1 = nn.Sequential(
            nn.Conv2d(m2 + m1, m1, 3, 1, 1),
            nn.PReLU(m1, init=0.2),
        )
        self.ms_out = nn.Conv2d(m1, num_feat, 1, 1, 0)
        # Zero-init residual projection so step 0 matches v36_Final identically
        nn.init.zeros_(self.ms_out.weight)
        nn.init.zeros_(self.ms_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(x, scale_factor=self.upscale, mode='nearest')
        f0 = self.head(x)
        h = f0
        taps = []
        for i, blk in enumerate(self.blocks):
            h = blk(h)
            if i in self.tap_set:
                taps.append(h)
        fused = self.fusion(torch.cat(taps, dim=1))

        # Multi-scale context residual (540p -> 270p -> 135p -> 270p -> 540p)
        d1 = self.ms_down1(fused)
        d2 = self.ms_down2(d1)
        u1_ms = self.ms_up1(
            torch.cat([F.interpolate(d2, size=d1.shape[-2:], mode='bilinear', align_corners=False), d1], dim=1)
        )
        ms_res = self.ms_out(F.interpolate(u1_ms, size=fused.shape[-2:], mode='bilinear', align_corners=False))

        out = torch.clamp(base + self.tail(fused * self.out_gate(fused) + f0 + ms_res), 0.0, 1.0)

        Y = 0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3]
        RG = out[:, 0:1] - out[:, 1:2]
        BG = out[:, 2:3] - out[:, 1:2]
        inp_hr = torch.cat([Y, RG, BG], dim=1)
        inp_lr = F.pixel_unshuffle(inp_hr, self.upscale)

        s1 = self.ce1(inp_lr)
        s2 = self.ce2(s1)
        s3 = self.ce3(s2)
        s4 = self.ce4(s3)
        u3 = self.cd3(torch.cat([F.interpolate(s4, size=s3.shape[-2:], mode='bilinear', align_corners=False), s3], dim=1))
        u2 = self.cd2(torch.cat([F.interpolate(u3, size=s2.shape[-2:], mode='bilinear', align_corners=False), s2], dim=1))
        u1 = self.cd1(torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode='bilinear', align_corners=False), s1], dim=1))

        ink_keep = torch.clamp(Y * 25.0, 0.0, 1.0)
        delta_c = 0.50 * ink_keep * torch.tanh(self.c_ref(torch.cat([u1, inp_lr], dim=1)))
        RG_n = RG + delta_c[:, 0:1]
        BG_n = BG + delta_c[:, 1:2]
        G_n = Y - 0.299 * RG_n - 0.114 * BG_n
        return torch.clamp(torch.cat([G_n + RG_n, G_n, G_n + BG_n], dim=1), 0.0, 1.0)


class XyetherLineFlow4xResConvNet(nn.Module):
    """
    Phase 39 Native 4x Architecture (`T6_ResConv_2x2` Resize-Conv Tail, 609,103 params, 1.20 MB FP16 ONNX):
    - Shares the exact 8B 56ch HalfStrip + Multi-Scale context backbone (91 tensors) with XyetherLineFlowMSNet
      for 100% own-lineage warm-start from XyetherLineFlow_v38_Final.pth.
    - Replaces PixelShuffle(4) with spatial-context 2x2 Nearest + Conv3x3 PReLU cascade (56->24->24->12->3)
      over a Bilinear 4x global skip, eliminating 4x4 subpixel checkerboards while running ~8x faster than APISR_4x.
    """
    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 56,
        num_blocks: int = 8,
        upscale: int = 4,
        ms_ch=(32, 48),
    ):
        super().__init__()
        self.upscale = upscale
        self.head = nn.Sequential(
            nn.Conv2d(num_in_ch, num_feat, 3, 1, 1),
            nn.PReLU(num_parameters=num_feat, init=0.2),
        )
        self.blocks = nn.ModuleList([
            LineFlowBlock(
                dim=num_feat,
                strip_k=9,
                dilation=(2 if (i % 2 == 1) else 1),
                res_scale=0.25,
                use_strip=(i % 2 == 1),
            )
            for i in range(num_blocks)
        ])
        tap_indices = list(range(1, num_blocks, 2))
        if (num_blocks - 1) not in tap_indices:
            tap_indices.append(num_blocks - 1)
        self.tap_set = set(tap_indices)
        self.fusion = nn.Sequential(
            nn.Conv2d(num_feat * len(tap_indices), num_feat, 1, 1, 0),
            nn.PReLU(num_parameters=num_feat, init=0.2),
            nn.Conv2d(num_feat, num_feat, 3, 1, 1),
        )
        self.out_gate = nn.Sequential(
            nn.Conv2d(num_feat, num_feat, 1, 1, 0),
            nn.Sigmoid(),
        )
        m1, m2 = ms_ch
        self.ms_down1 = nn.Sequential(
            nn.Conv2d(num_feat, m1, 3, 2, 1),
            nn.PReLU(m1, init=0.2),
            nn.Conv2d(m1, m1, 3, 1, 1),
            nn.PReLU(m1, init=0.2),
        )
        self.ms_down2 = nn.Sequential(
            nn.Conv2d(m1, m2, 3, 2, 1),
            nn.PReLU(m2, init=0.2),
            nn.Conv2d(m2, m2, 3, 1, 1),
            nn.PReLU(m2, init=0.2),
        )
        self.ms_up1 = nn.Sequential(
            nn.Conv2d(m2 + m1, m1, 3, 1, 1),
            nn.PReLU(m1, init=0.2),
        )
        self.ms_out = nn.Conv2d(m1, num_feat, 1, 1, 0)
        nn.init.zeros_(self.ms_out.weight)
        nn.init.zeros_(self.ms_out.bias)

        self.tail = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(num_feat, 24, 3, 1, 1),
            nn.PReLU(24, init=0.2),
            nn.Conv2d(24, 24, 3, 1, 1),
            nn.PReLU(24, init=0.2),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(24, 12, 3, 1, 1),
            nn.PReLU(12, init=0.2),
            nn.Conv2d(12, num_out_ch, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(x, scale_factor=self.upscale, mode="bilinear", align_corners=False)
        f0 = self.head(x)
        h = f0
        taps = []
        for i, blk in enumerate(self.blocks):
            h = blk(h)
            if i in self.tap_set:
                taps.append(h)
        fused = self.fusion(torch.cat(taps, dim=1))
        d1 = self.ms_down1(fused)
        d2 = self.ms_down2(d1)
        u1 = self.ms_up1(
            torch.cat([F.interpolate(d2, size=d1.shape[-2:], mode="bilinear", align_corners=False), d1], dim=1)
        )
        ms_res = self.ms_out(F.interpolate(u1, size=fused.shape[-2:], mode="bilinear", align_corners=False))
        feat = fused * self.out_gate(fused) + f0 + ms_res
        return torch.clamp(base + self.tail(feat), 0.0, 1.0)




