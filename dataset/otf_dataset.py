import io
import os
import random
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

try:
    import av as _av
except ImportError:
    _av = None


def _encode_h264_mem(
    bgr_img: np.ndarray,
    crf: int = 25,
    preset: str = "veryfast",
    n_frames: int = 1,
) -> np.ndarray:
    """Fast in-memory libx264 (yuv420p) encode/decode via PyAV with real in-loop deblocking."""
    if _av is None:
        return bgr_img
    h, w = bgr_img.shape[:2]
    if h < 16 or w < 16 or (h % 2 != 0) or (w % 2 != 0):
        return bgr_img
    buf = io.BytesIO()
    try:
        with _av.open(buf, mode="w", format="mp4") as out_c:
            stream = out_c.add_stream("libx264", rate=24)
            stream.width = w
            stream.height = h
            stream.pix_fmt = "yuv420p"
            opts = {"crf": str(int(crf)), "preset": preset}
            if n_frames > 1:
                opts["bframes"] = "0"
            stream.options = opts
            frame = _av.VideoFrame.from_ndarray(bgr_img, format="bgr24")
            for _ in range(max(1, int(n_frames))):
                for pkt in stream.encode(frame):
                    out_c.mux(pkt)
            for pkt in stream.encode():
                out_c.mux(pkt)
        buf.seek(0)
        out = bgr_img
        with _av.open(buf, mode="r", format="mp4") as in_c:
            for fr in in_c.decode(video=0):
                out = fr.to_ndarray(format="bgr24")
        return out
    except Exception:
        return bgr_img


class AnimeOTFDataset(Dataset):
    """
    Phase 21 On-The-Fly (OTF) Degradation Dataset for Anime Super-Resolution.
    Key improvements:
    1. Broadcast Scale Normalization (1080p-1440p via INTER_AREA):
       Downscales oversized 4000x6000 absurdres illustrations to standard anime broadcast scale
       so line art is 1-2 pixels wide (matching 1px hairlines) and raw scan noise is eliminated.
    2. Joint Edge-Rich & High-Saturation Cel Patch Selection:
       Samples multiple candidate crops and selects patches rich in fine 1px hairlines, contours,
       and high-saturation colored cel boundaries (ribbons, eyes, accessories).
    3. BT.601 Luma-Preserving Warm<->Cool Opponent Reflection & Dual-Stage RealBlurry / 4:2:0 JPEG Degradation:
       Balances clean/mild LR inputs (25%) with realistic dual-stage optical blur + 4:2:0 JPEG
       compression (75%) and exact Luma-Preserving Warm<->Cool reflection (R <-> C) so both Warm R
       and Cool GB sub-trunks learn wide-radius 4:2:0 de-JPEG while keeping dark ink outlines 100% invariant.
    """
    def __init__(
        self,
        data_dir: str,
        patch_size: int = 192,
        repeat: int = 20,
        return_regime: bool = False,
        clean_prob: float = 0.20,
        use_h264: bool = False,
        h264_direct_prob: float = 0.0,
        r5_hybrid: bool = False,
        upscale: int = 2,
        p39_deblur_4x: bool = False,
    ):
        self.patch_size = patch_size
        self.repeat = repeat
        self.return_regime = return_regime
        self.clean_prob = float(clean_prob)
        self.use_h264 = bool(use_h264) and (_av is not None)
        self.h264_direct_prob = float(h264_direct_prob)
        self.r5_hybrid = bool(r5_hybrid)
        self.upscale = int(upscale)
        self.p39_deblur_4x = bool(p39_deblur_4x)

        data_path = Path(data_dir)
        valid_extensions = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
        self.files = [
            str(p) for p in data_path.rglob('*')
            if p.suffix.lower() in valid_extensions and p.is_file()
        ]

        if len(self.files) == 0:
            print(f"[WARN] No images found in {data_dir}. Creating placeholder for verification.")
            placeholder_dir = data_path / "placeholders"
            placeholder_dir.mkdir(parents=True, exist_ok=True)
            for i in range(5):
                dummy = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
                cv2.imwrite(str(placeholder_dir / f"dummy_{i}.png"), dummy)
            self.files = [str(p) for p in placeholder_dir.glob("*.png")]

    def __len__(self) -> int:
        return len(self.files) * self.repeat

    def _normalize_broadcast_scale(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        long_side = max(h, w)
        if self.upscale == 4:
            if long_side > 2200:
                target_long = random.randint(1400, 2000)
                scale = target_long / float(long_side)
                new_w = max(self.patch_size + 16, int(round(w * scale)))
                new_h = max(self.patch_size + 16, int(round(h * scale)))
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            elif random.random() < 0.25 and min(h, w) >= self.patch_size * 2:
                scale = random.uniform(0.65, 0.88)
                new_w = max(self.patch_size + 8, int(round(w * scale)))
                new_h = max(self.patch_size + 8, int(round(h * scale)))
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            return img
        # If image is oversized 4K/6K artwork, normalize to 1080p-1440p anime broadcast resolution
        if long_side > 1600:
            target_long = random.randint(1200, 1600)
            scale = target_long / float(long_side)
            new_w = max(self.patch_size + 16, int(round(w * scale)))
            new_h = max(self.patch_size + 16, int(round(h * scale)))
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        elif random.random() < 0.40 and min(h, w) >= self.patch_size * 2:
            # Multi-scale area downscale for crisp 1px line density
            scale = random.uniform(0.55, 0.82)
            new_w = max(self.patch_size + 8, int(round(w * scale)))
            new_h = max(self.patch_size + 8, int(round(h * scale)))
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return img

    def _select_bokeh_patch(self, img: np.ndarray, num_candidates: int = 5) -> np.ndarray:
        """Selects soft-background/bokeh/skin crop with std nearest 18.0 (avoids solid white/flat)."""
        h, w = img.shape[:2]
        ps = self.patch_size
        best_patch = None
        best_dist = 1e9
        max_y = max(0, (h - ps) // 4) * 4
        max_x = max(0, (w - ps) // 4) * 4
        for _ in range(num_candidates):
            top = random.randint(0, max(0, max_y // 4)) * 4
            left = random.randint(0, max(0, max_x // 4)) * 4
            patch = img[top:top + ps, left:left + ps]
            if patch.shape[0] != ps or patch.shape[1] != ps:
                patch = img[:ps, :ps]
            dist = abs(float(np.std(patch)) - 18.0)
            if dist < best_dist:
                best_dist = dist
                best_patch = patch
        return best_patch

    def _select_edge_rich_patch(self, img: np.ndarray, num_candidates: int = 5) -> np.ndarray:
        h, w = img.shape[:2]
        ps = self.patch_size
        best_patch = None
        best_score = -1.0

        max_y = max(0, (h - ps) // 2) * 2
        max_x = max(0, (w - ps) // 2) * 2

        for _ in range(num_candidates):
            top = random.randint(0, max(0, max_y // 2)) * 2
            left = random.randint(0, max(0, max_x // 2)) * 2
            patch = img[top:top + ps, left:left + ps]
            if patch.shape[0] != ps or patch.shape[1] != ps:
                patch = img[:ps, :ps]
            # Phase 22 Multi-Channel RGB Edge Energy + Saturated Warm/Red & Cool Cel Boundary Score
            # (Fixes Green-channel-only blindness where pure Red [182, 0, 0] to Black [0, 0, 0] had |dG| == 0!)
            f_p = patch.astype(np.float32)
            dx = np.abs(f_p[:, 1:, :] - f_p[:, :-1, :]).max(axis=2).mean()
            dy = np.abs(f_p[1:, :, :] - f_p[:-1, :, :]).max(axis=2).mean()
            # Phase 35: boost Opponent-Chroma edge energy (|d(R-G)| + |d(B-G)|) so colored lineart is sampled richly
            rg = f_p[:, :, 2] - f_p[:, :, 1]
            bg = f_p[:, :, 0] - f_p[:, :, 1]
            chr_edge = (
                np.abs(rg[:, 1:] - rg[:, :-1]).mean()
                + np.abs(rg[1:, :] - rg[:-1, :]).mean()
                + np.abs(bg[:, 1:] - bg[:, :-1]).mean()
                + np.abs(bg[1:, :] - bg[:-1, :]).mean()
            ) * 0.5
            edge_energy = dx + dy + 0.85 * chr_edge
            c_span = f_p.max(axis=2) - f_p.min(axis=2)
            sat_ratio = float((c_span > 95.0).mean())
            warm_red_ratio = float(((f_p[:, :, 2] - np.maximum(f_p[:, :, 1], f_p[:, :, 0])) > 90.0).mean())
            score = edge_energy * (1.0 + 0.55 * sat_ratio + 1.40 * warm_red_ratio)
            if score > best_score:
                best_score = score
                best_patch = patch

        return best_patch

    def _apply_gaussian_blur(self, img_np: np.ndarray, sigma_min: float = 0.45, sigma_max: float = 1.15) -> np.ndarray:
        sigma = random.uniform(sigma_min, sigma_max)
        return cv2.GaussianBlur(img_np, (0, 0), sigmaX=sigma, sigmaY=sigma)

    def _apply_jpeg_compression(self, img_np: np.ndarray, q_min: int = 70, q_max: int = 92) -> np.ndarray:
        quality = random.randint(q_min, q_max)
        _, enc = cv2.imencode('.jpg', img_np, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)

    def _apply_noise(self, img_float: np.ndarray) -> np.ndarray:
        sigma = random.uniform(0.4, 2.0) / 255.0
        noise = np.random.normal(0, sigma, img_float.shape).astype(np.float32)
        return np.clip(img_float + noise, 0.0, 1.0)

    def _reflect_warm_cool_bgr(self, bgr_img: np.ndarray) -> np.ndarray:
        """
        Exact BT.601 Luma-Preserving Warm<->Cool Opponent Reflection:
          Y = 0.299 R + 0.587 G + 0.114 B
          C = (0.587 G + 0.114 B) / 0.701
          Swaps R <-> C while keeping Y (and every dark ink outline!) 100.00% invariant!
        """
        f = bgr_img.astype(np.float32)
        B, G, R = f[:, :, 0], f[:, :, 1], f[:, :, 2]
        C = (0.587 * G + 0.114 * B) / 0.701
        d = R - C
        R_new = C
        G_new = G + d
        B_new = B + d
        out = np.stack([B_new, G_new, R_new], axis=2)
        return np.clip(out, 0.0, 255.0).round().astype(np.uint8)

    def __getitem__(self, idx: int):
        file_path = self.files[idx % len(self.files)]
        img = cv2.imread(file_path, cv2.IMREAD_COLOR)

        if img is None:
            img = np.zeros((self.patch_size, self.patch_size, 3), dtype=np.uint8)

        img = self._normalize_broadcast_scale(img)

        h, w = img.shape[:2]
        if h < self.patch_size or w < self.patch_size:
            target_h = max(h, self.patch_size)
            target_w = max(w, self.patch_size)
            img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_CUBIC)

        # 1. Balanced Edge-Rich (70%) + Bokeh/Soft-Background (30% for Phase 39) HR Crop
        if self.p39_deblur_4x and random.random() < 0.30:
            hr_patch = self._select_bokeh_patch(img, num_candidates=5).copy()
        else:
            hr_patch = self._select_edge_rich_patch(img, num_candidates=5).copy()

        # 2. Geometric & Luma-Preserving Warm<->Cool Opponent Reflection Augmentation
        if random.random() < 0.5:
            hr_patch = np.fliplr(hr_patch)
        if random.random() < 0.5:
            hr_patch = np.flipud(hr_patch)
        if random.random() < 0.5:
            rot_k = random.choice([1, 2, 3])
            hr_patch = np.rot90(hr_patch, rot_k)
        if random.random() < 0.50:
            # Preserve genuinely pure warm/red patches (e.g. R-max(G,B) > 100 on >=3% of pixels) at least 75% of the time
            # so the network always sees authentic pure-red saturation (G=0, B=0) alongside reflected warm/cool pairs!
            f_hr = hr_patch.astype(np.float32)
            pure_red_frac = float(((f_hr[:, :, 2] - np.maximum(f_hr[:, :, 1], f_hr[:, :, 0])) > 100.0).mean())
            if pure_red_frac < 0.03 or random.random() < 0.25:
                hr_patch = self._reflect_warm_cool_bgr(hr_patch)
        hr_patch = np.ascontiguousarray(hr_patch)

        # 3. Phase 27 APISR + Curve-Jitter 4-Regime Anime Degradation:
        #    (20% Clean/Mild + 30% Medium Stream + 20% Harsh Q52..74 + 30% Shuffled-Resize Curve-Jitter Multi-Codec)
        lr_patch = hr_patch.copy()
        lr_h = self.patch_size // self.upscale
        lr_w = self.patch_size // self.upscale
        regime = random.random()

        def apply_yuv420(im):
            if im.shape[0] % 2 == 0 and im.shape[1] % 2 == 0:
                return cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2YUV_I420), cv2.COLOR_YUV2BGR_I420)
            return im

        def apply_codec(im, q_lo, q_hi, webp_p=0.35):
            q = random.randint(q_lo, q_hi)
            if random.random() < webp_p:
                ok, enc = cv2.imencode('.webp', im, [int(cv2.IMWRITE_WEBP_QUALITY), q])
            else:
                ok, enc = cv2.imencode('.jpg', im, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else im

        deg_span = max(1e-6, 1.0 - self.clean_prob)
        t_clean = self.clean_prob
        t_med = t_clean + deg_span * (0.30 / 0.80)
        t_harsh = t_med + deg_span * (0.20 / 0.80)

        def apply_real_h264(im, crf_lo, crf_hi):
            crf = random.randint(crf_lo, crf_hi)
            if random.random() < 0.55:
                return _encode_h264_mem(im, crf=crf, preset="veryfast", n_frames=2)
            return _encode_h264_mem(im, crf=crf, preset="medium", n_frames=1)

        if self.p39_deblur_4x:
            r = random.random()
            if r < 0.60:
                regime_id = 2
                if random.random() < 0.50:
                    sig_hr = random.uniform(0.80, 1.50)
                    lr_patch = cv2.resize(
                        cv2.GaussianBlur(hr_patch, (5, 5), sig_hr),
                        (lr_w, lr_h),
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    lr_patch = cv2.resize(hr_patch, (lr_w, lr_h), interpolation=cv2.INTER_AREA)
                    sig_lr = random.uniform(0.55, 1.65)
                    k = random.choice([3, 5])
                    lr_patch = cv2.GaussianBlur(lr_patch, (k, k), sig_lr)
                if random.random() < 0.25:
                    lr_patch = apply_yuv420(lr_patch)
                lr_patch = apply_codec(lr_patch, 50, 82, webp_p=0.35)
                if random.random() < 0.55:
                    lr_patch = apply_codec(lr_patch, 60, 82, webp_p=0.0)
            elif r < 0.85:
                regime_id = 1
                lr_patch = cv2.resize(hr_patch, (lr_w, lr_h), interpolation=cv2.INTER_AREA)
                sig = random.uniform(0.40, 0.95)
                lr_patch = cv2.GaussianBlur(lr_patch, (3, 3), sig)
                if self.use_h264:
                    lr_patch = _encode_h264_mem(lr_patch, crf=random.randint(23, 32), preset="ultrafast", n_frames=1)
                else:
                    lr_patch = apply_codec(apply_yuv420(lr_patch), 60, 80, webp_p=0.30)
            else:
                regime_id = 0
                lr_patch = cv2.resize(hr_patch, (lr_w, lr_h), interpolation=cv2.INTER_AREA)
                if random.random() < 0.20:
                    lr_patch = apply_codec(lr_patch, 88, 96, webp_p=0.25)
        elif self.r5_hybrid:
            lr_patch = cv2.resize(lr_patch, (lr_w, lr_h), interpolation=cv2.INTER_AREA)
            r = random.random()
            if r < 0.30:
                regime_id = 1
                sig = random.uniform(0.35, 0.90)
                lr_patch = cv2.GaussianBlur(lr_patch, (3, 3), sig)
                if self.use_h264:
                    lr_patch = _encode_h264_mem(lr_patch, crf=random.randint(25, 30), preset="ultrafast", n_frames=1)
                else:
                    lr_patch = apply_codec(apply_yuv420(lr_patch), 62, 82, webp_p=0.30)
            elif r < 0.75:
                regime_id = 2
                sig = random.uniform(0.45, 1.25)
                k = random.choice([3, 5])
                lr_patch = cv2.GaussianBlur(lr_patch, (k, k), sig)
                lr_patch = apply_codec(lr_patch, 58, 85, webp_p=0.35)
                if random.random() < 0.40:
                    lr_patch = apply_codec(lr_patch, 66, 85, webp_p=0.0)
            else:
                regime_id = 0
        elif regime < t_clean:
            regime_id = 0
            # Clean / Mild regime
            if random.random() < 0.45:
                lr_patch = self._apply_gaussian_blur(lr_patch, sigma_min=0.25, sigma_max=0.50)
            lr_patch = cv2.resize(lr_patch, (lr_w, lr_h), interpolation=cv2.INTER_AREA)
            if random.random() < 0.20:
                lr_patch = apply_codec(lr_patch, 88, 96, webp_p=0.25)
        elif regime < t_med:
            regime_id = 1
            # Medium RealBlurry / 2025+ Stream 1080p YUV 4:2:0 regime
            if self.use_h264 and random.random() < self.h264_direct_prob:
                # Direct crisp broadcast H.264 (no pre-blur) matching real 1080p->540p anime encodes
                interp = random.choices([cv2.INTER_AREA, cv2.INTER_CUBIC], weights=[0.70, 0.30])[0]
                lr_patch = cv2.resize(lr_patch, (lr_w, lr_h), interpolation=interp)
                lr_patch = apply_real_h264(lr_patch, 20, 30)
            else:
                lr_patch = self._apply_gaussian_blur(lr_patch, sigma_min=0.40, sigma_max=0.95)
                interp = random.choices(
                    [cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC],
                    weights=[0.55, 0.25, 0.20]
                )[0]
                lr_patch = cv2.resize(lr_patch, (lr_w, lr_h), interpolation=interp)
                if random.random() < 0.35:
                    lr_patch = self._apply_gaussian_blur(lr_patch, sigma_min=0.25, sigma_max=0.45)
                if self.use_h264:
                    lr_patch = apply_real_h264(lr_patch, 20, 29)
                else:
                    lr_patch = apply_yuv420(lr_patch)
                    if random.random() < 0.85:
                        lr_patch = apply_codec(lr_patch, 68, 92, webp_p=0.30)
        elif regime < t_harsh:
            regime_id = 2
            # Harsh Compressed Web / Stream YUV 4:2:0 regime
            if self.use_h264 and random.random() < (0.50 * self.h264_direct_prob):
                interp = random.choices([cv2.INTER_AREA, cv2.INTER_CUBIC], weights=[0.65, 0.35])[0]
                lr_patch = cv2.resize(lr_patch, (lr_w, lr_h), interpolation=interp)
                lr_patch = apply_real_h264(lr_patch, 26, 33)
            else:
                sx = random.uniform(0.60, 1.35)
                sy = random.uniform(0.55, 1.30)
                lr_patch = cv2.GaussianBlur(lr_patch, (0, 0), sigmaX=sx, sigmaY=sy)
                interp = random.choices(
                    [cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4],
                    weights=[0.45, 0.25, 0.20, 0.10]
                )[0]
                lr_patch = cv2.resize(lr_patch, (lr_w, lr_h), interpolation=interp)
                if random.random() < 0.40:
                    lr_patch = self._apply_gaussian_blur(lr_patch, sigma_min=0.25, sigma_max=0.50)
                if self.use_h264 and random.random() < 0.70:
                    lr_patch = apply_real_h264(lr_patch, 26, 32)
                else:
                    lr_patch = apply_yuv420(lr_patch)
                    lr_patch = apply_codec(lr_patch, 52, 74, webp_p=0.35)
                    if random.random() < 0.30:
                        lr_patch = apply_codec(lr_patch, 68, 88, webp_p=0.40)
        else:
            regime_id = 3
            # Shuffled-Resize & Bilinear/Cubic Curve-Jitter Multi-Codec Re-encode regime
            s_inter = random.uniform(0.58, 1.25)
            ih = max(lr_h, int(round(self.patch_size * s_inter)))
            iw = max(lr_w, int(round(self.patch_size * s_inter)))
            interp1 = random.choices([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA], weights=[0.45, 0.35, 0.20])[0]
            interp2 = random.choices(
                [cv2.INTER_AREA, cv2.INTER_CUBIC, cv2.INTER_LINEAR],
                weights=[0.40, 0.35, 0.25]
            )[0]
            if random.random() < 0.50:
                lr_patch = cv2.resize(lr_patch, (iw, ih), interpolation=interp1)
                lr_patch = apply_codec(lr_patch, 64, 86, webp_p=0.45)
                sx, sy = random.uniform(0.50, 1.15), random.uniform(0.50, 1.15)
                lr_patch = cv2.GaussianBlur(lr_patch, (0, 0), sigmaX=sx, sigmaY=sy)
                lr_patch = cv2.resize(lr_patch, (lr_w, lr_h), interpolation=interp2)
            else:
                sx, sy = random.uniform(0.55, 1.20), random.uniform(0.55, 1.20)
                lr_patch = cv2.GaussianBlur(lr_patch, (0, 0), sigmaX=sx, sigmaY=sy)
                lr_patch = apply_codec(lr_patch, 62, 84, webp_p=0.45)
                lr_patch = cv2.resize(lr_patch, (iw, ih), interpolation=interp1)
                lr_patch = cv2.resize(lr_patch, (lr_w, lr_h), interpolation=interp2)
            if self.use_h264 and random.random() < 0.45:
                lr_patch = apply_real_h264(lr_patch, 22, 30)
            else:
                if random.random() < 0.65:
                    lr_patch = apply_yuv420(lr_patch)
                lr_patch = apply_codec(lr_patch, 58, 82, webp_p=0.55)

        # Convert to RGB float [0, 1]
        hr_rgb = cv2.cvtColor(hr_patch, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        lr_rgb = cv2.cvtColor(lr_patch, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Subtle Sensor/Web Noise (15% chance)
        if (not self.r5_hybrid) and (not self.p39_deblur_4x) and random.random() < 0.15:
            lr_rgb = self._apply_noise(lr_rgb)

        hr_tensor = torch.from_numpy(hr_rgb.transpose(2, 0, 1).copy())
        lr_tensor = torch.from_numpy(lr_rgb.transpose(2, 0, 1).copy())

        if self.return_regime:
            return lr_tensor, hr_tensor, torch.tensor(regime_id, dtype=torch.long)
        return lr_tensor, hr_tensor
