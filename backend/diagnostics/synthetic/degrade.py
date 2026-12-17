from __future__ import annotations

import io
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

DEGRADATION_PROFILES = (
    "clean_scan",
    "phone_photo_mild",
    "angled_shadow_blur",
    "thermal_faded",
    "cropped_edge",
    "partial_glare",
    "folded_crease",
    "tilted_small_print",
)


@dataclass(frozen=True)
class DegradationParams:
    profile: str
    seed: int
    angle_deg: float
    perspective_strength: float
    blur_sigma: float
    shadow_strength: float
    glare_strength: float
    crease_strength: float
    cropped_edge_side: str | None
    contrast_alpha: float
    jpeg_quality: int


def _apply_perspective_and_rotation(
    bgr: np.ndarray,
    rng: np.random.Generator,
    *,
    angle_deg: float,
    perspective_strength: float,
) -> np.ndarray:
    h, w = bgr.shape[:2]
    pad = max(36, int(round(max(h, w) * 0.045)))
    padded = cv2.copyMakeBorder(
        bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(242, 244, 247)
    )
    ph, pw = padded.shape[:2]

    if abs(angle_deg) > 0.05:
        center = (pw / 2.0, ph / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        padded = cv2.warpAffine(
            padded,
            rot_mat,
            (pw, ph),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(242, 244, 247),
        )

    if perspective_strength > 0.0:
        jx = float(pw * perspective_strength)
        jy = float(ph * perspective_strength)
        src = np.float32([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]])
        dst = np.float32(
            [
                [rng.uniform(0, jx), rng.uniform(0, jy)],
                [pw - 1 - rng.uniform(0, jx), rng.uniform(0, jy)],
                [pw - 1 - rng.uniform(0, jx), ph - 1 - rng.uniform(0, jy)],
                [rng.uniform(0, jx), ph - 1 - rng.uniform(0, jy)],
            ]
        )
        p_mat = cv2.getPerspectiveTransform(src, dst)
        padded = cv2.warpPerspective(
            padded,
            p_mat,
            (pw, ph),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(236, 239, 243),
        )

    return padded


def _apply_shadow_gradient(
    bgr: np.ndarray,
    rng: np.random.Generator,
    *,
    shadow_strength: float,
) -> np.ndarray:
    if shadow_strength <= 0.01:
        return bgr
    h, w = bgr.shape[:2]
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    proj = np.cos(angle) * (gx - 0.5) + np.sin(angle) * (gy - 0.5)
    norm_proj = np.clip((proj + 0.65) / 1.3, 0.0, 1.0)
    mask = (1.0 - shadow_strength) + (shadow_strength * norm_proj)
    return np.clip(bgr.astype(np.float32) * mask[:, :, None], 0, 255).astype(np.uint8)


def _apply_partial_glare(
    bgr: np.ndarray,
    rng: np.random.Generator,
    *,
    glare_strength: float,
) -> np.ndarray:
    if glare_strength <= 0.01:
        return bgr
    h, w = bgr.shape[:2]
    cx = float(rng.uniform(0.28, 0.72) * w)
    cy = float(rng.uniform(0.28, 0.72) * h)
    sigma_x = float(rng.uniform(0.14, 0.24) * w)
    sigma_y = float(rng.uniform(0.14, 0.24) * h)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    gauss = np.exp(-(((xs - cx) ** 2) / (2 * sigma_x**2) + ((ys - cy) ** 2) / (2 * sigma_y**2)))
    blend = np.clip(gauss * glare_strength, 0.0, 0.85)[:, :, None]
    out = bgr.astype(np.float32) * (1.0 - blend) + 255.0 * blend
    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_folded_crease(
    bgr: np.ndarray,
    rng: np.random.Generator,
    *,
    crease_strength: float,
) -> np.ndarray:
    if crease_strength <= 0.01:
        return bgr
    h, w = bgr.shape[:2]
    out = bgr.astype(np.float32)
    # Horizontal fold line near middle + mild secondary vertical crease
    fold_y = float(rng.uniform(0.40, 0.62) * h)
    band = max(4.0, h * 0.012)
    ys = np.arange(h, dtype=np.float32)[:, None]
    # Dark ridge + bright highlight side simulating 3D paper fold
    dark_ridge = np.exp(-((ys - fold_y) ** 2) / (2 * (band * 0.45) ** 2))
    light_ridge = np.exp(-((ys - (fold_y + band * 0.7)) ** 2) / (2 * (band * 0.55) ** 2))
    delta = (-dark_ridge * 95.0 + light_ridge * 50.0) * crease_strength
    out = out + delta[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_edge_crop(
    bgr: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    h, w = bgr.shape[:2]
    side = str(rng.choice(["right", "bottom", "left"]))
    frac = float(rng.uniform(0.035, 0.065))
    if side == "right":
        return bgr[:, : max(100, int(w * (1.0 - frac)))], side
    if side == "left":
        return bgr[:, int(w * frac) :], side
    return bgr[: max(100, int(h * (1.0 - frac))), :], side


def apply_degradation(
    image: Image.Image,
    *,
    seed: int,
    profile: str = "phone_photo_mild",
) -> tuple[Image.Image, dict[str, Any]]:
    """Apply reproducible camera/scanner degradations scaled cleanly to image resolution."""
    if profile not in DEGRADATION_PROFILES:
        raise ValueError(f"Unknown degradation profile {profile!r}")

    rng = np.random.default_rng(seed)
    rgb = np.array(image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    res_scale = max(1.0, max(bgr.shape[:2]) / 1400.0)

    angle = 0.0
    persp = 0.0
    blur_sigma = 0.0
    shadow = 0.0
    glare = 0.0
    crease = 0.0
    contrast = 1.0
    crop_side: str | None = None
    jpeg_q = 86

    if profile == "clean_scan":
        angle = float(rng.uniform(-0.8, 0.8))
        jpeg_q = int(rng.integers(85, 93))
    elif profile == "phone_photo_mild":
        angle = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.2, 4.0))
        persp = float(rng.uniform(0.015, 0.032))
        blur_sigma = float(rng.uniform(0.45, 0.75)) * res_scale
        shadow = float(rng.uniform(0.12, 0.24))
        contrast = float(rng.uniform(0.92, 1.0))
        jpeg_q = int(rng.integers(68, 82))
    elif profile == "angled_shadow_blur":
        angle = float(rng.choice([-1.0, 1.0]) * rng.uniform(3.0, 6.2))
        persp = float(rng.uniform(0.035, 0.058))
        blur_sigma = float(rng.uniform(0.85, 1.25)) * res_scale
        shadow = float(rng.uniform(0.28, 0.45))
        contrast = float(rng.uniform(0.86, 0.96))
        jpeg_q = int(rng.integers(48, 66))
    elif profile == "thermal_faded":
        angle = float(rng.uniform(-2.2, 2.2))
        persp = float(rng.uniform(0.008, 0.02))
        blur_sigma = float(rng.uniform(0.55, 0.85)) * res_scale
        shadow = float(rng.uniform(0.10, 0.20))
        contrast = float(rng.uniform(0.52, 0.68))
        jpeg_q = int(rng.integers(58, 74))
    elif profile == "cropped_edge":
        angle = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 4.0))
        persp = float(rng.uniform(0.015, 0.03))
        shadow = float(rng.uniform(0.10, 0.22))
        crop_side = "pending"
        jpeg_q = int(rng.integers(66, 80))
    elif profile == "partial_glare":
        angle = float(rng.uniform(-3.0, 3.0))
        persp = float(rng.uniform(0.018, 0.035))
        glare = float(rng.uniform(0.58, 0.78))
        shadow = float(rng.uniform(0.12, 0.22))
        jpeg_q = int(rng.integers(62, 78))
    elif profile == "folded_crease":
        angle = float(rng.uniform(-2.5, 2.5))
        persp = float(rng.uniform(0.012, 0.026))
        crease = float(rng.uniform(0.75, 1.05))
        contrast = float(rng.uniform(0.66, 0.82))
        jpeg_q = int(rng.integers(60, 76))
    elif profile == "tilted_small_print":
        angle = float(rng.choice([-1.0, 1.0]) * rng.uniform(5.2, 8.2))
        persp = float(rng.uniform(0.028, 0.048))
        blur_sigma = float(rng.uniform(0.55, 0.90)) * res_scale
        shadow = float(rng.uniform(0.14, 0.26))
        jpeg_q = int(rng.integers(62, 78))

    out = _apply_perspective_and_rotation(
        bgr, rng, angle_deg=angle, perspective_strength=persp
    )
    if crop_side is not None:
        out, crop_side = _apply_edge_crop(out, rng)
    out = _apply_shadow_gradient(out, rng, shadow_strength=shadow)
    out = _apply_partial_glare(out, rng, glare_strength=glare)
    out = _apply_folded_crease(out, rng, crease_strength=crease)

    if contrast < 0.999:
        faded = 235.0 - (235.0 - out.astype(np.float32)) * contrast
        out = np.clip(faded, 0, 255).astype(np.uint8)

    if blur_sigma > 0.2:
        ksize = int(max(3, (int(round(blur_sigma * 3)) | 1)))
        ksize = min(ksize, 9)
        out = cv2.GaussianBlur(out, (ksize, ksize), sigmaX=blur_sigma)

    if profile != "clean_scan":
        noise = rng.normal(0.0, 3.0, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(out_rgb, mode="RGB")

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=jpeg_q)
    buf.seek(0)
    with Image.open(buf) as jpeg_decoded:
        final_img = jpeg_decoded.convert("RGB")

    params = DegradationParams(
        profile=profile,
        seed=seed,
        angle_deg=round(angle, 3),
        perspective_strength=round(persp, 4),
        blur_sigma=round(blur_sigma, 3),
        shadow_strength=round(shadow, 3),
        glare_strength=round(glare, 3),
        crease_strength=round(crease, 3),
        cropped_edge_side=crop_side,
        contrast_alpha=round(contrast, 3),
        jpeg_quality=jpeg_q,
    )
    return final_img, asdict(params)
