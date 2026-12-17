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
)


@dataclass(frozen=True)
class DegradationParams:
    profile: str
    seed: int
    angle_deg: float
    perspective_strength: float
    blur_sigma: float
    shadow_strength: float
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

    # Mild border padding so rotated/warped document corners stay cleanly inside the frame
    pad = max(24, int(round(max(h, w) * 0.04)))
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

    # Random diagonal/radial phone shadow across part of the page
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    proj = np.cos(angle) * (gx - 0.5) + np.sin(angle) * (gy - 0.5)
    norm_proj = np.clip((proj + 0.65) / 1.3, 0.0, 1.0)
    mask = (1.0 - shadow_strength) + (shadow_strength * norm_proj)
    lit = bgr.astype(np.float32) * mask[:, :, None]
    return np.clip(lit, 0, 255).astype(np.uint8)


def apply_degradation(
    image: Image.Image,
    *,
    seed: int,
    profile: str = "phone_photo_mild",
) -> tuple[Image.Image, dict[str, Any]]:
    """Apply reproducible camera/scanner degradations and return (degraded_image, params)."""
    if profile not in DEGRADATION_PROFILES:
        raise ValueError(f"Unknown degradation profile {profile!r}")

    rng = np.random.default_rng(seed)
    rgb = np.array(image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if profile == "clean_scan":
        angle = float(rng.uniform(-0.8, 0.8))
        persp = 0.0
        blur_sigma = 0.0
        shadow = 0.0
        contrast = 1.0
        jpeg_q = int(rng.integers(85, 93))
    elif profile == "phone_photo_mild":
        angle = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.2, 4.2))
        persp = float(rng.uniform(0.015, 0.032))
        blur_sigma = float(rng.uniform(0.35, 0.65))
        shadow = float(rng.uniform(0.12, 0.24))
        contrast = float(rng.uniform(0.92, 1.0))
        jpeg_q = int(rng.integers(68, 82))
    elif profile == "angled_shadow_blur":
        angle = float(rng.choice([-1.0, 1.0]) * rng.uniform(3.0, 6.2))
        persp = float(rng.uniform(0.035, 0.058))
        blur_sigma = float(rng.uniform(0.75, 1.15))
        shadow = float(rng.uniform(0.28, 0.44))
        contrast = float(rng.uniform(0.86, 0.96))
        jpeg_q = int(rng.integers(48, 66))
    else:  # thermal_faded
        angle = float(rng.uniform(-2.0, 2.0))
        persp = float(rng.uniform(0.008, 0.02))
        blur_sigma = float(rng.uniform(0.55, 0.85))
        shadow = float(rng.uniform(0.10, 0.20))
        contrast = float(rng.uniform(0.62, 0.76))
        jpeg_q = int(rng.integers(58, 74))

    out = _apply_perspective_and_rotation(
        bgr, rng, angle_deg=angle, perspective_strength=persp
    )
    out = _apply_shadow_gradient(out, rng, shadow_strength=shadow)

    if contrast < 0.999:
        # Fade ink toward paper tone (235)
        faded = 235.0 - (235.0 - out.astype(np.float32)) * contrast
        out = np.clip(faded, 0, 255).astype(np.uint8)

    if blur_sigma > 0.1:
        ksize = 3 if blur_sigma < 0.95 else 5
        out = cv2.GaussianBlur(out, (ksize, ksize), sigmaX=blur_sigma)

    # Mild sensor speckle for phone photos / thermal slips
    if profile in ("phone_photo_mild", "angled_shadow_blur", "thermal_faded"):
        noise = rng.normal(0.0, 3.0, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(out_rgb, mode="RGB")

    # Apply real JPEG compression round-trip artifacts cleanly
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
        contrast_alpha=round(contrast, 3),
        jpeg_quality=jpeg_q,
    )
    return final_img, asdict(params)
