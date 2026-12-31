"""PIL/numpy rendering of masks, overlay images and transparent cutouts."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Colors that stay readable on light and dark photographs.
PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 59, 48),
    (52, 199, 89),
    (0, 122, 255),
    (255, 149, 0),
    (175, 82, 222),
    (255, 45, 85),
    (90, 200, 250),
    (255, 204, 0),
    (88, 86, 214),
    (255, 105, 180),
)


def prompt_color(prompt_index: int) -> tuple[int, int, int]:
    return PALETTE[prompt_index % len(PALETTE)]


def instance_color(prompt_index: int, instance_index: int) -> tuple[int, int, int]:
    return PALETTE[(prompt_index * 4 + instance_index + 1) % len(PALETTE)]


def union_masks(masks: np.ndarray) -> np.ndarray:
    """Combine instance masks (N, H, W) into one boolean (H, W) mask."""

    if masks.shape[0] == 0:
        return np.zeros(masks.shape[1:], dtype=bool)
    return masks.any(axis=0)


def make_binary_mask(union: np.ndarray) -> Image.Image:
    """White where the concept was detected, black elsewhere."""

    return Image.fromarray(union.astype(np.uint8) * 255)


def make_transparent(image: Image.Image, union: np.ndarray) -> Image.Image:
    """RGBA cutout: original pixels inside the mask, transparent outside."""

    rgba = image.convert("RGBA")
    alpha = Image.fromarray(union.astype(np.uint8) * 255)
    rgba.putalpha(alpha)
    return rgba


def _default_font(image_height: int) -> ImageFont.ImageFont:
    size = max(14, min(28, image_height // 40))
    for candidate in (
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                break
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow versions have no size argument
        return ImageFont.load_default()


def make_overlay(
    image: Image.Image,
    *,
    union: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    label: str,
    tint: tuple[int, int, int],
    box_colors: Sequence[tuple[int, int, int]],
    alpha: float = 0.45,
    draw_boxes: bool = True,
) -> Image.Image:
    """Tint the union mask on top of the image and draw per-instance boxes."""

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    if alpha > 0 and union.any():
        coverage = (union.astype(np.float32) * alpha)[..., None]
        rgb = rgb * (1.0 - coverage) + np.asarray(tint, dtype=np.float32) * coverage
    overlay = Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8))

    if not draw_boxes or len(boxes) == 0:
        return overlay

    width, height = overlay.size
    draw = ImageDraw.Draw(overlay)
    font = _default_font(height)
    line_width = max(2, min(width, height) // 300)
    for index, (box, score) in enumerate(zip(boxes, scores)):
        x0, y0, x1, y1 = (float(v) for v in box)
        x0 = int(np.clip(round(x0), 0, width - 1))
        y0 = int(np.clip(round(y0), 0, height - 1))
        x1 = int(np.clip(round(x1), 0, width - 1))
        y1 = int(np.clip(round(y1), 0, height - 1))
        if x1 <= x0 or y1 <= y0:
            continue
        color = box_colors[index % len(box_colors)] if box_colors else tint
        draw.rectangle((x0, y0, x1, y1), outline=color, width=line_width)

        text = f"{label} {score:.2f}"
        text_bbox = draw.textbbox((0, 0), text, font=font, stroke_width=1)
        text_height = text_bbox[3] - text_bbox[1]
        text_y = y0 - text_height - 6
        if text_y < 0:
            text_y = y0 + 4
        draw.text(
            (x0 + 4, text_y),
            text,
            fill=color,
            font=font,
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )
    return overlay
