from __future__ import annotations

import random

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def apply_corruption(
    image: Image.Image,
    issue: str | None,
    severity: float,
    rng: random.Random,
) -> Image.Image:
    image = image.convert("RGB")
    severity = min(max(severity, 0.0), 1.0)
    if issue is None:
        return image
    if issue == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=0.8 + 4.2 * severity))
    if issue == "low_light":
        return ImageEnhance.Brightness(image).enhance(0.8 - 0.65 * severity)
    if issue == "glare":
        return _add_glare(image, severity, rng)
    if issue == "perspective":
        return _add_perspective(image, severity, rng)
    if issue == "cutoff_or_too_small":
        return _crop_or_shrink_document(image, severity, rng)
    raise ValueError(f"Unknown issue: {issue}")


def _add_glare(image: Image.Image, severity: float, rng: random.Random) -> Image.Image:
    width, height = image.size
    overlay = Image.new("RGBA", image.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    glare_width = int(width * (0.18 + 0.35 * severity))
    glare_height = int(height * (0.08 + 0.22 * severity))
    center_x = rng.randint(glare_width // 2, max(glare_width // 2, width - glare_width // 2))
    center_y = rng.randint(glare_height // 2, max(glare_height // 2, height - glare_height // 2))
    box = (
        center_x - glare_width // 2,
        center_y - glare_height // 2,
        center_x + glare_width // 2,
        center_y + glare_height // 2,
    )
    draw.ellipse(box, fill=(255, 255, 255, int(120 + 120 * severity)))
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=max(2, glare_height // 5)))
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def _add_perspective(image: Image.Image, severity: float, rng: random.Random) -> Image.Image:
    width, height = image.size
    offset_x = int(width * (0.02 + 0.12 * severity))
    offset_y = int(height * (0.02 + 0.12 * severity))
    left_top = (rng.randint(0, offset_x), rng.randint(0, offset_y))
    right_top = (width - rng.randint(0, offset_x), rng.randint(0, offset_y))
    right_bottom = (width - rng.randint(0, offset_x), height - rng.randint(0, offset_y))
    left_bottom = (rng.randint(0, offset_x), height - rng.randint(0, offset_y))
    quad = (*left_top, *left_bottom, *right_bottom, *right_top)
    return image.transform(image.size, Image.Transform.QUAD, quad, resample=Image.Resampling.BICUBIC)


def _crop_or_shrink_document(
    image: Image.Image, severity: float, rng: random.Random
) -> Image.Image:
    width, height = image.size
    if rng.random() < 0.5:
        scale = 0.75 - 0.35 * severity
        small = image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.BICUBIC,
        )
        canvas = Image.new("RGB", image.size, (48, 48, 48))
        canvas.paste(small, ((width - small.width) // 2, (height - small.height) // 2))
        return canvas

    crop_ratio = 0.03 + 0.18 * severity
    horizontal = int(width * crop_ratio)
    vertical = int(height * crop_ratio)
    side = rng.choice(("left", "right", "top", "bottom"))
    box = {
        "left": (horizontal, 0, width, height),
        "right": (0, 0, width - horizontal, height),
        "top": (0, vertical, width, height),
        "bottom": (0, 0, width, height - vertical),
    }[side]
    return image.crop(box).resize((width, height), Image.Resampling.BICUBIC)

