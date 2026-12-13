"""Image preprocessing for square-stretched prescription handwriting crops."""

from PIL import Image
import numpy as np


def crop_ink_bbox(
    img: Image.Image,
    ink_thresh: int = 215,
    min_pixels_per_axis: int = 3,
    pad_frac: float = 0.08,
    preserve_aspect_canvas: bool = False,
    unstretch_ratio: float = 1.0,
) -> Image.Image:
    """Tightly crop around handwriting ink from 512x512 white-padded prescription crops.

    Args:
        img: Input PIL image.
        ink_thresh: Grayscale value below which pixels count as ink.
        min_pixels_per_axis: Filters isolated 1-2px compression specks.
        pad_frac: Fractional white border added around detected ink box.
        preserve_aspect_canvas: If True, pads back to a square white canvas so aspect-squishing
            vision processors preserve handwriting proportions.
        unstretch_ratio: If > 1.0 (e.g. 1.5), widens horizontally to undo vertical stretching.
    """
    rgb = img.convert("RGB")
    gray = np.array(img.convert("L"))
    mask = gray < ink_thresh

    row_counts = mask.sum(axis=1)
    col_counts = mask.sum(axis=0)
    valid_rows = np.where(row_counts >= min_pixels_per_axis)[0]
    valid_cols = np.where(col_counts >= min_pixels_per_axis)[0]

    if len(valid_rows) == 0 or len(valid_cols) == 0:
        return rgb

    y0, y1 = int(valid_rows[0]), int(valid_rows[-1]) + 1
    x0, x1 = int(valid_cols[0]), int(valid_cols[-1]) + 1

    h, w = y1 - y0, x1 - x0
    pad_y = max(6, int(h * pad_frac))
    pad_x = max(6, int(w * pad_frac))

    y0 = max(0, y0 - pad_y)
    y1 = min(gray.shape[0], y1 + pad_y)
    x0 = max(0, x0 - pad_x)
    x1 = min(gray.shape[1], x1 + pad_x)

    cropped = rgb.crop((x0, y0, x1, y1))

    if unstretch_ratio != 1.0:
        cw, ch = cropped.size
        new_w = max(16, int(round(cw * unstretch_ratio)))
        cropped = cropped.resize((new_w, ch), Image.Resampling.BICUBIC)

    if preserve_aspect_canvas:
        cw, ch = cropped.size
        side = max(cw, ch)
        canvas = Image.new("RGB", (side, side), (255, 255, 255))
        canvas.paste(cropped, ((side - cw) // 2, (side - ch) // 2))
        return canvas

    return cropped
