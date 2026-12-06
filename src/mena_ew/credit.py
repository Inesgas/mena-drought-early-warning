"""Author credit written onto every figure, as a strip below the plot and in the PNG metadata."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

AUTHOR = "Dr. Ines Gasmi"
YEAR = 2026
REPO = "github.com/Inesgas/mena-drought-early-warning"
NOTICE = f"© {YEAR} {AUTHOR}   {REPO}   CC BY 4.0"


def _font(size: int) -> ImageFont.ImageFont:
    try:
        from matplotlib import font_manager

        return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    except Exception:  # pragma: no cover - matplotlib always ships DejaVu Sans
        return ImageFont.load_default()


def stamp(img: Image.Image) -> tuple[Image.Image, PngImagePlugin.PngInfo]:
    """Return the image with a credit strip added underneath, and matching PNG metadata."""
    img = img.convert("RGB")
    size = max(11, round(img.width / 140))
    strip = round(size * 2.1)
    out = Image.new("RGB", (img.width, img.height + strip), "white")
    out.paste(img, (0, 0))
    draw = ImageDraw.Draw(out)
    font = _font(size)
    w = draw.textlength(NOTICE, font=font)
    draw.text((img.width - w - size, img.height + (strip - size) / 2 - 1), NOTICE, fill=(120, 120, 120), font=font)
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Author", AUTHOR)
    meta.add_text("Copyright", f"© {YEAR} {AUTHOR}. Licensed CC BY 4.0. {REPO}")
    return out, meta


def save_figure(fig, path, **kwargs) -> None:
    """Save a matplotlib figure as PNG with the author credit."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", **kwargs)
    buf.seek(0)
    out, meta = stamp(Image.open(buf))
    dpi = kwargs.get("dpi", fig.dpi)
    out.save(path, pnginfo=meta, dpi=(dpi, dpi))


def stamp_file(path: str | Path) -> bool:
    """Add the credit to an existing PNG; files already credited are left alone."""
    path = Path(path)
    img = Image.open(path)
    if "Copyright" in getattr(img, "text", {}):
        return False
    out, meta = stamp(img)
    out.save(path, pnginfo=meta, dpi=img.info.get("dpi", (150, 150)))
    return True
