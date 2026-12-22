"""Rasterise a vector figure PDF to the image the paper includes.

The paper's figures are JPG at 300 dpi (scripts/case_study/_case_style.py), so a
hand-drawn PDF figure is converted the same way: rendered at the requested dpi,
flattened onto white because JPEG has no alpha, and written at high quality. A
destination ending in .png is written as lossless PNG instead, which costs more
bytes but leaves line art and text edges untouched.

    python scripts/pdf_figure_to_image.py methtsr.pdf paper/figures/methtsr.jpg
    python scripts/pdf_figure_to_image.py torcher.pdf torcher.png
"""

import argparse
from pathlib import Path

import fitz
from PIL import Image


def ink_box(img: Image.Image, threshold: int = 247):
    """Bounding box of everything darker than `threshold`, i.e. the drawn content."""
    mask = img.convert("L").point(lambda v: 255 if v < threshold else 0)
    return mask.getbbox()


def convert(src: Path, dst: Path, dpi: int, page: int, quality: int, trim: float | None) -> None:
    doc = fitz.open(src)
    pg = doc[page]
    pix = pg.get_pixmap(dpi=dpi, alpha=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    if img.mode != "RGB":                      # JPEG carries no alpha channel
        img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("RGB")
    if trim is not None:
        box = ink_box(img)
        if box:
            pad = int(trim * dpi)              # margin in inches, kept around the content
            img = img.crop((max(0, box[0] - pad), max(0, box[1] - pad),
                            min(img.width, box[2] + pad), min(img.height, box[3] + pad)))
            print(f"  trimmed to content + {trim} in: {img.width}x{img.height} px "
                  f"({img.width / dpi:.2f}x{img.height / dpi:.2f} in)")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.suffix.lower() == ".png":
        img.save(dst, "PNG", optimize=True, dpi=(dpi, dpi))
    else:
        img.save(dst, "JPEG", quality=quality, subsampling=0, optimize=True, dpi=(dpi, dpi))
    w_in, h_in = pg.rect.width / 72, pg.rect.height / 72
    print(f"{src.name}: {w_in:.2f}x{h_in:.2f} in -> {dst} "
          f"({img.width}x{img.height} px at {dpi} dpi, aspect {img.width / img.height:.2f}:1, "
          f"{dst.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--page", type=int, default=0)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--trim", type=float, default=None,
                    help="crop to the drawn content, keeping this margin in inches")
    a = ap.parse_args()
    convert(Path(a.src), Path(a.dst), a.dpi, a.page, a.quality, a.trim)


if __name__ == "__main__":
    main()
