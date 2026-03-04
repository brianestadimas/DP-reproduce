import numpy as np
from pathlib import Path
from PIL import Image
import argparse
from tqdm import tqdm


def center_crop(img: Image.Image, width: int, height: int) -> Image.Image:
    arr = np.array(img)
    crop = min(arr.shape[:2])
    arr = arr[
        (arr.shape[0] - crop) // 2 : (arr.shape[0] + crop) // 2,
        (arr.shape[1] - crop) // 2 : (arr.shape[1] + crop) // 2,
    ]

    channels = arr.shape[2] if arr.ndim == 3 else 1
    mode = {1: "L", 3: "RGB"}.get(channels, None)
    if mode is None:
        # Fallback: if something odd happens, convert via PIL first
        img = Image.fromarray(arr.astype(np.uint8, copy=False))
        img = img.convert("RGB")
    else:
        img = Image.fromarray(arr, mode)

    return img.resize((width, height), Image.LANCZOS)


def iter_image_files(source: Path):
    exts = ["*.tif", "*.tiff", "*.TIF", "*.TIFF"]
    for pat in exts:
        yield from source.rglob(pat)


def main(args):
    source = Path(args.source)
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    width, height = args.width, args.height
    out_mode = args.out_mode  # "L" or "RGB"

    image_fnames = sorted(list(iter_image_files(source)))
    if len(image_fnames) == 0:
        raise RuntimeError(f"No .tif/.tiff found under: {source}")

    # For "same logic by subfolders": class = immediate parent folder name
    # Example: source/letter/xxx.tif  -> class "letter"
    counters = {}  # per-class index

    for fname in tqdm(image_fnames, desc="Processing"):
        cls = fname.parent.name
        cls_out_dir = dest / cls
        cls_out_dir.mkdir(parents=True, exist_ok=True)

        try:
            img = Image.open(fname)
        except Exception:
            continue

        # Normalize image mode first
        # Common TIFF modes: L, RGB, CMYK, 1, P, I;16, etc.
        if out_mode == "L":
            img = img.convert("L")
        else:
            img = img.convert("RGB")

        img = center_crop(img, width, height)

        idx = counters.get(cls, 0)
        counters[cls] = idx + 1

        out_path = cls_out_dir / f"{idx:08d}.png"
        img.save(out_path)

    # Simple summary
    total = sum(counters.values())
    print(f"Done. Wrote {total} images into: {dest}")
    print("Per-class counts:")
    for k in sorted(counters.keys()):
        print(f"  {k}: {counters[k]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--dest", type=str, required=True)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument(
        "--out_mode",
        type=str,
        default="L",
        choices=["L", "RGB"],
        help="Output color mode: L=grayscale, RGB=color",
    )
    args = parser.parse_args()
    main(args)
