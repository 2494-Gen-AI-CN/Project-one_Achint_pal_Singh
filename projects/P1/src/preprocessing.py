"""The actual pixel-only input preparation; assumes a green laboratory background."""
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image, ImageOps

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def local_patches(row, *, include_global=False):
    """Return pixels and geometry, never consulting labels or annotations.

    Neutral-band positioning assumes the source laboratory green background.
    It is not a general field cable detector.
    """
    if sha256(row["path"]) != row["sha256"]:
        raise ValueError("Source image integrity failure")
    with Image.open(row["path"]) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        width, height = image.size
        size = min(512, width, height)
        views, boxes = [], []
        for left in np.linspace(0, width - size, 4).astype(int):
            column = np.asarray(
                image.crop((left, 0, left + size, height)), dtype=np.float32
            )
            maximum, minimum = column.max(axis=2), column.min(axis=2)
            neutral = ((maximum - minimum) / (maximum + 1) < 0.25) & (maximum > 32)
            profile = np.convolve(
                neutral.mean(axis=1),
                np.ones(min(64, height)) / min(64, height),
                mode="same",
            )
            center = int(profile.argmax()) if profile.max() > 0.05 else height // 2
            top = int(np.clip(center - size // 2, 0, height - size))
            box = (int(left), top, int(left + size), top + size)
            views.append(
                np.asarray(
                    image.crop(box).resize((224, 224), Image.Resampling.BICUBIC),
                    dtype=np.uint8,
                )
            )
            boxes.append(box)
        global_image = (
            np.asarray(ImageOps.pad(image, (224, 224), color=(0, 0, 0)), dtype=np.uint8)
            if include_global
            else None
        )
    result = (np.stack(views), np.asarray(boxes, dtype=np.int32))
    return (*result, global_image) if include_global else result
