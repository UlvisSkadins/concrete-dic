"""Image sequences and timestamps.

Times come, in this order of preference, from
1. EXIF DateTimeOriginal (+ SubsecTimeOriginal) – DSLR / mirrorless cameras,
2. a fixed interval given by the user (``interval_s``) – e.g. intervalometer or trigger,
3. the file modification time (last resort – copying files may change it).

Images are read from disk when they are needed and only the last few are kept: a
24-megapixel image takes 96 MB as float32, and a test has hundreds of them.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

_EXIF_DATETIME_ORIGINAL = 36867
_EXIF_SUBSEC_ORIGINAL = 37521
_EXIF_IFD = 0x8769


def _natural_key(path: Path):
    """Sort 'img_2' before 'img_10'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def read_timestamp(path: str | Path) -> datetime | None:
    """Return the EXIF capture time of an image, or None if it has none."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            sub = exif.get_ifd(_EXIF_IFD)
            raw = sub.get(_EXIF_DATETIME_ORIGINAL) or exif.get(306)  # 306 = DateTime
            if not raw:
                return None
            t = datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S")
            subsec = sub.get(_EXIF_SUBSEC_ORIGINAL)
            if subsec:
                digits = str(subsec).strip()
                if digits.isdigit():
                    t = t.replace(microsecond=int(float("0." + digits) * 1e6))
            return t
    except Exception:
        return None


def load_gray(path: str | Path, crop: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Load an image as a float32 grey-level array (0–255 scale kept for 8 bit).

    ``crop = (x0, y0, x1, y1)`` px keeps columns x0 … x1-1 and rows y0 … y1-1.
    """
    with Image.open(path) as im:
        if crop is not None:
            x0, y0, x1, y1 = crop
            if not (0 <= x0 < x1 <= im.width and 0 <= y0 < y1 <= im.height):
                raise ValueError(f"crop {tuple(crop)} does not fit in the image "
                                 f"({im.width} x {im.height} px)")
            im = im.crop((x0, y0, x1, y1))
        if im.mode not in ("L", "I;16", "I", "F"):
            im = im.convert("L")
        return np.asarray(im, dtype=np.float32)


@dataclass
class ImageSequence:
    """An ordered set of images with their time in seconds from the first image.

    ``crop = (x0, y0, x1, y1)`` px limits every image to that part. Everything
    computed from the sequence is then in cropped coordinates: convert points with
    ``to_crop`` before tracking and results with ``to_full`` afterwards.
    ``cache_size`` is the number of images kept in memory.
    """

    paths: list[Path]
    times_s: np.ndarray
    start_time: datetime | None = None
    time_source: str = "unknown"
    crop: tuple[int, int, int, int] | None = None
    cache_size: int = 2
    _cache: OrderedDict = field(default_factory=OrderedDict, repr=False)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> np.ndarray:
        i = range(len(self.paths))[i]                  # negative index, IndexError at the end
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        while self._cache and len(self._cache) >= self.cache_size:
            self._cache.popitem(last=False)            # make room before loading, not after
        img = load_gray(self.paths[i], self.crop)
        if self.cache_size > 0:
            self._cache[i] = img
        return img

    def _shift(self, points, sign: int):
        dx, dy = (self.crop[0], self.crop[1]) if self.crop is not None else (0, 0)
        if isinstance(points, dict):
            return {n: (p[0] + sign * dx, p[1] + sign * dy) for n, p in points.items()}
        return np.asarray(points, dtype=float) + sign * np.array([dx, dy], dtype=float)

    def to_crop(self, points):
        """Full-image coordinates -> coordinates in the cropped images.

        ``points``: dict name -> (x, y), or an array whose last axis is (x, y).
        """
        return self._shift(points, -1)

    def to_full(self, points):
        """Coordinates in the cropped images -> full-image coordinates."""
        return self._shift(points, +1)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.paths]

    def absolute_times(self) -> list[datetime] | None:
        if self.start_time is None:
            return None
        from datetime import timedelta
        return [self.start_time + timedelta(seconds=float(t)) for t in self.times_s]


def load_sequence(
    folder: str | Path | Sequence[str | Path],
    pattern: str = "*",
    interval_s: float | None = None,
    crop: tuple[int, int, int, int] | None = None,
    cache_size: int = 2,
) -> ImageSequence:
    """Collect images from a folder (or a list of files) and work out their times.

    Parameters
    ----------
    folder : folder with images, or an explicit list of image paths
    pattern : glob pattern inside the folder, e.g. ``"DSC_*.JPG"``
    interval_s : if given, times are ``0, interval_s, 2*interval_s ...`` and EXIF is ignored
    crop : (x0, y0, x1, y1) px, the part of every image to use – see ``ImageSequence``
    cache_size : number of images kept in memory
    """
    if isinstance(folder, (str, Path)) and Path(folder).is_dir():
        paths = [p for p in Path(folder).glob(pattern) if p.suffix.lower() in IMAGE_EXTENSIONS]
    else:
        paths = [Path(p) for p in folder]  # type: ignore[union-attr]
    paths = sorted(paths, key=_natural_key)
    if not paths:
        raise FileNotFoundError(f"No images found in {folder!r} matching {pattern!r}")

    keep = {"crop": crop, "cache_size": cache_size}
    if interval_s is not None:
        return ImageSequence(paths, np.arange(len(paths)) * float(interval_s), None, "interval", **keep)

    stamps = [read_timestamp(p) for p in paths]
    if all(s is not None for s in stamps):
        t0 = stamps[0]
        times = np.array([(s - t0).total_seconds() for s in stamps])  # type: ignore[operator]
        return ImageSequence(paths, times, t0, "exif", **keep)

    mtimes = np.array([p.stat().st_mtime for p in paths])
    return ImageSequence(paths, mtimes - mtimes[0],
                         datetime.fromtimestamp(mtimes[0]), "file_mtime", **keep)
