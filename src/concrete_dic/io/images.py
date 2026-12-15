"""Image sequences and timestamps.

Times come, in this order of preference, from
1. EXIF DateTimeOriginal (+ SubsecTimeOriginal) – DSLR / mirrorless cameras,
2. a fixed interval given by the user (``interval_s``) – e.g. intervalometer or trigger,
3. the file modification time (last resort – copying files may change it).
"""

from __future__ import annotations

import re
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


def load_gray(path: str | Path) -> np.ndarray:
    """Load an image as a float64 grey-level array (0–255 scale kept for 8 bit)."""
    with Image.open(path) as im:
        if im.mode not in ("L", "I;16", "I", "F"):
            im = im.convert("L")
        return np.asarray(im, dtype=np.float64)


@dataclass
class ImageSequence:
    """An ordered set of images with their time in seconds from the first image."""

    paths: list[Path]
    times_s: np.ndarray
    start_time: datetime | None = None
    time_source: str = "unknown"
    _cache: dict = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> np.ndarray:
        if i not in self._cache:
            self._cache[i] = load_gray(self.paths[i])
        return self._cache[i]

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
) -> ImageSequence:
    """Collect images from a folder (or a list of files) and work out their times.

    Parameters
    ----------
    folder : folder with images, or an explicit list of image paths
    pattern : glob pattern inside the folder, e.g. ``"DSC_*.JPG"``
    interval_s : if given, times are ``0, interval_s, 2*interval_s ...`` and EXIF is ignored
    """
    if isinstance(folder, (str, Path)) and Path(folder).is_dir():
        paths = [p for p in Path(folder).glob(pattern) if p.suffix.lower() in IMAGE_EXTENSIONS]
    else:
        paths = [Path(p) for p in folder]  # type: ignore[union-attr]
    paths = sorted(paths, key=_natural_key)
    if not paths:
        raise FileNotFoundError(f"No images found in {folder!r} matching {pattern!r}")

    if interval_s is not None:
        return ImageSequence(paths, np.arange(len(paths)) * float(interval_s), None, "interval")

    stamps = [read_timestamp(p) for p in paths]
    if all(s is not None for s in stamps):
        t0 = stamps[0]
        times = np.array([(s - t0).total_seconds() for s in stamps])  # type: ignore[operator]
        return ImageSequence(paths, times, t0, "exif")

    mtimes = np.array([p.stat().st_mtime for p in paths])
    return ImageSequence(paths, mtimes - mtimes[0],
                         datetime.fromtimestamp(mtimes[0]), "file_mtime")
