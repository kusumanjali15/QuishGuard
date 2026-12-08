"""QR image -> payload text (OpenCV, optional dependency ``opencv-python-headless``).

A failed decode raises ``DecodeError``; it never becomes an empty string that
would flow into ``scan``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class DecodeError(ValueError):
    """No QR code could be decoded from the image."""


def decode_qr(image: str | Path | Any) -> str:
    """Decode the first QR code in an image file path or a BGR/grey ``numpy`` array."""
    try:
        import cv2
    except ImportError as e:  # pragma: no cover - optional dependency
        raise DecodeError("opencv-python-headless is not installed") from e
    img = cv2.imread(str(image)) if isinstance(image, str | Path) else image
    if img is None:
        raise DecodeError(f"cannot read image {image!r}")
    text, points, _ = cv2.QRCodeDetector().detectAndDecode(img)
    if points is None or not text:
        raise DecodeError("no QR code found or it could not be decoded")
    return str(text)
