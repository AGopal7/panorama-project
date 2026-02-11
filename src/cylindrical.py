import cv2
import numpy as np


def cylindrical_project(img: np.ndarray, f: float):
    """
    Project an image to cylindrical coordinates using inverse mapping.

    Args:
        img: BGR image (H, W, 3).
        f: Focal length in pixels.

    Returns:
        warped_img: Cylindrically projected image.
        mask: uint8 validity mask (255 where mapping is valid, else 0).
    """
    if f <= 1.0:
        raise ValueError("f must be > 1.0")

    h, w = img.shape[:2]
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5

    ys, xs = np.indices((h, w), dtype=np.float32)

    x_c = xs - cx
    y_c = ys - cy

    theta = x_c / float(f)
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)

    src_x = f * sin_t / cos_t + cx
    src_y = f * (y_c / float(f)) / cos_t + cy

    map_x = src_x.astype(np.float32)
    map_y = src_y.astype(np.float32)

    warped = cv2.remap(
        img,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    valid = (
        (cos_t > 0.15)
        & (src_x >= 0)
        & (src_x < (w - 1))
        & (src_y >= 0)
        & (src_y < (h - 1))
    )

    mask = (valid.astype(np.uint8) * 255)
    return warped, mask
