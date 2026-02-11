#!/usr/bin/env python3
"""Robust 360 panorama stitching (OpenCV + custom fallback).

Outputs:
- results/panorama_opencv.jpg (best-effort OpenCV stitcher)
- results/panorama_custom.jpg (robust cylindrical custom stitch)
- results/debug/* (ordering, cylindrical warps, pair matches, warped layers, graph)
"""

from __future__ import annotations

import argparse
import glob
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.cylindrical import cylindrical_project

INPUT_DIR = os.path.join("data", "raw")
RESULTS_DIR = "results"
DEBUG_DIR = os.path.join(RESULTS_DIR, "debug")


@dataclass
class EdgeInfo:
    i: int
    j: int
    inliers: int
    good: int
    dx: float
    dy: float


@dataclass
class PairShift:
    ok: bool
    dx: float
    dy: float
    inliers: int
    good: int
    vis: Optional[np.ndarray] = None


def natural_key(path: str) -> Tuple[int, str]:
    base = os.path.basename(path)
    stem, _ = os.path.splitext(base)
    nums = "".join(ch if ch.isdigit() else " " for ch in stem).split()
    idx = int(nums[-1]) if nums else 10**9
    return idx, base.lower()


def ensure_dirs() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(DEBUG_DIR, exist_ok=True)


def clear_debug() -> None:
    for p in glob.glob(os.path.join(DEBUG_DIR, "*")):
        if os.path.isfile(p):
            os.remove(p)


def load_images(input_dir: str) -> Tuple[List[np.ndarray], List[str]]:
    pats = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    files: List[str] = []
    for pat in pats:
        files.extend(glob.glob(os.path.join(input_dir, pat)))
    files = sorted(set(files), key=natural_key)

    imgs: List[np.ndarray] = []
    names: List[str] = []
    for f in files:
        im = cv2.imread(f, cv2.IMREAD_COLOR)
        if im is not None:
            imgs.append(im)
            names.append(os.path.basename(f))
    return imgs, names


def resize_keep(img: np.ndarray, max_side: int) -> Tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img, 1.0
    s = max_side / float(m)
    out = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return out, s


def create_detector(prefer_sift: bool = True):
    if prefer_sift and hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(nfeatures=7000), cv2.NORM_L2, "SIFT"
    return cv2.ORB_create(nfeatures=9000), cv2.NORM_HAMMING, "ORB"


def knn_ratio(desc_a, desc_b, norm_type: int, ratio: float = 0.75) -> List[cv2.DMatch]:
    if desc_a is None or desc_b is None:
        return []
    bf = cv2.BFMatcher(norm_type, crossCheck=False)
    raw = bf.knnMatch(desc_a, desc_b, k=2)
    good: List[cv2.DMatch] = []
    for pair in raw:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)
    return good


def estimate_shift_from_matches(
    kp_a,
    kp_b,
    matches: Sequence[cv2.DMatch],
    ransac_thresh: float = 4.0,
    min_inliers: int = 25,
) -> PairShift:
    if len(matches) < 10:
        return PairShift(False, 0.0, 0.0, 0, len(matches), None)

    pts_a = np.float32([kp_a[m.queryIdx].pt for m in matches])
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in matches])

    # Estimate H for robust inlier mask; use inliers only for translation estimate.
    H, inlier_mask = cv2.findHomography(pts_b, pts_a, cv2.RANSAC, ransac_thresh)
    if H is None or inlier_mask is None:
        return PairShift(False, 0.0, 0.0, 0, len(matches), None)

    inlier_mask = inlier_mask.ravel().astype(bool)
    inliers = int(inlier_mask.sum())
    if inliers < min_inliers:
        return PairShift(False, 0.0, 0.0, inliers, len(matches), None)

    disp = pts_a[inlier_mask] - pts_b[inlier_mask]  # p_b - p_a ~= disp
    d = np.median(disp, axis=0)
    return PairShift(True, float(d[0]), float(d[1]), inliers, len(matches), None)


def draw_matches(
    img_a: np.ndarray,
    img_b: np.ndarray,
    kp_a,
    kp_b,
    matches: Sequence[cv2.DMatch],
    out_path: str,
) -> None:
    if len(matches) == 0 or kp_a is None or kp_b is None:
        h = max(img_a.shape[0], img_b.shape[0])
        wa = int(round(img_a.shape[1] * h / img_a.shape[0]))
        wb = int(round(img_b.shape[1] * h / img_b.shape[0]))
        vis = np.hstack([cv2.resize(img_a, (wa, h)), cv2.resize(img_b, (wb, h))])
        cv2.imwrite(out_path, vis)
        return
    vis = cv2.drawMatches(
        img_a,
        kp_a,
        img_b,
        kp_b,
        list(matches[:220]),
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(255, 0, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    cv2.imwrite(out_path, vis)


def auto_focal(images: List[np.ndarray], detector, norm_type: int) -> float:
    w = images[0].shape[1]
    candidates = [0.6 * w, 0.75 * w, 0.9 * w, 1.05 * w, 1.25 * w]

    best_f = candidates[2]
    best_score = -1.0

    for f in candidates:
        cyl_small: List[np.ndarray] = []
        for im in images:
            c, _ = cylindrical_project(im, f)
            c, _ = resize_keep(c, 1200)
            cyl_small.append(c)

        total = 0.0
        ok_pairs = 0
        for i in range(1, len(cyl_small)):
            a, b = cyl_small[i - 1], cyl_small[i]
            ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
            gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
            kp_a, des_a = detector.detectAndCompute(ga, None)
            kp_b, des_b = detector.detectAndCompute(gb, None)
            good = knn_ratio(des_a, des_b, norm_type, ratio=0.75)
            shift = estimate_shift_from_matches(kp_a, kp_b, good, ransac_thresh=4.0, min_inliers=18)
            if shift.ok:
                ok_pairs += 1
                total += shift.inliers

        score = total + 40.0 * ok_pairs
        if score > best_score:
            best_score = score
            best_f = f

    return float(best_f)


def compute_pair_graph(
    cyl_images: List[np.ndarray],
    detector,
    norm_type: int,
    min_inliers_edge: int = 18,
    ratio: float = 0.75,
) -> Tuple[List[EdgeInfo], np.ndarray]:
    n = len(cyl_images)
    edge_scores = np.zeros((n, n), dtype=np.float64)
    edges: List[EdgeInfo] = []

    small = []
    gray = []
    kps = []
    dess = []
    scales = []
    for im in cyl_images:
        s_im, sc = resize_keep(im, 1200)
        g = cv2.cvtColor(s_im, cv2.COLOR_BGR2GRAY)
        kp, des = detector.detectAndCompute(g, None)
        small.append(s_im)
        gray.append(g)
        kps.append(kp)
        dess.append(des)
        scales.append(sc)

    for i in range(n):
        for j in range(i + 1, n):
            good = knn_ratio(dess[i], dess[j], norm_type, ratio=ratio)
            shift = estimate_shift_from_matches(kps[i], kps[j], good, ransac_thresh=4.0, min_inliers=min_inliers_edge)
            if not shift.ok:
                continue
            s = scales[i] if scales[i] > 1e-9 else 1.0
            dx = shift.dx / s
            dy = shift.dy / s
            score = float(shift.inliers)
            edge_scores[i, j] = score
            edge_scores[j, i] = score
            edges.append(EdgeInfo(i=i, j=j, inliers=shift.inliers, good=shift.good, dx=dx, dy=dy))

    return edges, edge_scores


def order_by_spectral(edge_scores: np.ndarray, names: List[str]) -> List[int]:
    n = edge_scores.shape[0]
    natural = list(range(n))

    if n <= 2:
        return natural

    # Keep top neighbors per node to reduce noise.
    W = np.zeros_like(edge_scores)
    for i in range(n):
        nbrs = np.argsort(edge_scores[i])[::-1]
        kept = 0
        for j in nbrs:
            if i == j or edge_scores[i, j] <= 0:
                continue
            W[i, j] = edge_scores[i, j]
            kept += 1
            if kept >= 4:
                break
    W = np.maximum(W, W.T)

    if np.count_nonzero(W) < 2 * (n - 1):
        return natural

    D = np.diag(W.sum(axis=1))
    L = D - W

    try:
        vals, vecs = np.linalg.eigh(L)
        idx = np.argsort(vals)
        if len(idx) < 2:
            return natural
        fiedler = vecs[:, idx[1]]
        order = np.argsort(fiedler).tolist()
    except np.linalg.LinAlgError:
        return natural

    # Prefer orientation closer to natural order when both are plausible.
    rev = list(reversed(order))
    nat_pos = {k: i for i, k in enumerate(natural)}

    def orientation_cost(seq: List[int]) -> float:
        c = 0.0
        for p, node in enumerate(seq):
            c += abs(p - nat_pos[node])
        return c

    if orientation_cost(rev) < orientation_cost(order):
        order = rev

    return order


def order_score(order: List[int], score_mat: np.ndarray) -> float:
    if len(order) < 2:
        return 0.0
    s = 0.0
    for i in range(1, len(order)):
        s += float(score_mat[order[i - 1], order[i]])
    # Soft loop term for 360 captures.
    s += 0.3 * float(score_mat[order[-1], order[0]])
    return s


def save_graph(edges: List[EdgeInfo], names: List[str]) -> None:
    p = os.path.join(DEBUG_DIR, "graph.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write("Pairwise graph edges (i, j, inliers, good, dx, dy)\n")
        for e in sorted(edges, key=lambda x: (-x.inliers, x.i, x.j)):
            f.write(
                f"{e.i}:{names[e.i]} <-> {e.j}:{names[e.j]} | "
                f"inliers={e.inliers} good={e.good} dx={e.dx:.2f} dy={e.dy:.2f}\n"
            )


def save_order(order: List[int], names: List[str]) -> None:
    p = os.path.join(DEBUG_DIR, "ordering.txt")
    with open(p, "w", encoding="utf-8") as f:
        for rank, idx in enumerate(order, start=1):
            f.write(f"{rank:02d}: {idx:02d}  {names[idx]}\n")


def robust_pair_shift(
    img_a: np.ndarray,
    img_b: np.ndarray,
    detector,
    norm_type: int,
    ratio: float = 0.75,
    min_inliers: int = 25,
) -> PairShift:
    a_small, s_a = resize_keep(img_a, 1700)
    b_small, _ = resize_keep(img_b, 1700)

    # Match only likely overlap strips to avoid accidental global matches.
    ha, wa = a_small.shape[:2]
    hb, wb = b_small.shape[:2]
    strip = 0.62
    xa0 = int(round(wa * (1.0 - strip)))
    xb1 = int(round(wb * strip))
    a_roi = a_small[:, xa0:wa]
    b_roi = b_small[:, 0:xb1]

    ga = cv2.cvtColor(a_roi, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b_roi, cv2.COLOR_BGR2GRAY)
    kp_a, des_a = detector.detectAndCompute(ga, None)
    kp_b, des_b = detector.detectAndCompute(gb, None)
    good = knn_ratio(des_a, des_b, norm_type, ratio=ratio)

    if kp_a is None or kp_b is None or len(good) < 10:
        out = PairShift(False, 0.0, 0.0, 0, len(good), None)
    else:
        pts_a = np.float32([[kp_a[m.queryIdx].pt[0] + xa0, kp_a[m.queryIdx].pt[1]] for m in good])
        pts_b = np.float32([[kp_b[m.trainIdx].pt[0], kp_b[m.trainIdx].pt[1]] for m in good])

        H, inlier_mask = cv2.findHomography(pts_b, pts_a, cv2.RANSAC, 3.5)
        if H is None or inlier_mask is None:
            out = PairShift(False, 0.0, 0.0, 0, len(good), None)
        else:
            inlier_mask = inlier_mask.ravel().astype(bool)
            inliers = int(inlier_mask.sum())
            if inliers < min_inliers:
                out = PairShift(False, 0.0, 0.0, inliers, len(good), None)
            else:
                disp = pts_a[inlier_mask] - pts_b[inlier_mask]
                d = np.median(disp, axis=0)
                out = PairShift(True, float(d[0]), float(d[1]), inliers, len(good), None)

    if out.ok:
        s = s_a if s_a > 1e-9 else 1.0
        out.dx /= s
        out.dy /= s

    vis = cv2.drawMatches(
        a_roi,
        kp_a,
        b_roi,
        kp_b,
        list(good[:220]),
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(255, 0, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    ) if kp_a is not None and kp_b is not None and len(good) > 0 else np.hstack([a_roi, b_roi])
    out.vis = vis
    return out


def accumulate_positions(dxdy: List[Tuple[float, float]]) -> np.ndarray:
    n = len(dxdy) + 1
    pos = np.zeros((n, 2), dtype=np.float64)
    for i, (dx, dy) in enumerate(dxdy, start=1):
        pos[i, 0] = pos[i - 1, 0] + dx
        pos[i, 1] = pos[i - 1, 1] + dy
    return pos


def remove_vertical_drift(positions: np.ndarray) -> np.ndarray:
    n = len(positions)
    if n < 3:
        return positions
    xs = np.arange(n, dtype=np.float64)
    ys = positions[:, 1].copy()
    A = np.vstack([xs, np.ones_like(xs)]).T
    m, c = np.linalg.lstsq(A, ys, rcond=None)[0]
    positions[:, 1] -= (m * xs + c)
    positions[:, 1] += ys[0]
    return positions


def compute_canvas(ordered_imgs: List[np.ndarray], positions: np.ndarray) -> Tuple[int, int, float, float]:
    corners = []
    for i, im in enumerate(ordered_imgs):
        h, w = im.shape[:2]
        x, y = positions[i]
        pts = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)
        corners.append(pts)
    all_pts = np.vstack(corners)
    min_xy = np.floor(all_pts.min(axis=0)).astype(np.int64)
    max_xy = np.ceil(all_pts.max(axis=0)).astype(np.int64)
    out_w = int(max_xy[0] - min_xy[0])
    out_h = int(max_xy[1] - min_xy[1])
    return out_w, out_h, -float(min_xy[0]), -float(min_xy[1])


def feather_blend(
    ordered_imgs: List[np.ndarray],
    ordered_masks: List[np.ndarray],
    positions: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    out_w, out_h, sx, sy = compute_canvas(ordered_imgs, positions)

    # Max-weight compositing avoids double-exposure ghosting from minor misalignments.
    best_w = np.zeros((out_h, out_w), dtype=np.float32)
    pano = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    union_mask = np.zeros((out_h, out_w), dtype=np.uint8)

    for i, (im, msk) in enumerate(zip(ordered_imgs, ordered_masks)):
        x, y = positions[i]
        M = np.array([[1.0, 0.0, x + sx], [0.0, 1.0, y + sy]], dtype=np.float32)

        warped = cv2.warpAffine(im, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        wmask = cv2.warpAffine(msk, M, (out_w, out_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)

        valid = (wmask > 0).astype(np.uint8)
        if valid.sum() == 0:
            continue

        dist = cv2.distanceTransform(valid, cv2.DIST_L2, 5)
        if dist.max() > 0:
            wt = dist / (dist.max() + 1e-6)
        else:
            wt = valid.astype(np.float32)
        # Harder weighting reduces ghosting from slight misalignment.
        wt = np.power(wt, 2.5) * valid.astype(np.float32)

        union_mask = np.maximum(union_mask, valid * 255)
        take = (wt > best_w) & (valid > 0)
        pano[take] = warped[take]
        best_w[take] = wt[take]

        cv2.imwrite(os.path.join(DEBUG_DIR, f"warped_{i:02d}.jpg"), warped)
    return pano, union_mask


def content_crop(pano: np.ndarray, mask: np.ndarray) -> np.ndarray:
    nz = cv2.findNonZero(mask)
    if nz is None:
        return pano

    x, y, w, h = cv2.boundingRect(nz)
    pano = pano[y : y + h, x : x + w]
    mask = mask[y : y + h, x : x + w]

    # Extra top/bottom crop to remove cylindrical black waves.
    row_cov = (mask > 0).mean(axis=1)
    valid_rows = np.where(row_cov > 0.14)[0]
    if len(valid_rows) > 10:
        y0 = int(valid_rows[0])
        y1 = int(valid_rows[-1] + 1)
        pano = pano[y0:y1, :]
        mask = mask[y0:y1, :]

    col_cov = (mask > 0).mean(axis=0)
    valid_cols = np.where(col_cov > 0.02)[0]
    if len(valid_cols) > 10:
        x0 = int(valid_cols[0])
        x1 = int(valid_cols[-1] + 1)
        pano = pano[:, x0:x1]

    return pano


def run_opencv_stitcher(images: List[np.ndarray]) -> bool:
    st = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    status, pano = st.stitch(images)
    if status == cv2.Stitcher_OK and pano is not None:
        out = os.path.join(RESULTS_DIR, "panorama_opencv.jpg")
        cv2.imwrite(out, pano)
        print(f"Saved: {out}")
        return True
    print(f"OpenCV Stitcher failed (status={status})")
    return False


def run_custom(images: List[np.ndarray], names: List[str], focal: Optional[float], use_sift: bool) -> bool:
    detector, norm_type, det_name = create_detector(prefer_sift=use_sift)
    print(f"Using detector: {det_name}")

    if focal is None or focal <= 0:
        focal = auto_focal(images, detector, norm_type)
    print(f"Using focal: {focal:.1f}")

    print("Cylindrical projection...")
    cyl_images: List[np.ndarray] = []
    cyl_masks: List[np.ndarray] = []
    for i, im in enumerate(images):
        c, m = cylindrical_project(im, focal)
        cyl_images.append(c)
        cyl_masks.append(m)
        cv2.imwrite(os.path.join(DEBUG_DIR, f"cyl_{i:02d}.jpg"), c)

    print("Building match graph...")
    edges, score_mat = compute_pair_graph(cyl_images, detector, norm_type, min_inliers_edge=18, ratio=0.75)
    save_graph(edges, names)

    spectral = order_by_spectral(score_mat, names)
    natural = list(range(len(images)))
    candidates = [spectral, list(reversed(spectral)), natural, list(reversed(natural))]
    scored = [(order_score(c, score_mat), c) for c in candidates if len(set(c)) == len(images)]
    if scored:
        scored.sort(key=lambda t: t[0], reverse=True)
        order = scored[0][1]
    else:
        order = natural

    save_order(order, names)
    print("Chosen order:", [names[i] for i in order])

    ordered_imgs = [cyl_images[i] for i in order]
    ordered_masks = [cyl_masks[i] for i in order]
    ordered_names = [names[i] for i in order]

    print("Estimating adjacent transforms...")
    pair_dxdy: List[Tuple[float, float]] = []
    dx_success: List[float] = []
    dy_success: List[float] = []
    w_ref = float(ordered_imgs[0].shape[1])

    for k in range(1, len(ordered_imgs)):
        a = ordered_imgs[k - 1]
        b = ordered_imgs[k]
        shift = robust_pair_shift(a, b, detector, norm_type, ratio=0.75, min_inliers=25)

        dbg = shift.vis if shift.vis is not None else np.hstack([a, b])
        cv2.imwrite(os.path.join(DEBUG_DIR, f"matches_{k-1:02d}_{k:02d}.jpg"), dbg)

        if shift.ok:
            dx, dy = shift.dx, shift.dy
            # Guard against impossible jumps.
            if abs(dx) < 0.02 * w_ref or abs(dx) > 0.92 * w_ref:
                shift.ok = False

        if shift.ok:
            pair_dxdy.append((shift.dx, shift.dy))
            dx_success.append(shift.dx)
            dy_success.append(shift.dy)
        else:
            # Fallback: use median translation from valid neighbors.
            med_dx = float(np.median(dx_success)) if dx_success else -0.20 * w_ref
            med_dy = float(np.median(dy_success)) if dy_success else 0.0
            pair_dxdy.append((med_dx, med_dy))

    # Save loop-close debug only (do not force global averaging; it caused ghosting).
    if len(ordered_imgs) >= 4:
        close = robust_pair_shift(ordered_imgs[-1], ordered_imgs[0], detector, norm_type, ratio=0.75, min_inliers=18)
        cv2.imwrite(
            os.path.join(DEBUG_DIR, f"matches_{len(ordered_imgs)-1:02d}_00.jpg"),
            close.vis if close.vis is not None else np.hstack([ordered_imgs[-1], ordered_imgs[0]]),
        )

    positions = accumulate_positions(pair_dxdy)
    positions = remove_vertical_drift(positions)

    out_w, out_h, _, _ = compute_canvas(ordered_imgs, positions)
    if out_w > 20000 or out_h > 8000:
        scale = min(20000.0 / max(1, out_w), 8000.0 / max(1, out_h))
        scale = max(0.25, min(1.0, scale))
        print(f"Canvas too large ({out_w}x{out_h}), downscaling to {scale:.2f}.")
        ordered_imgs = [cv2.resize(im, (int(round(im.shape[1] * scale)), int(round(im.shape[0] * scale))), interpolation=cv2.INTER_AREA) for im in ordered_imgs]
        ordered_masks = [cv2.resize(msk, (int(round(msk.shape[1] * scale)), int(round(msk.shape[0] * scale))), interpolation=cv2.INTER_NEAREST) for msk in ordered_masks]
        positions *= scale

    print("Warping + blending...")
    pano, pano_mask = feather_blend(ordered_imgs, ordered_masks, positions)

    print("Cropping...")
    pano = content_crop(pano, pano_mask)

    out = os.path.join(RESULTS_DIR, "panorama_custom.jpg")
    ok = cv2.imwrite(out, pano)
    if ok:
        print(f"Saved: {out}")
    return bool(ok)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Robust 360 panorama stitching")
    ap.add_argument("--input_dir", default=INPUT_DIR, help="Input directory with images")
    ap.add_argument("--focal", type=float, default=0.0, help="Cylindrical focal px (<=0: auto)")
    ap.add_argument("--use_sift", type=int, default=1, choices=[0, 1], help="Prefer SIFT if available")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()
    clear_debug()

    images, names = load_images(args.input_dir)
    if len(images) < 2:
        raise RuntimeError(f"Need >=2 images in {args.input_dir}")

    print(f"Loaded {len(images)} images")
    print("Running OpenCV Stitcher...")
    run_opencv_stitcher(images)

    print("Running custom pipeline...")
    ok = run_custom(images, names, focal=args.focal, use_sift=bool(args.use_sift))
    if not ok:
        raise RuntimeError("Custom stitching failed.")


if __name__ == "__main__":
    main()
