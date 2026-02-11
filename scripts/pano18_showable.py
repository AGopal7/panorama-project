#!/usr/bin/env python3

import sys, os, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

import cv2
import numpy as np
from src.cylindrical import cylindrical_project


def natural_key(p):
    b = os.path.basename(p)
    n = "".join(ch if ch.isdigit() else " " for ch in os.path.splitext(b)[0]).split()
    return int(n[-1]) if n else 10**9

def load_images(input_dir="data/raw"):
    paths = []
    for ext in ("*.jpg","*.JPG","*.jpeg","*.png","*.PNG"):
        paths += glob.glob(os.path.join(input_dir, ext))
    paths = sorted(list(set(paths)), key=natural_key)

    imgs, names = [], []
    for p in paths:
        im = cv2.imread(p)
        if im is None:
            continue
        imgs.append(im)
        names.append(os.path.basename(p))
    return imgs, names

def make_cyl(imgs, f=800, scale=0.5):
    cyls, masks = [], []
    for im in imgs:
        if scale != 1.0:
            im = cv2.resize(im, (int(im.shape[1]*scale), int(im.shape[0]*scale)), interpolation=cv2.INTER_AREA)
        warped, mask = cylindrical_project(im, f=f*scale)  # IMPORTANT: returns (img, mask)
        cyls.append(warped)
        masks.append(mask)
    return cyls, masks

def detect_and_match(imgA, maskA, imgB, maskB, use_sift=True, ratio=0.75):
    grayA = cv2.cvtColor(imgA, cv2.COLOR_BGR2GRAY)
    grayB = cv2.cvtColor(imgB, cv2.COLOR_BGR2GRAY)

    if use_sift and hasattr(cv2, "SIFT_create"):
        det = cv2.SIFT_create(nfeatures=4000)
        norm = cv2.NORM_L2
    else:
        det = cv2.ORB_create(nfeatures=7000)
        norm = cv2.NORM_HAMMING

    kpA, desA = det.detectAndCompute(grayA, maskA)
    kpB, desB = det.detectAndCompute(grayB, maskB)

    if desA is None or desB is None or len(kpA) < 8 or len(kpB) < 8:
        return None, 0

    bf = cv2.BFMatcher(norm, crossCheck=False)
    knn = bf.knnMatch(desA, desB, k=2)

    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)

    if len(good) < 15:
        return None, 0

    ptsA = np.float32([kpA[m.queryIdx].pt for m in good]).reshape(-1,1,2)
    ptsB = np.float32([kpB[m.trainIdx].pt for m in good]).reshape(-1,1,2)

    # On cylindrical images, motion is mostly translation -> affine is more stable than full homography
    M, inliers = cv2.estimateAffinePartial2D(ptsB, ptsA, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None or inliers is None:
        return None, 0
    inl = int(inliers.sum())
    H = np.eye(3, dtype=np.float64)
    H[:2, :] = M
    return H, inl

def compute_canvas(imgs, masks, Hs):
    corners_all = []
    for im, H in zip(imgs, Hs):
        h, w = im.shape[:2]
        c = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
        wc = cv2.perspectiveTransform(c, H)
        corners_all.append(wc)

    pts = np.vstack(corners_all).reshape(-1,2)
    min_xy = np.floor(pts.min(axis=0)).astype(int)
    max_xy = np.ceil(pts.max(axis=0)).astype(int)

    out_w = int(max_xy[0] - min_xy[0])
    out_h = int(max_xy[1] - min_xy[1])

    T = np.array([[1,0,-min_xy[0]],[0,1,-min_xy[1]],[0,0,1]], dtype=np.float64)
    return T, out_w, out_h

def blend_feather(imgs, masks, Hs, out_w, out_h, T):
    acc = np.zeros((out_h, out_w, 3), np.float32)
    wacc = np.zeros((out_h, out_w), np.float32)

    for im, m, H in zip(imgs, masks, Hs):
        M = T @ H
        warped = cv2.warpPerspective(im, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        wmask  = cv2.warpPerspective(m,  M, (out_w, out_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)

        binmask = (wmask > 0).astype(np.uint8)
        if binmask.sum() == 0:
            continue

        dist = cv2.distanceTransform(binmask, cv2.DIST_L2, 5)
        if dist.max() > 0:
            weight = dist / (dist.max() + 1e-6)
        else:
            weight = binmask.astype(np.float32)

        acc += warped.astype(np.float32) * weight[..., None]
        wacc += weight

    pano = np.zeros_like(acc, dtype=np.uint8)
    valid = wacc > 1e-6
    pano[valid] = np.clip(acc[valid] / wacc[valid, None], 0, 255).astype(np.uint8)
    return pano

def crop_to_content(pano):
    gray = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray > 0)
    if len(xs) == 0:
        return pano
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    return pano[y0:y1+1, x0:x1+1]

def main():
    imgs, names = load_images("data/raw")
    print("Loaded:", len(imgs), names)
    if len(imgs) < 2:
        raise SystemExit("Need >=2 images")

    # TUNE THESE 2 FIRST if needed:
    focal = 900          # try 700, 800, 900, 1000
    scale = 0.5          # keep 0.4-0.6 for speed

    cyls, masks = make_cyl(imgs, f=focal, scale=scale)

    n = len(cyls)
    Hs = [np.eye(3, dtype=np.float64)]
    min_inliers = 25
    ratio = 0.78

    for i in range(n-1):
        H, inl = detect_and_match(cyls[i], masks[i], cyls[i+1], masks[i+1], use_sift=True, ratio=ratio)
        print(f"pair {i}->{i+1}: inliers={inl}")
        if H is None or inl < min_inliers:
            print(f"⚠️ weak overlap between {names[i]} and {names[i+1]} (inliers={inl}). Trying ORB fallback...")
            H, inl = detect_and_match(cyls[i], masks[i], cyls[i+1], masks[i+1], use_sift=False, ratio=0.85)
            print(f"   fallback ORB inliers={inl}")

        if H is None or inl < min_inliers:
            print(f"❌ Still bad overlap at {names[i]} -> {names[i+1]}. Stop chain here.")
            break

        Hs.append(Hs[-1] @ np.linalg.inv(H))  # accumulate to first frame

    # keep only images that were actually chained
    k = len(Hs)
    cyls = cyls[:k]
    masks = masks[:k]
    names = names[:k]
    print("Using", k, "images in final chain:", names)

    T, out_w, out_h = compute_canvas(cyls, masks, Hs)

    # safety cap (prevents insane canvas sizes)
    maxW, maxH = 20000, 8000
    if out_w > maxW or out_h > maxH:
        s = min(maxW / out_w, maxH / out_h)
        print(f"Canvas too large: {out_w}x{out_h}. Reduce scale to {scale*s:.3f} and rerun.")
        raise SystemExit()

    pano = blend_feather(cyls, masks, Hs, out_w, out_h, T)
    pano = crop_to_content(pano)

    os.makedirs("results", exist_ok=True)
    out_path = "results/pano18_fixed_custom.jpg"
    cv2.imwrite(out_path, pano)
    print("✅ Saved:", out_path)

if __name__ == "__main__":
    main()
