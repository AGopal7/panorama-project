#!/usr/bin/env python3
import os, glob, sys
import cv2
import numpy as np

# make repo importable
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.cylindrical import cylindrical_project  # must return (warped, mask)

DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
OUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)

def natural_key(p):
    name = os.path.basename(p)
    root = os.path.splitext(name)[0]
    digits = "".join(ch if ch.isdigit() else " " for ch in root).split()
    idx = int(digits[-1]) if digits else 10**9
    return (idx, name.lower())

def load_images():
    paths = sorted(glob.glob(os.path.join(DATA_DIR, "*.jpg")), key=natural_key)
    imgs, names = [], []
    for p in paths:
        im = cv2.imread(p)
        if im is None:
            continue
        imgs.append(im)
        names.append(os.path.basename(p))
    return imgs, names

def detect_and_match(imgA, maskA, imgB, maskB, ratio=0.75):
    grayA = cv2.cvtColor(imgA, cv2.COLOR_BGR2GRAY)
    grayB = cv2.cvtColor(imgB, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=5000)
    kpA, desA = sift.detectAndCompute(grayA, maskA)
    kpB, desB = sift.detectAndCompute(grayB, maskB)

    if desA is None or desB is None or len(kpA) < 10 or len(kpB) < 10:
        return None, 0, 0

    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(desA, desB, k=2)

    good = []
    for m, n in knn:
        if m.distance < ratio * n.distance:
            good.append(m)

    if len(good) < 25:
        return None, len(good), 0

    ptsA = np.float32([kpA[m.queryIdx].pt for m in good]).reshape(-1, 2)
    ptsB = np.float32([kpB[m.trainIdx].pt for m in good]).reshape(-1, 2)

    # estimate TRANSLATION via RANSAC on point differences
    diffs = ptsA - ptsB
    dx = diffs[:, 0]
    dy = diffs[:, 1]

    # robust median + inlier count
    mdx, mdy = np.median(dx), np.median(dy)
    err = np.sqrt((dx - mdx) ** 2 + (dy - mdy) ** 2)
    inliers = int(np.sum(err < 5.0))

    if inliers < 40:
        return None, len(good), inliers

    return (float(mdx), float(mdy)), len(good), inliers

def feather_weight(mask_u8):
    # mask is 0/255
    binary = (mask_u8 > 0).astype(np.uint8)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    if dist.max() > 0:
        w = dist / (dist.max() + 1e-6)
    else:
        w = binary.astype(np.float32)
    return w.astype(np.float32)

def crop_to_content(pano):
    gray = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray > 0)
    if len(xs) == 0:
        return pano
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    return pano[y0:y1+1, x0:x1+1]

def main():
    imgs, names = load_images()
    print("Loaded:", len(imgs), names, flush=True)
    if len(imgs) < 2:
        raise SystemExit("Need >=2 images.")

    # Cylindrical projection (must return warped, mask)
    f = 700.0  # tweak 500-1000 if needed
    cyl, masks = [], []
    for im in imgs:
        wim, m = cylindrical_project(im, f=f)
        cyl.append(wim)
        masks.append(m)

    print("Cylindrical projection done.", flush=True)

    # Accumulate translations
    offsets = [(0.0, 0.0)]  # (x,y) for each image in panorama coords
    for i in range(len(cyl) - 1):
        shift, good, inl = detect_and_match(cyl[i], masks[i], cyl[i+1], masks[i+1])
        print(f"pair {names[i]} -> {names[i+1]} good={good} inliers={inl}", flush=True)

        if shift is None:
            print(f"⚠️ Skipping {names[i+1]} (bad overlap)", flush=True)
            offsets.append(offsets[-1])  # keep same; you can also break
            continue

        dx, dy = shift
        prevx, prevy = offsets[-1]
        offsets.append((prevx + dx, prevy + dy))

    # Compute canvas bounds
    hs = [im.shape[0] for im in cyl]
    ws = [im.shape[1] for im in cyl]

    xs = [o[0] for o in offsets]
    ys = [o[1] for o in offsets]

    min_x = int(np.floor(min(xs)))
    min_y = int(np.floor(min(ys)))
    max_x = int(np.ceil(max(xs[i] + ws[i] for i in range(len(cyl)))))
    max_y = int(np.ceil(max(ys[i] + hs[i] for i in range(len(cyl)))))

    out_w = max_x - min_x
    out_h = max_y - min_y

    print("Canvas:", out_w, out_h, flush=True)

    acc = np.zeros((out_h, out_w, 3), np.float32)
    wacc = np.zeros((out_h, out_w), np.float32)

    for i, (im, m) in enumerate(zip(cyl, masks)):
        ox = int(round(offsets[i][0] - min_x))
        oy = int(round(offsets[i][1] - min_y))

        h, w = im.shape[:2]
        x0, y0 = ox, oy
        x1, y1 = ox + w, oy + h

        if x1 <= 0 or y1 <= 0 or x0 >= out_w or y0 >= out_h:
            continue

        # clip
        X0, Y0 = max(0, x0), max(0, y0)
        X1, Y1 = min(out_w, x1), min(out_h, y1)

        im_crop = im[(Y0 - y0):(Y1 - y0), (X0 - x0):(X1 - x0)]
        m_crop = m[(Y0 - y0):(Y1 - y0), (X0 - x0):(X1 - x0)]

        wgt = feather_weight(m_crop)
        acc[Y0:Y1, X0:X1] += im_crop.astype(np.float32) * wgt[..., None]
        wacc[Y0:Y1, X0:X1] += wgt

    pano = np.zeros_like(acc, dtype=np.uint8)
    valid = wacc > 1e-6
    pano[valid] = np.clip(acc[valid] / wacc[valid, None], 0, 255).astype(np.uint8)

    pano = crop_to_content(pano)

    out_path = os.path.join(OUT_DIR, "final_panorama_translation.jpg")
    cv2.imwrite(out_path, pano)
    print("✅ Saved:", out_path, flush=True)

if __name__ == "__main__":
    main()
