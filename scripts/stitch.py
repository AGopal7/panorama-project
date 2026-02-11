import os, glob, sys
import cv2
import numpy as np

# ---------- Paths ----------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR  = os.path.join(ROOT_DIR, "src")
sys.path.append(SRC_DIR)

from cylindrical import cylindrical_project

RAW_DIR = os.path.join(ROOT_DIR, "data", "raw")
OUT_DIR = os.path.join(ROOT_DIR, "results")
DBG_DIR = os.path.join(OUT_DIR, "debug")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DBG_DIR, exist_ok=True)

# ---------- Detector + matching ----------
def get_detector():
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(nfeatures=5000), "SIFT"
    return cv2.ORB_create(nfeatures=8000), "ORB"

def match_features(descA, descB, method):
    if descA is None or descB is None:
        return []
    if method == "SIFT":
        matcher = cv2.BFMatcher(cv2.NORM_L2)
    else:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn = matcher.knnMatch(descA, descB, k=2)
    good = []
    for m, n in knn:
        if m.distance < 0.75 * n.distance:
            good.append(m)
    return good

def resize_keep(img, max_w=1400):
    h, w = img.shape[:2]
    if w <= max_w:
        return img, 1.0
    s = max_w / float(w)
    out = cv2.resize(img, (max_w, int(h*s)), interpolation=cv2.INTER_AREA)
    return out, s

# ---------- Robust translation from matches ----------
def estimate_translation_ransac(kpA, kpB, matches, thresh=6.0, min_inliers=40):
    if len(matches) < 20:
        return None, 0

    ptsA = np.float32([kpA[m.queryIdx].pt for m in matches])
    ptsB = np.float32([kpB[m.trainIdx].pt for m in matches])

    disp = ptsA - ptsB
    d0 = np.median(disp, axis=0)
    resid = np.linalg.norm(disp - d0[None, :], axis=1)
    inl = resid < thresh
    inliers = int(inl.sum())

    if inliers < min_inliers:
        return None, inliers

    d = np.median(disp[inl], axis=0)
    H = np.array([[1.0, 0.0, float(d[0])],
                  [0.0, 1.0, float(d[1])],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    return H, inliers

# ---------- Feather blend (safe) ----------
def feather_blend(base, base_mask, img, img_mask):
    base_on = (base_mask > 0)
    img_on  = (img_mask > 0)

    only_img = img_on & (~base_on)
    overlap  = img_on & base_on

    base[only_img] = img[only_img]
    base_mask[only_img] = 255

    if not np.any(overlap):
        base_mask[img_on] = 255
        return base, base_mask

    base_dt = cv2.distanceTransform(base_on.astype(np.uint8), cv2.DIST_L2, 3)
    img_dt  = cv2.distanceTransform(img_on.astype(np.uint8),  cv2.DIST_L2, 3)

    w = img_dt / (img_dt + base_dt + 1e-6)          # (H,W)
    w3 = np.repeat(w[:, :, None], 3, axis=2).astype(np.float32)
    ov3 = np.repeat(overlap[:, :, None], 3, axis=2)

    base_f = base.astype(np.float32)
    img_f  = img.astype(np.float32)
    base_f[ov3] = base_f[ov3] * (1.0 - w3[ov3]) + img_f[ov3] * w3[ov3]

    base = np.clip(base_f, 0, 255).astype(np.uint8)
    base_mask[img_on] = 255
    return base, base_mask

# ---------- Core panorama ----------
def stitch_translation_cyl(imgs, f_ratio=1.15, min_inliers=40):
    detector, method = get_detector()

    # 1) Cylindrical warp
    f = imgs[0].shape[1] * f_ratio
    cyl, cyl_masks = [], []
    for i, im in enumerate(imgs):
        w, m = cylindrical_project(im, f)
        cyl.append(w)
        cyl_masks.append(m)
        cv2.imwrite(os.path.join(DBG_DIR, f"cyl_{i:02d}.jpg"), w)

    # 2) Features on resized cylindrical images with a “middle band” mask
    feats = []
    for i, im in enumerate(cyl):
        small, s = resize_keep(im, 1400)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        h, w = gray.shape[:2]
        feat_mask = np.zeros((h, w), dtype=np.uint8)
        # ignore ceiling + very near foreground
        feat_mask[int(0.22*h):int(0.88*h), :] = 255

        kp, desc = detector.detectAndCompute(gray, feat_mask)
        feats.append((kp, desc, s, small))

    # 3) Pairwise translations (adjacent). If a pair is bad, we SKIP that image.
    keep = [0]
    H_step = []  # transforms from current -> previous in FULL cyl coords
    for i in range(1, len(cyl)):
        kpA, descA, sA, smallA = feats[i-1]
        kpB, descB, sB, smallB = feats[i]

        matches = match_features(descA, descB, method)
        matches = sorted(matches, key=lambda m: m.distance)[:900]

        H_small, inliers = estimate_translation_ransac(kpA, kpB, matches, thresh=6.0, min_inliers=min_inliers)

        # debug match image
        if matches:
            dbg = cv2.drawMatches(smallA, kpA, smallB, kpB, matches[:80], None,
                                  flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            cv2.imwrite(os.path.join(DBG_DIR, f"matches_{i-1:02d}_{i:02d}_inl{inliers}.jpg"), dbg)

        if H_small is None:
            # skip this image (it breaks the chain)
            print(f"⚠️ Skipping image {i} (bad overlap). Inliers={inliers}")
            continue

        # scale H from small->full:
        # H_full = S_prev^-1 * H_small * S_curr
        S_prev = np.array([[sA, 0, 0],[0, sA, 0],[0, 0, 1]], dtype=np.float64)
        S_curr = np.array([[sB, 0, 0],[0, sB, 0],[0, 0, 1]], dtype=np.float64)
        H_full = np.linalg.inv(S_prev) @ H_small @ S_curr

        keep.append(i)
        H_step.append(H_full)

        print(f"OK pair {i-1}->{i}: inliers={inliers}")

    cyl = [cyl[i] for i in keep]
    cyl_masks = [cyl_masks[i] for i in keep]

    if len(cyl) < 2:
        raise RuntimeError("Not enough overlapping images after skipping bad ones.")

    # 4) Accumulate transforms to first image
    H_to_0 = [np.eye(3, dtype=np.float64)]
    for k in range(1, len(cyl)):
        # step transform maps current -> previous
        H_to_0.append(H_to_0[-1] @ H_step[k-1])

    # 5) Straighten vertical drift (fit line to y positions)
    xs = np.array([H[0,2] for H in H_to_0], dtype=np.float64)
    ys = np.array([H[1,2] for H in H_to_0], dtype=np.float64)
    if len(xs) >= 2:
        a, b = np.polyfit(xs, ys, 1)  # y ≈ a*x + b
        ys_corr = ys - (a*xs + b)
        for i in range(len(H_to_0)):
            H_to_0[i] = H_to_0[i].copy()
            H_to_0[i][1,2] = ys_corr[i]

    # 6) Canvas bounds
    corners = []
    for i, im in enumerate(cyl):
        h, w = im.shape[:2]
        pts = np.array([[0,0],[w,0],[w,h],[0,h]], dtype=np.float64)
        pts_h = np.hstack([pts, np.ones((4,1))])
        proj = (H_to_0[i] @ pts_h.T).T
        proj = proj[:, :2] / proj[:, 2:3]
        corners.append(proj)

    all_pts = np.vstack(corners)
    min_xy = np.floor(all_pts.min(axis=0)).astype(int)
    max_xy = np.ceil(all_pts.max(axis=0)).astype(int)

    tx, ty = -min_xy[0], -min_xy[1]
    T = np.array([[1,0,tx],[0,1,ty],[0,0,1]], dtype=np.float64)

    out_w = int(max_xy[0] - min_xy[0])
    out_h = int(max_xy[1] - min_xy[1])

    pano = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    pano_mask = np.zeros((out_h, out_w), dtype=np.uint8)

    # 7) Warp + blend (with mask cleanup + erosion)
    kernel = np.ones((7,7), np.uint8)

    for i, im in enumerate(cyl):
        H = T @ H_to_0[i]
        warped = cv2.warpPerspective(im, H, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        warped_mask = cv2.warpPerspective(cyl_masks[i], H, (out_w, out_h), flags=cv2.INTER_NEAREST)

        # remove near-black junk (important!)
        g = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        nonblack = (g > 8)
        warped_mask = ((warped_mask > 0) & nonblack).astype(np.uint8) * 255

        # erode to avoid seam edge artifacts
        warped_mask = cv2.erode(warped_mask, kernel, iterations=1)

        if pano_mask.max() == 0:
            pano[:] = warped
            pano_mask[:] = warped_mask
        else:
            pano, pano_mask = feather_blend(pano, pano_mask, warped, warped_mask)

        cv2.imwrite(os.path.join(DBG_DIR, f"warp_{i:02d}.jpg"), warped)

    # 8) Crop to mask bbox
    ys, xs = np.where(pano_mask > 0)
    if len(xs) and len(ys):
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        pano = pano[y0:y1+1, x0:x1+1]

    return pano

def main():
    paths = []
    for ext in ("*.jpg","*.jpeg","*.png"):
        paths += sorted(glob.glob(os.path.join(RAW_DIR, ext)))
    if len(paths) < 2:
        raise RuntimeError(f"No images found in {RAW_DIR}")

    imgs = [cv2.imread(p) for p in paths]
    imgs = [im for im in imgs if im is not None]
    print("Loaded", len(imgs), [os.path.basename(p) for p in paths])

    pano = stitch_translation_cyl(imgs, f_ratio=1.15, min_inliers=40)
    out_path = os.path.join(OUT_DIR, "panorama.jpg")
    cv2.imwrite(out_path, pano)
    print("✅ Saved:", out_path)
    print("Debug in:", DBG_DIR)

if __name__ == "__main__":
    main()
