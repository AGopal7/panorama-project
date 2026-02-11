import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, os, glob
import numpy as np
from src.cylindrical import cylindrical_project


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def read_imgs():
    paths = sorted(glob.glob(os.path.join(DATA_DIR, "*.jpg")))
    imgs = [cv2.imread(p) for p in paths]
    names = [os.path.basename(p) for p in paths]
    return imgs, names

def pair_homography(imgA, imgB, use_sift=False):
    # returns H such that: A ≈ warp(B, H)
    grayA = cv2.cvtColor(imgA, cv2.COLOR_BGR2GRAY)
    grayB = cv2.cvtColor(imgB, cv2.COLOR_BGR2GRAY)

    if use_sift:
        sift = cv2.SIFT_create()
        kpA, desA = sift.detectAndCompute(grayA, None)
        kpB, desB = sift.detectAndCompute(grayB, None)
        matcher = cv2.BFMatcher(cv2.NORM_L2)
    else:
        orb = cv2.ORB_create(1200)
        kpA, desA = orb.detectAndCompute(grayA, None)
        kpB, desB = orb.detectAndCompute(grayB, None)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    if desA is None or desB is None:
        return None, 0, 0

    knn = matcher.knnMatch(desA, desB, k=2)
    good = []
    for m, n in knn:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 20:
        return None, len(good), 0

    ptsA = np.float32([kpA[m.queryIdx].pt for m in good]).reshape(-1,1,2)
    ptsB = np.float32([kpB[m.trainIdx].pt for m in good]).reshape(-1,1,2)

    H, mask = cv2.findHomography(ptsB, ptsA, cv2.RANSAC, 4.0)
    inliers = int(mask.sum()) if mask is not None else 0
    return H, len(good), inliers

def warp_all(imgs, masks, H_to_center, out_name="anchored_panorama_cyl.jpg"):
    # compute panorama canvas bounds by warping image corners
    corners = []
    for img, H in zip(imgs, H_to_center):
        h, w = img.shape[:2]
        c = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
        wc = cv2.perspectiveTransform(c, H)
        corners.append(wc)

    all_pts = np.vstack(corners).reshape(-1,2)
    min_x, min_y = np.floor(all_pts.min(axis=0)).astype(int)
    max_x, max_y = np.ceil(all_pts.max(axis=0)).astype(int)

    # translation to keep coords positive
    T = np.array([[1,0,-min_x],
                  [0,1,-min_y],
                  [0,0,1]], dtype=np.float64)

    out_w = int(max_x - min_x)
    out_h = int(max_y - min_y)

    acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
    wacc = np.zeros((out_h, out_w), dtype=np.float32)

    for img, m, H in zip(imgs, masks, H_to_center):
        Ht = T @ H

        warped = cv2.warpPerspective(img, Ht, (out_w, out_h),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=0)

        wmask = cv2.warpPerspective(m, Ht, (out_w, out_h),
                                    flags=cv2.INTER_NEAREST,
                                    borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=0)

        # hard cleanup: invalid pixels MUST be black
        warped[wmask == 0] = 0

        binary = (wmask > 0).astype(np.uint8)
        if binary.sum() == 0:
            continue

        # feather weights
        dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        if dist.max() > 0:
            weight = dist / (dist.max() + 1e-6)
        else:
            weight = binary.astype(np.float32)

        acc += warped.astype(np.float32) * weight[..., None]
        wacc += weight

    pano = np.zeros_like(acc, dtype=np.uint8)
    valid = wacc > 1e-6
    pano[valid] = np.clip(acc[valid] / wacc[valid, None], 0, 255).astype(np.uint8)

    out_path = os.path.join(RESULTS_DIR, out_name)
    cv2.imwrite(out_path, pano)
    print("✅ saved:", out_path)

def main():
    print("🔥 STARTED run_anchor_multiview.py")
    imgs_orig, names = read_imgs()
    print("Loaded:", len(imgs_orig), names)
    n = len(imgs_orig)
    if n < 2:
        raise SystemExit("Need >=2 images in data/raw")

    center = n // 2
    print("Center index:", center, "->", names[center])

    # 1) Compute pairwise homographies on ORIGINAL images (not cylindrical)
    H_adj = [None] * (n-1)
    for i in range(n-1):
        H, good, inl = pair_homography(imgs_orig[i], imgs_orig[i+1], use_sift=True)
        print(f"H({names[i+1]} -> {names[i]}): good={good}, inliers={inl}")
        if H is None or inl < 15:
            raise SystemExit(f"❌ Bad match between {names[i]} and {names[i+1]}.")
        H_adj[i] = H

    # 2) Build transforms to center
    H_to_center = [np.eye(3, dtype=np.float64) for _ in range(n)]
    for i in range(center-1, -1, -1):
        H_to_center[i] = H_to_center[i+1] @ np.linalg.inv(H_adj[i])
    for i in range(center+1, n):
        H_to_center[i] = H_to_center[i-1] @ H_adj[i-1]

   # 3) Apply cylindrical projection AFTER homography estimation
    imgs_cyl = []
    masks_cyl = []
    for im in imgs_orig:
        cyl, m = cylindrical_project(im, f=500)
        imgs_cyl.append(cyl)
        masks_cyl.append(m)

    print("Applied cylindrical projection AFTER homography")

    # 4) Warp cylindrical images with the transforms
    warp_all(imgs_cyl, masks_cyl, H_to_center, out_name="anchored_panorama_cyl.jpg")
  
if __name__ == "__main__":
    main()
