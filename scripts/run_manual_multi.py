import cv2, os, glob
import numpy as np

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
        orb = cv2.ORB_create(3000)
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

def warp_all(imgs, H_to_center, out_name="anchored_panorama.jpg"):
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

    # simple blending: overwrite non-black pixels
    pano = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    for i, (img, H) in enumerate(zip(imgs, H_to_center)):
        Ht = T @ H
        warped = cv2.warpPerspective(img, Ht, (out_w, out_h))
        mask = (cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) > 0).astype(np.uint8)

        # feather-ish: prefer new pixels where pano is empty
        pano_mask = (cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY) > 0).astype(np.uint8)
        write = (mask == 1) & (pano_mask == 0)
        pano[write] = warped[write]

        # also write where both have pixels (simple average)
        both = (mask == 1) & (pano_mask == 1)
        pano[both] = ((pano[both].astype(np.float32) + warped[both].astype(np.float32)) / 2).astype(np.uint8)

    out_path = os.path.join(RESULTS_DIR, out_name)
    cv2.imwrite(out_path, pano)
    print("✅ saved:", out_path)

def main():
    imgs, names = read_imgs()
    print("Loaded:", len(imgs), names)
    n = len(imgs)
    if n < 2:
        raise SystemExit("Need >=2 images in data/raw")

    center = n // 2
    print("Center index:", center, "->", names[center])

    # compute pairwise homographies between adjacent originals
    H_adj = [None] * (n-1)  # H_adj[i] maps img(i+1) -> img(i)
    for i in range(n-1):
        H, good, inl = pair_homography(imgs[i], imgs[i+1], use_sift=True)  # SIFT for robustness
        print(f"H({names[i+1]} -> {names[i]}): good={good}, inliers={inl}")
        if H is None or inl < 15:
            raise SystemExit(f"❌ Bad match between {names[i]} and {names[i+1]}. Try different ordering or better overlap.")
        H_adj[i] = H

    # build H_to_center for each image
    H_to_center = [np.eye(3, dtype=np.float64) for _ in range(n)]
    # left side: compose forward to center
    for i in range(center-1, -1, -1):
        # img i -> img i+1 is inv(H_adj[i])
        H_to_center[i] = H_to_center[i+1] @ np.linalg.inv(H_adj[i])
    # right side: compose backward to center
    for i in range(center+1, n):
        # img i -> img i-1 is H_adj[i-1]
        H_to_center[i] = H_to_center[i-1] @ H_adj[i-1]

    warp_all(imgs, H_to_center, out_name="anchored_panorama.jpg")

if __name__ == "__main__":
    main()
