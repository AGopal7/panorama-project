import cv2
import numpy as np
import os

def crop_black_bbox(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(mask)
    x, y, w, h = cv2.boundingRect(coords)
    return img[y:y+h, x:x+w]


def inpaint_black(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    black_mask = (gray == 0).astype(np.uint8) * 255
    return cv2.inpaint(img, black_mask, 3, cv2.INPAINT_TELEA)

# paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

img1_path = os.path.join(DATA_DIR, "img1.jpg")
img2_path = os.path.join(DATA_DIR, "img2.jpg")

img1 = cv2.imread(img1_path)
img2 = cv2.imread(img2_path)

if img1 is None or img2 is None:
    raise Exception("Images not found in data/raw")

print("Images loaded")

# convert to gray
gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# detect ORB features
orb = cv2.ORB_create(2000)
kp1, des1 = orb.detectAndCompute(gray1, None)
kp2, des2 = orb.detectAndCompute(gray2, None)

print("Keypoints:", len(kp1), len(kp2))

# match features
bf = cv2.BFMatcher(cv2.NORM_HAMMING)
matches = bf.knnMatch(des1, des2, k=2)

good = []
for m, n in matches:
    if m.distance < 0.75 * n.distance:
        good.append(m)

print("Good matches:", len(good))

if len(good) < 10:
    raise Exception("Not enough matches")

# extract points
src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)

# homography
H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)

print("Homography computed")

# warp second image
h1, w1 = img1.shape[:2]
h2, w2 = img2.shape[:2]

canvas = cv2.warpPerspective(img2, H, (w1 + w2, h1))
canvas[0:h1, 0:w1] = img1

os.makedirs(RESULTS_DIR, exist_ok=True)
out_path = os.path.join(RESULTS_DIR, "manual_pair.jpg")
cv2.imwrite(out_path, canvas)

canvas_cropped = crop_black_bbox(canvas)
canvas_clean = inpaint_black(canvas_cropped)

cv2.imwrite(os.path.join(RESULTS_DIR, "manual_pair_cropped.jpg"), canvas_cropped)
cv2.imwrite(os.path.join(RESULTS_DIR, "manual_pair_clean.jpg"), canvas_clean)
print("Saved clean:", os.path.join(RESULTS_DIR, "manual_pair_clean.jpg"))


print("Saved:", out_path)
