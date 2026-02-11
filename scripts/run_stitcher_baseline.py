import cv2
import glob
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, "images")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

def load_images(folder):
    paths = sorted(glob.glob(os.path.join(folder, "*")))
    images = []
    for p in paths:
        img = cv2.imread(p)
        if img is not None:
            images.append(img)
    return images, paths

images, paths = load_images(IMAGES_DIR)

print("Images dir:", IMAGES_DIR)
print("Total files:", len(paths))
print("Readable images:", len(images))

if len(images) < 2:
    raise SystemExit("Need at least 2 readable images in the images folder.")

stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
status, pano = stitcher.stitch(images)

if status == 0:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "panorama.jpg")
    cv2.imwrite(out_path, pano)
    print("✅ Saved:", out_path)
else:
    print("❌ Stitching failed. Status:", status)
    print("Try: fewer images (3–6), more overlap, less motion, avoid shiny/blank walls.")
