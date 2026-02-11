# Panorama Project (OpenCV, Python)

Robust panorama stitching project for rotational image sequences (e.g., 360-degree capture from one location).

## What This Project Does

This repo provides a complete stitching workflow with two outputs:

1. `results/panorama_opencv.jpg` using OpenCV Stitcher (best-effort baseline)
2. `results/panorama_custom.jpg` using a custom robust pipeline

The custom pipeline is designed to reduce common failures like:
- wrong image ordering,
- exploding warps / giant canvas,
- repeated/folded panels,
- heavy ghosting,
- black wave bands from cylindrical projection.

## Project Structure

- `stitch_panorama.py` main runner
- `src/cylindrical.py` cylindrical projection helper
- `data/raw/` input images (`.jpg/.jpeg/.png`)
- `results/` stitched outputs
- `results/debug/` debug artifacts

## Requirements

- Python 3.x
- OpenCV (`opencv-python`)
- Recommended: `opencv-contrib-python` (for SIFT)
- NumPy

Install:

```bash
python3 -m pip install numpy opencv-python opencv-contrib-python
```

## Run

From repo root:

```bash
python3 stitch_panorama.py
```

Optional tuning:

```bash
python3 stitch_panorama.py --focal 2800 --use_sift 1
```

Arguments:
- `--input_dir` (default: `data/raw`)
- `--focal` cylindrical focal length in pixels (`<=0` means auto-select)
- `--use_sift` `1` or `0` (prefer SIFT if available)

## Outputs

- `results/panorama_opencv.jpg`
- `results/panorama_custom.jpg`
- `results/debug/ordering.txt`
- `results/debug/graph.txt`
- `results/debug/cyl_XX.jpg`
- `results/debug/matches_XX_YY.jpg`
- `results/debug/warped_XX.jpg`

## How Ordering Works

1. Cylindrical projection is applied to all images.
2. Pairwise feature matches build a match graph.
3. A spectral ordering is computed from graph strengths.
4. The order is validated against natural/reversed filename order and the highest-overlap chain is chosen.

This prevents issues like unrelated frames being inserted between true neighbors.

## Core Custom Pipeline

1. **Feature extraction**: SIFT (fallback ORB)
2. **Matching**: KNN + Lowe ratio test (0.75)
3. **Robust pair estimation**: RANSAC inlier filtering
4. **Alignment model**: cylindrical + adjacent translation (good for in-place rotation capture)
5. **Global layout**: sequential accumulation + drift suppression
6. **Blending**: distance-based seam weighting (ghost reduction)
7. **Cropping**: valid-mask crop + top/bottom wave-band cleanup

## Tuning Guide

If quality is not good, tune in this order:

1. `--focal` (most important)
2. Lowe ratio (default `0.75`) in code
3. RANSAC reprojection threshold (default around `3.5-4.0 px`) in code
4. Minimum inlier threshold (default around `18-25`) in code

Suggested focal sweep:

```bash
python3 stitch_panorama.py --focal 2200
python3 stitch_panorama.py --focal 2800
python3 stitch_panorama.py --focal 3400
```

Pick the result with:
- straighter vertical structures,
- less oval curvature,
- minimal ghosting in overlap regions.

## Known Limitations

- Strong parallax (camera not rotating around optical center) can cause seams.
- Moving objects/people across overlaps can produce ghosting.
- Low-texture scenes reduce match reliability.

## Future Improvements

- Bundle adjustment for global pose refinement
- Explicit seam finding (graph-cut style)
- Multi-band blending for better photometric transitions
- Exposure compensation across frames
- Equirectangular export for full 360 workflows

## GitHub Setup

This folder is now initialized as a git repo. To publish:

```bash
git add .
git commit -m "Initial panorama stitching project"
git branch -M main
git remote add origin <YOUR_GITHUB_REPO_URL>
git push -u origin main
```

Example repo URL:
- `https://github.com/<username>/panorama_project.git`

If your repository already exists with files, pull/rebase first before push.
