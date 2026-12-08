# Smart Document Scanner

**Automated perspective correction & edge detection tool** — turns skewed, carelessly
taken phone photos of documents into flat, readable, scanner-like images using
classical computer vision (no AI models).

**📱 Web app (works on phones):** https://3emirhan.github.io/smart-document-scanner/

![Pipeline demo](examples/demo.png)
<sub>Left to right: input photo → Canny edges → detected document corners → final scan</sub>

## Execution pipeline

| # | Stage | OpenCV | Purpose |
|---|-------|--------|---------|
| 1 | Grayscale conversion | `cvtColor` | Reduce 3 channels to intensity only |
| 2 | Gaussian filtering | `GaussianBlur` | Suppress noise & fine texture before edge detection |
| 3 | Canny edge detection | `Canny` (auto thresholds) + morphological close | Find strong gradients; close small gaps in the outline |
| 4 | Contour extraction | `findContours`, `convexHull`, `approxPolyDP` | Find 4-corner candidates and pick the best-scoring one = the document |
| 5 | Perspective warping | `getPerspectiveTransform`, `warpPerspective` | Map the 4 corners to a rectangle (bird's-eye view) |

An optional final step applies adaptive thresholding for a clean black & white
"scanner" look (`--color` disables it).

### Robustness to real photos (steps 3–4)
A single fixed Canny setting fails on real captures — e.g. white paper on a light
desk has almost no contrast, while wood grain or fabric produce edges everywhere.
The detector therefore:

1. **Builds several edge maps** from the same blurred image: Canny with automatic
   median-based thresholds (`lower = 0.67·median`, `upper = 1.33·median`), a
   fixed and a sensitive Canny, Canny on a CLAHE contrast-enhanced image, and an
   Otsu-thresholded region map (bright paper vs. background).
2. **Collects quadrilateral candidates** from the largest contours of every map
   (convex hull + polygon approximation at several tolerances).
3. **Scores each candidate** and keeps the best:
   - *area* — larger documents preferred, tiny/whole-frame shapes rejected,
   - *shape* — corner angles must be between ~45° and ~135°,
   - *side contrast* — along every side, the paper just inside must be brighter
     than the background just outside, on average **and** on at least 40% of the
     samples (so a slightly bent paper edge still passes, while a line through the
     page next to some dark text does not). Texture edges average out to ~0 and
     shadow outlines are darker inside, so both are rejected. Sides lying on the
     image border (page cut off by the frame) are skipped,
   - *no cropping* — a 4-point approximation must keep ≥ 90% of the region's
     area, so a 5-sided region (page corner outside the frame) is not forced into
     a quad that cuts part of the page off,
   - *edge support* — the fraction of the outline lying on detected edges.
4. If no candidate passes but bright paper covers most of the image (the page
   overflows the frame), the whole image is used; otherwise an error is raised.

On a benchmark of 24 harder synthetic photos (light table / wood / fabric, uneven
lighting, soft shadows, noise, blur, JPEG artifacts) this raised corner-detection
accuracy from **15/24 to 24/24** (all corners within 2% of the image height).

### Results on real phone photos
Tested on **20 real photos** of a filled A4 form taken with a phone (dark fabric
table, hard hand/phone shadows, tilted angles, pages partly outside the frame,
WhatsApp-compressed 768×1024 JPEGs):

| Outcome | Photos |
|---------|--------|
| Document outline detected correctly | 18 / 20 |
| Page larger than the frame → whole image kept (no wrong crop) | 2 / 20 |
| Wrong outline | 0 / 20 |

Average processing time: **~21 ms per photo**. Adaptive thresholding in the final
step also removes the hand shadows from the scanned output.

Issues found on real photos and how they were fixed:
- *A hard hand shadow was detected as the document* → each side must have brighter
  paper inside than outside, so shadow outlines (darker inside) are rejected.
- *A printed table inside the form was detected when the page was cut off by the
  frame* → same rule (the inside of a printed box is not brighter than outside),
  plus sides lying on the image border are allowed for partly cut-off pages.
- *Page overflowing the frame on several sides* → if bright paper covers most of
  the image, the whole frame is used instead of guessing an outline.

The test photos contain personal information, so they are not committed
(`.gitignore`); put your own photos in `examples/real/` to reproduce.

### The math behind step 5
The 4 detected corners are ordered (top-left, top-right, bottom-right, bottom-left)
using the sums and differences of their coordinates. A 3×3 homography matrix **H** is
solved so that every source corner `(x, y)` maps to a destination corner `(x', y')`:

```
[x'·w]       [x]
[y'·w] = H · [y]
[  w ]       [1]
```

The output width/height come from the longest opposite edges, so the document keeps
its real aspect ratio. Detection runs on a downscaled copy (500 px height) for speed;
the corners are scaled back and the warp is applied to the full-resolution image.

## Web app

`docs/` contains a mobile web version of the scanner: take a photo with the
phone camera (or pick one), the page corners are detected automatically, you can
drag them to fine-tune (with a magnifier), then get a black & white or a
shadow-free color scan. Several pages can be collected and saved as one **PDF**,
and the five intermediate steps can be inspected.

- `docs/scanner.js` is a dependency-free JavaScript port of the same pipeline
  (grayscale, Gaussian, Canny with NMS + hysteresis, contours/convex hulls,
  polygon approximation, the same candidate scoring, homography warp, adaptive
  threshold). It gives the **same corners as the Python version on all 20 real
  photos** and 29/29 synthetic test photos.
- Everything runs in the browser; photos are never uploaded.
- No OpenCV.js (≈10 MB) is needed, so the page opens instantly on mobile data.

**Publish it with GitHub Pages:** repository *Settings → Pages → Build and
deployment → Source: Deploy from a branch → Branch: `main`, folder: `/docs`* →
Save. After a minute it is live at `https://3emirhan.github.io/smart-document-scanner/`.

To try it locally: `python -m http.server -d docs 8000` and open http://localhost:8000.

## Installation

```bash
git clone https://github.com/3emirhan/smart-document-scanner.git
cd smart-document-scanner
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
# Single image
python -m scanner photo.jpg

# Whole folder, keep colors, save every intermediate step
python -m scanner examples/input -o output --color --debug

# Force fixed Canny thresholds instead of the automatic multi-strategy search
python -m scanner photo.jpg --canny 50 150 --blur 7

# Show results in a window
python -m scanner photo.jpg --show
```

Use it from Python:

```python
import cv2
from scanner import DocumentScanner

result = DocumentScanner().scan(cv2.imread("photo.jpg"))
cv2.imwrite("scan.png", result.scanned)
print(result.corners)          # 4 corners in the original image
# result.steps -> dict of every intermediate image
```

### Evaluating on real photos
Put phone photos in `examples/real/` and run:

```bash
python examples/evaluate.py examples/real -o examples/real_output
```

This saves every scan plus a `report.jpg` (detected outline next to the result for
each photo) and prints the detection rate and average processing time.

### Sample images
`examples/generate_samples.py` creates synthetic "phone photos" (a document warped with
a random perspective onto a cluttered background with uneven lighting):

```bash
python examples/generate_samples.py -n 5          # easy samples
python examples/generate_samples.py --hard        # + light table, wood, fabric
```

## Tests

```bash
pytest
```

The 38 tests check corner ordering, warp geometry, and that detected corners are
within 2% of the ground-truth positions on both easy and hard synthetic photos.

## Project structure

```
smart-document-scanner/
├── scanner/
│   ├── pipeline.py     # 5-stage DocumentScanner class
│   ├── geometry.py     # corner ordering + perspective transform
│   ├── cli.py          # command-line interface
│   └── __main__.py     # enables `python -m scanner`
├── docs/               # mobile web app (GitHub Pages)
│   ├── index.html      # UI: camera, corner editing, B/W & color, PDF export
│   └── scanner.js      # JavaScript port of the pipeline
├── examples/
│   ├── generate_samples.py   # synthetic easy / hard photos
│   ├── evaluate.py           # batch test + visual report
│   ├── real/                 # real phone photos
│   ├── input/          # sample skewed photos
│   └── output/         # scanned results (+ intermediate steps)
├── tests/
└── requirements.txt
```

## Tips for best results
- Photograph the document on a background that contrasts with the paper.
- Make sure all four corners are visible in the frame.
- Limits: the detector handles low contrast and textured surfaces, but very
  dark photos or documents partly out of frame can still fail.
- If detection fails, try a larger blur (`--blur 9`) or fixed thresholds (`--canny 30 100`).

## Team
- **Emirhan Biçer** — 220218004
- **Murat Aygen** — 220218031

Course: *Image Processing*

## License
MIT — see [LICENSE](LICENSE).
