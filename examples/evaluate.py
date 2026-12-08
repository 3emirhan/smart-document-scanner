"""Run the scanner on a folder of (real) photos and build a visual report.

For each photo the report shows: input with detected outline | final scan.
Failures are listed in the console and marked in the report.

    python examples/evaluate.py examples/real -o examples/real_output
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scanner import DocumentNotFoundError, DocumentScanner  # noqa: E402
from scanner.cli import collect_images  # noqa: E402

ROW_H = 420


def fit(img: np.ndarray, h: int = ROW_H) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.resize(img, (max(1, int(img.shape[1] * h / img.shape[0])), h))


def label(img: np.ndarray, text: str, color=(255, 255, 255)) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("examples/real_output"))
    p.add_argument("--color", action="store_true")
    args = p.parse_args()

    files = collect_images(args.input)
    if not files:
        print(f"No images in {args.input}")
        return 1
    args.output.mkdir(parents=True, exist_ok=True)
    scanner = DocumentScanner(enhance=not args.color)

    rows, ok, times = [], 0, []
    for f in files:
        img = cv2.imread(str(f))  # applies EXIF rotation from phone cameras
        if img is None:
            print(f"[skip] {f.name}: unreadable")
            continue
        t0 = time.perf_counter()
        try:
            r = scanner.scan(img)
        except DocumentNotFoundError:
            times.append(time.perf_counter() - t0)
            print(f"[FAIL] {f.name}: document not found")
            rows.append(np.hstack([label(fit(img), f"{f.name}: NOT FOUND", (0, 0, 255))]))
            continue
        times.append(time.perf_counter() - t0)
        ok += 1
        cv2.imwrite(str(args.output / f"{f.stem}_scanned.png"), r.scanned)
        note = "  [page fills frame - no crop]" if r.full_frame else ""
        print(f"[ok]   {f.name}  {img.shape[1]}x{img.shape[0]} -> "
              f"{r.warped.shape[1]}x{r.warped.shape[0]}  ({times[-1] * 1000:.0f} ms){note}")
        rows.append(np.hstack([
            label(fit(r.steps["4_contour"]), f.name + (" (full frame)" if r.full_frame else "")),
            np.full((ROW_H, 10, 3), 255, np.uint8),
            label(fit(r.scanned), "scan"),
        ]))

    width = max(r.shape[1] for r in rows)
    padded = [np.hstack([r, np.full((r.shape[0], width - r.shape[1], 3), 255, np.uint8)])
              for r in rows]
    sheet = np.vstack([np.vstack([r, np.full((10, width, 3), 255, np.uint8)]) for r in padded])
    report = args.output / "report.jpg"
    cv2.imwrite(str(report), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])

    print(f"\n{ok}/{len(rows)} documents detected, "
          f"avg {np.mean(times) * 1000:.0f} ms per photo. Report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
