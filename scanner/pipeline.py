"""The 5-stage document scanning pipeline.

1. Grayscale conversion
2. Gaussian filtering
3. Canny edge detection
4. Contour extraction
5. Perspective warping
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import four_point_transform, order_points


class DocumentNotFoundError(RuntimeError):
    """Raised when no document-like quadrilateral can be found."""


@dataclass
class ScanResult:
    warped: np.ndarray            # perspective-corrected color image
    scanned: np.ndarray           # final output (color or "scanned" B/W)
    corners: np.ndarray           # 4x2 corners in original image coordinates
    steps: dict = field(default_factory=dict)  # intermediate images for debug
    full_frame: bool = False      # True if the page filled the frame (no crop)


class DocumentScanner:
    def __init__(
        self,
        process_height: int = 500,
        blur_kernel: int = 5,
        canny_low: int | None = None,
        canny_high: int | None = None,
        approx_epsilon: float = 0.02,
        min_area_ratio: float = 0.10,
        enhance: bool = True,
    ) -> None:
        if blur_kernel % 2 == 0 or blur_kernel < 1:
            raise ValueError("blur_kernel must be a positive odd integer")
        self.process_height = process_height
        self.blur_kernel = blur_kernel
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.approx_epsilon = approx_epsilon
        self.min_area_ratio = min_area_ratio
        self.enhance = enhance

    # ---- Stage 1 ---------------------------------------------------------
    @staticmethod
    def to_grayscale(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image.copy()
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # ---- Stage 2 ---------------------------------------------------------
    def gaussian_filter(self, gray: np.ndarray) -> np.ndarray:
        k = self.blur_kernel
        return cv2.GaussianBlur(gray, (k, k), 0)

    # ---- Stage 3 ---------------------------------------------------------
    @staticmethod
    def auto_canny_thresholds(blurred: np.ndarray, sigma: float = 0.33) -> tuple[int, int]:
        """Median-based Canny thresholds that adapt to the photo's brightness."""
        v = float(np.median(blurred))
        return int(max(0, (1.0 - sigma) * v)), int(min(255, (1.0 + sigma) * v))

    def detect_edges(self, blurred: np.ndarray, low: int | None = None,
                     high: int | None = None) -> np.ndarray:
        if low is None or high is None:
            if self.canny_low is not None and self.canny_high is not None:
                low, high = self.canny_low, self.canny_high
            else:
                low, high = self.auto_canny_thresholds(blurred)
        edges = cv2.Canny(blurred, low, high)
        # Close small gaps so the document outline forms a single contour.
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    def _edge_maps(self, blurred: np.ndarray) -> list[np.ndarray]:
        """Several edge/region maps; real photos rarely work with just one."""
        maps = [self.detect_edges(blurred)]
        if self.canny_low is None:  # auto mode: also try fixed & sensitive settings
            maps.append(self.detect_edges(blurred, 75, 200))
            maps.append(self.detect_edges(blurred, 20, 60))
            # Contrast-enhanced version for white paper on a light table.
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            maps.append(self.detect_edges(clahe.apply(blurred), 30, 90))
            # Region-based: bright paper vs. darker background (Otsu).
            _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
            maps.append(cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel, iterations=2))
        return maps

    # ---- Stage 4 ---------------------------------------------------------
    def _quad_candidates(self, edge_map: np.ndarray):
        contours, _ = cv2.findContours(edge_map, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
        for c in contours:
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            for eps in (self.approx_epsilon, 0.03, 0.05, 0.08):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    # A loose approximation of a 5+ sided region (e.g. a page
                    # corner cut off by the frame) would crop part of the page:
                    # the quad must keep >= 90% of the region's area.
                    if cv2.contourArea(approx) >= 0.90 * cv2.contourArea(hull):
                        yield approx.reshape(4, 2).astype(np.float32)
                    break

    def _score_quad(self, quad: np.ndarray, support_edges: np.ndarray,
                    gray: np.ndarray) -> float:
        """Higher is better: large, well-shaped, and its outline lies on real edges."""
        h, w = support_edges.shape
        area_ratio = cv2.contourArea(quad) / float(h * w)
        if area_ratio < self.min_area_ratio or area_ratio > 0.98:
            return -1.0
        # Corner angles should not be extremely sharp/flat.
        rect = order_points(quad)
        for i in range(4):
            a, b, c = rect[i - 1], rect[i], rect[(i + 1) % 4]
            v1, v2 = a - b, c - b
            cos = abs(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
            if cos > 0.7:  # angle < ~45 deg or > ~135 deg
                return -1.0
        # Each side must separate the (brighter) paper from the background:
        # mean brightness just inside must exceed just outside. This rejects
        # random quads on textures, shadow outlines (inside darker) and printed
        # boxes inside the form (inside not brighter). Sides lying on the image
        # border (document cut off by the frame) are not checked.
        means, fracs, on_border = self._side_steps(rect, gray)
        inner = [(m, f) for m, f, ob in zip(means, fracs, on_border) if not ob]
        if len(inner) < 2 or min(m for m, _ in inner) < 6 or min(f for _, f in inner) < 0.4:
            return -1.0
        side_contrast = min(m for m, _ in inner)
        # Fraction of the (non-border) outline that sits on detected edges.
        mask = np.zeros_like(support_edges)
        for i in range(4):
            if not on_border[i]:
                cv2.line(mask, tuple(map(int, rect[i])), tuple(map(int, rect[(i + 1) % 4])), 255, 5)
        support = (support_edges[mask > 0] > 0).mean()
        return float(support * min(side_contrast, 40) / 40 * np.sqrt(area_ratio))

    @staticmethod
    def _side_steps(rect: np.ndarray, gray: np.ndarray, offsets=(4.0, 8.0),
                    border_frac: float = 0.03):
        """Per side: (mean step, fraction of samples with a real step, on_border).

        step = brightness just inside minus just outside. A real paper edge
        shows a step along most of its length (even if the paper is slightly
        bent); a line through the page next to some dark text does not.
        """
        h, w = gray.shape
        border = border_frac * min(h, w)
        center = rect.mean(axis=0)
        means, fracs, on_border = [], [], []
        for i in range(4):
            p, q = rect[i], rect[(i + 1) % 4]
            xs, ys = (p[0], q[0]), (p[1], q[1])
            on_border.append(bool(
                max(xs) <= border or min(xs) >= w - 1 - border
                or max(ys) <= border or min(ys) >= h - 1 - border))
            t = np.linspace(0.1, 0.9, 30)[:, None]
            pts = p + (q - p) * t
            n = np.array([-(q - p)[1], (q - p)[0]], dtype=np.float32)
            n /= np.linalg.norm(n) + 1e-9
            if np.dot((p + q) / 2 - center, n) < 0:
                n = -n  # make n point outward

            def sample(a):
                x = np.clip(a[:, 0].round().astype(int), 0, w - 1)
                y = np.clip(a[:, 1].round().astype(int), 0, h - 1)
                return gray[y, x].astype(np.float32)

            best = (-np.inf, 0.0)
            for off in offsets:
                d = sample(pts - n * off) - sample(pts + n * off)
                cand = (float((d > 8).mean()), float(d.mean()))
                best = max(best, cand)
            fracs.append(best[0])
            means.append(best[1])
        return means, fracs, on_border

    def find_document_contour(self, edges, blurred: np.ndarray | None = None) -> np.ndarray:
        """Return the 4 document corners (in the coordinates of `edges`).

        `edges` may be a single edge map (backwards compatible) or ignored when
        `blurred` is given, in which case several edge maps are tried and the
        best-scoring quadrilateral wins.
        """
        self.last_full_frame = False
        maps = self._edge_maps(blurred) if blurred is not None else [edges]
        support = cv2.dilate(
            cv2.Canny(blurred, 15, 45) if blurred is not None else edges,
            np.ones((3, 3), np.uint8),
        )
        gray_ref = blurred if blurred is not None else edges
        best, best_score = None, 0.0
        for m in maps:
            for quad in self._quad_candidates(m):
                score = self._score_quad(quad, support, gray_ref)
                if score > best_score:
                    best, best_score = quad, score
        if best is not None and best_score > 0.05:
            return best

        # Fallback: the paper fills (and overflows) the frame, so there is
        # nothing to crop - use the whole image instead of a wrong outline.
        if blurred is not None and self._paper_fills_frame(blurred):
            h, w = blurred.shape
            self.last_full_frame = True
            return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
        raise DocumentNotFoundError(
            "Could not find a document outline. Try a photo with better "
            "contrast between the document and the background."
        )

    @staticmethod
    def _paper_fills_frame(blurred: np.ndarray, min_fraction: float = 0.5) -> bool:
        """True if bright, paper-like pixels cover most of the image."""
        if blurred.std() < 5:  # flat image, no paper/background split
            return False
        _, bright = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return (bright > 0).mean() >= min_fraction and float(blurred[bright > 0].mean()) > 120

    # ---- Stage 5 ---------------------------------------------------------
    @staticmethod
    def warp(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
        return four_point_transform(image, corners)

    # ---- Optional post-processing ---------------------------------------
    @staticmethod
    def scan_effect(warped: np.ndarray) -> np.ndarray:
        """Make the result look like a hardware scanner output (clean B/W)."""
        gray = DocumentScanner.to_grayscale(warped)
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10
        )

    # ---- Full pipeline --------------------------------------------------
    def scan(self, image: np.ndarray) -> ScanResult:
        if image is None or image.size == 0:
            raise ValueError("Input image is empty.")

        # Work on a downscaled copy for speed & stable thresholds.
        ratio = image.shape[0] / float(self.process_height)
        width = max(1, int(round(image.shape[1] / ratio)))
        small = cv2.resize(image, (width, self.process_height),
                           interpolation=cv2.INTER_AREA)

        gray = self.to_grayscale(small)
        blurred = self.gaussian_filter(gray)
        edges = self.detect_edges(blurred)
        corners_small = self.find_document_contour(edges, blurred)

        corners = order_points(corners_small * ratio)
        warped = self.warp(image, corners)
        scanned = self.scan_effect(warped) if self.enhance else warped

        outline = small.copy() if small.ndim == 3 else cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        cv2.polylines(outline, [corners_small.astype(np.int32)], True, (0, 255, 0), 2)
        for x, y in corners_small.astype(int):
            cv2.circle(outline, (x, y), 6, (0, 0, 255), -1)

        steps = {
            "1_grayscale": gray,
            "2_gaussian": blurred,
            "3_canny": edges,
            "4_contour": outline,
            "5_warped": warped,
        }
        return ScanResult(warped=warped, scanned=scanned, corners=corners, steps=steps,
                          full_frame=self.last_full_frame)
