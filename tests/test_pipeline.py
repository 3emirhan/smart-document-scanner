import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from generate_samples import make_hard_photo, make_photo  # noqa: E402

from scanner import DocumentNotFoundError, DocumentScanner, order_points  # noqa: E402


@pytest.mark.parametrize("seed", range(5))
def test_detects_corners_on_synthetic_photo(seed):
    photo, true_corners = make_photo(seed)
    result = DocumentScanner().scan(photo)
    err = np.linalg.norm(result.corners - order_points(true_corners), axis=1)
    # every detected corner within 2% of the image height of the truth
    assert err.max() < 0.02 * photo.shape[0], err


def test_output_is_upright_document():
    photo, _ = make_photo(0)
    result = DocumentScanner().scan(photo)
    h, w = result.warped.shape[:2]
    assert h > w  # portrait page, like the source document
    # the flattened page should be mostly bright paper
    assert result.warped.mean() > 150


def test_steps_are_recorded():
    photo, _ = make_photo(1)
    result = DocumentScanner().scan(photo)
    assert list(result.steps) == [
        "1_grayscale", "2_gaussian", "3_canny", "4_contour", "5_warped",
    ]


def test_blank_image_raises():
    with pytest.raises(DocumentNotFoundError):
        DocumentScanner().scan(np.zeros((600, 400, 3), dtype=np.uint8))


def test_invalid_kernel():
    with pytest.raises(ValueError):
        DocumentScanner(blur_kernel=4)


@pytest.mark.parametrize("background", ["lowcontrast", "wood", "fabric"])
@pytest.mark.parametrize("seed", range(8))
def test_hard_realistic_conditions(background, seed):
    """White paper on a light table, wood grain, fabric texture, shadows,
    noise, blur and JPEG artifacts."""
    photo, true_corners = make_hard_photo(seed, background)
    result = DocumentScanner().scan(photo)
    err = np.linalg.norm(result.corners - order_points(true_corners), axis=1)
    assert err.max() < 0.02 * photo.shape[0], err


def test_fixed_canny_thresholds_still_supported():
    photo, true_corners = make_photo(2)
    result = DocumentScanner(canny_low=75, canny_high=200).scan(photo)
    err = np.linalg.norm(result.corners - order_points(true_corners), axis=1)
    assert err.max() < 0.02 * photo.shape[0]


def test_page_filling_frame_keeps_whole_image():
    """A page larger than the frame has no visible outline: keep the image."""
    from generate_samples import make_document
    import cv2
    doc = make_document()
    crop = doc[40:-40, 30:-30]  # page edges are outside the "photo"
    result = DocumentScanner().scan(crop)
    assert result.full_frame
    h, w = result.warped.shape[:2]
    assert abs(h - crop.shape[0]) <= 5 and abs(w - crop.shape[1]) <= 5
