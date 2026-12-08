import random

import pytest
from PIL import Image

from kyc_capture_quality.contracts import ISSUE_NAMES
from kyc_capture_quality.corruptions import apply_corruption


def test_every_corruption_preserves_image_size() -> None:
    image = Image.new("RGB", (96, 64), "gray")
    for issue in ISSUE_NAMES:
        result = apply_corruption(image, issue, 0.8, random.Random(42))
        assert result.size == image.size
        assert result.mode == "RGB"


def test_unknown_corruption_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown issue"):
        apply_corruption(Image.new("RGB", (16, 16)), "unknown", 0.5, random.Random(1))

