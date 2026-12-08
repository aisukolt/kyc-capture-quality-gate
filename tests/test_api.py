import io

from fastapi.testclient import TestClient
from PIL import Image

from kyc_capture_quality.api import app
from kyc_capture_quality.gate import HeuristicQualityGate


def png_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (64, 64), "black").save(output, format="PNG")
    return output.getvalue()


def test_analyze_validates_and_scores_image() -> None:
    app.state.gate = HeuristicQualityGate()
    client = TestClient(app)
    response = client.post(
        "/v1/analyze", files={"file": ("capture.png", png_bytes(), "image/png")}
    )
    assert response.status_code == 200
    assert response.json()["decision"] == "recapture"


def test_analyze_rejects_unsupported_media_type() -> None:
    app.state.gate = HeuristicQualityGate()
    client = TestClient(app)
    response = client.post(
        "/v1/analyze", files={"file": ("capture.gif", b"not-an-image", "image/gif")}
    )
    assert response.status_code == 415
