"""Real remote inference for trained Model 3; never uses saved predictions."""
from pathlib import Path
from PIL import Image
import re
import tempfile

URL_RE = re.compile(r"^https://[a-zA-Z0-9-]+\.(?:gradio\.live|ngrok-free\.app|ngrok-free\.dev|ngrok\.app|ngrok\.io)/?$")


def generate_remote_model3_report(image, url, password):
    url = (url or "").strip()
    password = (password or "").strip()
    if not URL_RE.fullmatch(url):
        raise RuntimeError(
            "Model 3 live GPU is not connected. Start the Kaggle GPU notebook "
            "and paste its HTTPS Gradio or ngrok URL above."
        )
    if not password:
        raise RuntimeError("Enter the Model 3 session password shown in Kaggle.")
    try:
        from gradio_client import Client, handle_file
    except ImportError as exc:
        raise RuntimeError(
            "The gradio_client dependency is missing. Run the included installer again."
        ) from exc
    if not isinstance(image, Image.Image):
        raise TypeError("A PIL X-ray image is required.")
    with tempfile.TemporaryDirectory(prefix="cxr_model3_") as folder:
        f = Path(folder) / "uploaded_xray.png"
        image.convert("RGB").save(f)
        try:
            client = Client(url.rstrip("/"), auth=("cxr", password), verbose=False,
                            headers={"ngrok-skip-browser-warning": "1"})
            report = client.predict(handle_file(str(f)), api_name="/predict")
        except Exception as exc:
            raise RuntimeError(
                "Kaggle GPU connection/inference failed. Verify the current share URL, "
                "session password, and that the GPU notebook is still running. "
                f"Details: {exc}"
            ) from exc
    if not isinstance(report, str) or not report.strip():
        raise RuntimeError("The GPU model returned an empty/invalid report.")
    return report.strip()
