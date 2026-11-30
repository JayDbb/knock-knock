"""Local site for trying the door-knock CNN.

Loads knock-knock.pth from the project folder. That file stores
model_state_dict and threshold. A plain state_dict still loads, and a
file with no threshold keeps the cutoff at 2.

Run this with the same environment as the notebook:

    python app.py
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
STATIC = ROOT / "static"

TARGET_SR = 44100
CLIP_SECONDS = 5
CLIP_SAMPLES = TARGET_SR * CLIP_SECONDS
HOP_SAMPLES = TARGET_SR
DEFAULT_THRESHOLD = 2.0
MAX_UPLOAD_BYTES = 8_000_000

IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((64, 862)),
        transforms.ToTensor(),
    ]
)

log = logging.getLogger("knock")
app = FastAPI(title="Knock Knock")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def keep_pages_fresh(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response

_lock = threading.Lock()
_loaded: dict = {"path": None, "mtime": None, "model": None, "threshold": DEFAULT_THRESHOLD}


def build_model() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(256, 1),
    )


def checkpoint_candidates() -> list[Path]:
    names = ("knock-knock.pth", "knock-knock.pt", "knock_model.pt", "knock_model.pth", "model.pt")
    paths: list[Path] = []
    env = os.environ.get("MODEL_PATH")
    if env:
        paths.append(Path(env).expanduser())
    paths.extend(ROOT / name for name in names)
    paths.extend(PROJECT / name for name in names)
    return paths


def find_checkpoint() -> Path | None:
    for path in checkpoint_candidates():
        if path.is_file():
            return path
    return None


def load_checkpoint(path: Path) -> tuple[nn.Module, float]:
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location="cpu")

    threshold = DEFAULT_THRESHOLD
    model = build_model()

    if isinstance(ckpt, nn.Module):
        model = ckpt
    elif isinstance(ckpt, dict) and isinstance(ckpt.get("model"), nn.Module):
        model = ckpt["model"]
        if "threshold" in ckpt:
            threshold = float(ckpt["threshold"])
    elif isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
        if "threshold" in ckpt:
            threshold = float(ckpt["threshold"])
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"])
        if "threshold" in ckpt:
            threshold = float(ckpt["threshold"])
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        if "threshold" in ckpt:
            threshold = float(ckpt["threshold"])
    elif isinstance(ckpt, dict):
        model.load_state_dict(ckpt)
    else:
        raise ValueError("Checkpoint is not a state_dict or a saved model.")

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, threshold


def get_model() -> tuple[nn.Module, float, Path] | None:
    path = find_checkpoint()
    if path is None:
        return None
    mtime = path.stat().st_mtime
    with _lock:
        if (
            _loaded["model"] is not None
            and _loaded["path"] == path
            and _loaded["mtime"] == mtime
        ):
            return _loaded["model"], _loaded["threshold"], path
        model, threshold = load_checkpoint(path)
        _loaded.update(path=path, mtime=mtime, model=model, threshold=threshold)
        return model, threshold, path


def create_log_mel_transform(sample_rate: int, max_freq: float) -> nn.Sequential:
    return nn.Sequential(
        T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=512,
            hop_length=160,
            n_mels=64,
            f_min=50.0,
            f_max=max_freq,
        ),
        T.AmplitudeToDB(top_db=80),
    )


@lru_cache(maxsize=4)
def mel_transform(sample_rate: int) -> nn.Sequential:
    return create_log_mel_transform(sample_rate, sample_rate / 2)


def spectrogram_tensor(wave: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """Match the notebook: viridis PNG, RGB, resize to 64 by 862."""
    spec = mel_transform(sample_rate)(wave.unsqueeze(0)).squeeze(0).numpy()
    buffer = io.BytesIO()
    plt.imsave(buffer, spec, origin="lower", cmap="viridis", format="png")
    buffer.seek(0)
    with Image.open(buffer) as image:
        rgb = image.convert("RGB")
        return IMAGE_TRANSFORM(rgb)


def prepare_wave(wave: torch.Tensor, sample_rate: int) -> torch.Tensor:
    if wave.ndim == 1:
        wave = wave.unsqueeze(0)
    if wave.shape[0] > 1:
        wave = wave.mean(dim=0, keepdim=True)
    if sample_rate != TARGET_SR:
        wave = torchaudio.functional.resample(wave, sample_rate, TARGET_SR)
    return wave.squeeze(0).contiguous()


def clip_windows(wave: torch.Tensor) -> list[torch.Tensor]:
    length = wave.shape[-1]
    if length <= CLIP_SAMPLES:
        if length < CLIP_SAMPLES:
            wave = F.pad(wave, (0, CLIP_SAMPLES - length))
        return [wave]

    starts = list(range(0, length - CLIP_SAMPLES + 1, HOP_SAMPLES))
    tail = length - CLIP_SAMPLES
    if starts[-1] != tail:
        starts.append(tail)
    return [wave[start : start + CLIP_SAMPLES] for start in starts]


def read_upload(raw: bytes) -> tuple[torch.Tensor, int]:
    try:
        data, sample_rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        wave = torch.from_numpy(np.ascontiguousarray(data.T))
        return wave, int(sample_rate)
    except Exception:
        suffix = ".wav"
        if raw[:4] == b"\x1aE\xdf\xa3":
            suffix = ".webm"
        elif len(raw) > 12 and raw[4:8] == b"ftyp":
            suffix = ".mp4"
        handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        try:
            handle.write(raw)
            handle.close()
            wave, sample_rate = torchaudio.load(handle.name)
        finally:
            os.unlink(handle.name)
        return wave, int(sample_rate)


def knock_probability(logit: float) -> float:
    """Binary softmax: the other class sits at logit 0, so this is a sigmoid."""
    pair = torch.tensor([0.0, logit])
    return float(torch.softmax(pair, dim=0)[1].item())


def classify_audio(raw: bytes) -> dict:
    try:
        loaded = get_model()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"The checkpoint did not load. {exc}") from exc
    if loaded is None:
        raise HTTPException(
            status_code=503,
            detail="Save the checkpoint as knock-knock.pth in the project folder, then try again.",
        )
    model, threshold, _path = loaded

    wave, sample_rate = read_upload(raw)
    if wave.numel() == 0:
        raise HTTPException(status_code=400, detail="That recording was empty.")

    wave = prepare_wave(wave, sample_rate)
    windows = clip_windows(wave)
    with _lock:
        batch = torch.stack([spectrogram_tensor(window, TARGET_SR) for window in windows])
        with torch.no_grad():
            score = float(model(batch).view(-1).max().item())

    knock = score > threshold
    probability = round(knock_probability(score), 4)
    return {
        "knock": knock,
        "label": "Knock" if knock else "Not a knock",
        "score": probability,
        "probability": probability,
        "threshold": round(knock_probability(threshold), 4),
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status() -> dict:
    path = find_checkpoint()
    if path is None:
        return {
            "ready": False,
            "threshold": None,
            "message": "Save the checkpoint as knock-knock.pth in the project folder.",
        }
    try:
        _model, threshold, loaded = get_model()
    except Exception as exc:
        log.exception("Could not load %s", path)
        return {
            "ready": False,
            "threshold": None,
            "message": f"Found {path.name}, but it did not load. {exc}",
        }
    return {
        "ready": True,
        "threshold": threshold,
        "message": f"Model loaded from {loaded.name}.",
    }


@app.post("/api/classify")
async def classify(audio: UploadFile = File(...)) -> dict:
    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="That recording was empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="That recording is too long.")
    try:
        return await asyncio.to_thread(classify_audio, raw)
    except HTTPException:
        raise
    except Exception as exc:
        log.exception("Classification failed")
        raise HTTPException(status_code=400, detail=f"Could not read that recording. {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
