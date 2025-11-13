import modal
from modal import asgi_app
import torch
import tempfile
import os
import numpy as np
import time
from transformers import pipeline
from fastapi import UploadFile, File
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse


# --- Modal app and environment ---
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install(
        "torch",
        "transformers",
        "soundfile",
        "fastapi",
        "uvicorn",
        "ffmpeg-python",
        "python-multipart"
    )
)

app = modal.App(name="hausa-stt-endpoint", image=image)

# --- Utility functions ---
def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def load_audio(file_bytes, sr=16000):
    import ffmpeg  # ffmpeg-python
    temp_file = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as fp:
            temp_file = fp.name
            fp.write(file_bytes)
            fp.flush()
            out, _ = (
                ffmpeg.input(temp_file)
                .output("-", format="s16le", acodec="pcm_s16le", ac=1, ar=sr)
                .run(cmd=["ffmpeg", "-nostdin"], capture_stdout=True, capture_stderr=True)
            )
        return np.frombuffer(out, np.int16).astype(np.float32) / 32768.0
    finally:
        # Clean up temporary file
        if temp_file and os.path.exists(temp_file):
            os.unlink(temp_file)

# --- ASR function ---
# Model cache (will persist within container due to scaledown_window)
_asr_pipe = None

@app.function(
    gpu="A100",
    image=image,
    scaledown_window=300,  # Keep container alive for 5 minutes to reuse model
)
def transcribe(audio_bytes: bytes):
    """
    Transcribe audio bytes to text using the Hausa ASR model.
    Model is loaded once per container and reused across requests.
    """
    global _asr_pipe
    
    # Load model pipeline once per container (persists due to scaledown_window)
    if _asr_pipe is None:
        device = get_device()
        _asr_pipe = pipeline(
            "automatic-speech-recognition",
            model="CLEAR-Global/w2v-bert-2.0-hausa_100_400h_yourtts",
            device=0 if device == "cuda" else -1
        )
    
    # Load and process audio
    audio_array = load_audio(audio_bytes)
    
    # Transcribe
    start_time = time.time()
    result = _asr_pipe(audio_array)
    latency = time.time() - start_time
    
    return {
        "text": result["text"],
        "latency_sec": latency
    }


# --- FastAPI endpoint ---
@app.function(image=image)
@asgi_app()
def api():
    web_app = FastAPI()

    @web_app.post("/transcribe")
    async def transcribe_endpoint(file: UploadFile = File(...)):
        """
        Accepts a .wav file in request body (multipart/form-data)
        Returns JSON: {"text": "...", "latency_sec": ...}
        """
        try:
            audio_bytes = await file.read()
            result = transcribe.remote(audio_bytes)
            return JSONResponse(result)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    return web_app