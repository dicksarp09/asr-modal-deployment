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
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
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

def split_audio_into_chunks(audio_array, chunk_length_seconds=30, overlap_seconds=2, sample_rate=16000):
    """
    Split audio array into overlapping chunks to avoid cutting words.
    
    Args:
        audio_array: numpy array of audio samples
        chunk_length_seconds: length of each chunk in seconds
        overlap_seconds: overlap between chunks in seconds
        sample_rate: audio sample rate
    
    Returns:
        List of audio chunks
    """
    chunk_samples = int(chunk_length_seconds * sample_rate)
    overlap_samples = int(overlap_seconds * sample_rate)
    step_samples = chunk_samples - overlap_samples
    
    chunks = []
    for i in range(0, len(audio_array), step_samples):
        chunk = audio_array[i:i + chunk_samples]
        if len(chunk) > 0:
            chunks.append(chunk)
    
    return chunks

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
        # Clear any existing CUDA cache before loading model
        if device == "cuda":
            torch.cuda.empty_cache()
            # Set memory fraction to leave some headroom
            torch.cuda.set_per_process_memory_fraction(0.95)
        
        # Load model with explicit memory-efficient settings
        model_id = "CLEAR-Global/w2v-bert-2.0-hausa_100_400h_yourtts"
        
        # Try to load with float16 for memory efficiency
        try:
            if device == "cuda":
                # Load model with float16
                _asr_pipe = pipeline(
                    "automatic-speech-recognition",
                    model=model_id,
                    device=0,
                    torch_dtype=torch.float16,
                    model_kwargs={
                        "low_cpu_mem_usage": True,
                        "torch_dtype": torch.float16,
                    }
                )
                # Convert model to half precision if not already
                if hasattr(_asr_pipe.model, 'half'):
                    _asr_pipe.model = _asr_pipe.model.half()
            else:
                _asr_pipe = pipeline(
                    "automatic-speech-recognition",
                    model=model_id,
                    device=-1,
                )
        except Exception as e:
            # Fallback to default loading if float16 fails
            print(f"Warning: Could not load with float16: {e}. Using default precision.")
            _asr_pipe = pipeline(
                "automatic-speech-recognition",
                model=model_id,
                device=0 if device == "cuda" else -1,
                model_kwargs={"low_cpu_mem_usage": True}
            )
        
        # Enable inference mode optimizations
        if device == "cuda":
            _asr_pipe.model.eval()
            torch.cuda.empty_cache()
    
    # Load and process audio
    audio_array = load_audio(audio_bytes)
    
    # Clear CUDA cache before transcription to reduce fragmentation
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    # Process audio in chunks to reduce memory usage
    # Use 30 second chunks with 2 second overlap to avoid cutting words
    chunk_length_seconds = 30
    overlap_seconds = 2
    sample_rate = 16000
    
    # Calculate total duration
    total_duration = len(audio_array) / sample_rate
    
    start_time = time.time()
    
    # For short audio (< 30 seconds), process directly
    if total_duration <= chunk_length_seconds:
        with torch.inference_mode():
            result = _asr_pipe(audio_array)
        full_text = result["text"]
    else:
        # Split into chunks and process each separately
        chunks = split_audio_into_chunks(
            audio_array, 
            chunk_length_seconds=chunk_length_seconds,
            overlap_seconds=overlap_seconds,
            sample_rate=sample_rate
        )
        
        transcribed_chunks = []
        for i, chunk in enumerate(chunks):
            # Clear cache before each chunk
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Transcribe chunk
            with torch.inference_mode():
                chunk_result = _asr_pipe(chunk)
            
            transcribed_chunks.append(chunk_result["text"])
            
            # Clear cache after each chunk
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        
        # Combine transcriptions (simple concatenation with space)
        full_text = " ".join(transcribed_chunks)
    
    latency = time.time() - start_time
    
    # Final cache clear
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    return {
        "text": full_text,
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
