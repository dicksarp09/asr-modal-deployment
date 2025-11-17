

# **Hausa Speech to Text API, Modal Deployment**

This repository contains a fully containerized Hausa speech to text API built with FastAPI, Transformers, and Modal.
It exposes a simple `/transcribe` endpoint that accepts audio files and returns Hausa transcripts with latency metrics.

---

## **Features**

* Containerized ASR service running on Modal
* Uses the Hausa model `CLEAR-Global/w2v-bert-2.0-hausa_100_400h_yourtts`
* Automatic CUDA detection and mixed precision optimizations
* Handles short and long audio through chunked transcription
* Overlap logic prevents cutting words during chunk boundaries
* FastAPI interface for easy integration
* GPU optimized with A100 support
* Model loads once per container and stays warm for 5 minutes

---

## **Architecture**

**Modal Functions**

* `transcribe()`
  Runs on GPU. Loads and caches the Hausa ASR pipeline. Handles:

  * audio decoding with ffmpeg
  * chunked inference
  * CUDA memory cleanup
  * latency measurement

* `api()`
  ASGI entrypoint that exposes FastAPI as a public HTTP service.

**Flow**

```
Client --> /transcribe --> FastAPI --> Modal GPU Function --> Transformer ASR --> Response(JSON)
```

---

## **Endpoints**

### `POST /transcribe`

Accepts multipart form data.

**Body**

```
file: audio/wav or audio/mp3
```

**Response**

```json
{
  "text": "transcribed hausa...",
  "latency_sec": 0.63
}
```

---

## **How to Deploy on Modal**

1. Install Modal locally:

```bash
pip install modal
```

2. Log in:

```bash
modal token new
```

3. Deploy the service:

```bash
modal deploy app.py
```

4. Or run locally for testing:

```bash
modal run app.py
```

---

## **Calling the API**

### Example with `curl`

```bash
curl -X POST \
  -F "file=@sample.wav" \
  https://YOUR-MODAL-URL/transcribe
```

### Example with Python

```python
import requests

url = "https://YOUR-MODAL-URL/transcribe"
files = {"file": open("sample.wav", "rb")}

res = requests.post(url, files=files)
print(res.json())
```

---

## **Model and Audio Handling**

* Audio is normalized to 16 kHz mono using ffmpeg
* Converted to float32 waveform for the ASR model
* For audio longer than 30 seconds:

  * Split into 30 second segments
  * Includes 2 second overlap
  * Transcribes sequentially
  * Joins results

This reduces GPU memory spikes and avoids cutting words mid sentence.

---

## **Performance Notes**

* Typical latency for short files: **0.6 to 0.8 seconds**
* Long files increase linearly
* A100 GPU runs inference with float16 for efficiency
* CUDA cache cleaned before and after each chunk to prevent fragmentation

---

## **Local Testing Without Modal**

Since ffmpeg and dependencies are installed in the Modal image, install these locally:

```bash
pip install torch transformers soundfile ffmpeg-python fastapi uvicorn python-multipart
sudo apt install ffmpeg
```

Run:

```bash
uvicorn app:api --reload
```

---

## **File Overview**

```
app.py
├── Modal image with ffmpeg, torch, transformers
├── ASR transcribe function (GPU)
├── Audio loading and chunking utilities
└── FastAPI server
```

