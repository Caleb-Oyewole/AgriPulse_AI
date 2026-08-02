# AgriPulse AI

AgriPulse AI is a lightweight FastAPI service for agricultural intelligence. It combines a vision-assisted symptom extractor, schema-validated diagnostic workflows, and climate advisory guidance with a focus on low-latency, Arm-optimized inference.

## Key Features

- Vision-assisted symptom extraction from crop images
- Structured crop disease diagnosis with severity scoring
- Climate advisory recommendations for irrigation and fertilizer timing
- End-to-end image diagnostic pipeline from upload to remediation plan
- Pydantic models for clear request/response contracts
- Mockable inference engine designed for future integration with Arm-optimized SLM runtimes

## API Surface

### `GET /`

Returns service health and deployment metadata.

### `POST /api/v1/vision/extract-tags`

- Accepts a crop image file upload
- Returns detected crop, symptom tags, confidence score, and vision latency
- Requires multipart support via `python-multipart`

### `POST /api/v1/diagnose`

- Accepts structured symptom tags and optional farmer notes
- Routes to a fast or full diagnostic model tier based on query complexity
- Returns suspected disease, confidence, severity, summary, remediation plan, model used, and latency

### `POST /api/v1/diagnose/image`

- Accepts a crop image file upload plus optional `location` and `user_notes`
- Runs a full vision + diagnostic pipeline in one request
- Returns vision metadata, diagnostic result, and total pipeline latency

### `POST /api/v1/advisory/climate`

- Accepts crop type, location, temperature, humidity, and expected rainfall
- Returns irrigation/fertilizer recommendation, climate risk assessment, model used, and latency

## Project Structure

- `main.py` - FastAPI app, routes, and error handling
- `schemas.py` - request/response Pydantic models and enum definitions
- `prompts.py` - system prompt templates for diagnostic and climate advisory inference
- `inference.py` - inference engine, routing logic, and mock model runtime hooks

## Requirements

- Python 3.10+ (recommended)
- `fastapi`
- `uvicorn`
- `pydantic`
- `python-multipart`

## Installation

1. Create a virtual environment:

```bash
python -m venv .venv
```

2. Activate the virtual environment:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Windows Command Prompt
.\.venv\Scripts\activate.bat
```

3. Install dependencies:

```bash
pip install fastapi uvicorn pydantic python-multipart
```

## Running the API

Start the application:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Open the API documentation:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## Example Requests

### Vision tag extraction

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/vision/extract-tags" \
  -F "file=@/path/to/crop.jpg"
```

### Crop diagnosis

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/diagnose" \
  -H "Content-Type: application/json" \
  -d '{
    "crop_type": "Maize",
    "location": "Oyo, Nigeria",
    "symptom_tags": ["yellowing_leaves", "brown_spots"],
    "user_notes": "Noticed 3 days after heavy rainfall"
  }'
```

### End-to-end image diagnostic

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/diagnose/image" \
  -F "file=@/path/to/crop.jpg" \
  -F "location=Oyo, Nigeria" \
  -F "user_notes=Suspect fungal blight after rain"
```

### Climate advisory

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/advisory/climate" \
  -H "Content-Type: application/json" \
  -d '{
    "crop_type": "Cassava",
    "location": "Ibadan, Nigeria",
    "temperature_c": 31.5,
    "humidity_percent": 78.0,
    "rainfall_mm_expected": 45.0
  }'
```

## Implementation Notes

- `InferenceEngine` currently returns mocked JSON outputs for diagnostics and climate advisories.
- `run_diagnostic_inference` routes requests to one of two model tiers based on symptom complexity.
- `run_vision_inference` simulates vision tag extraction and validates image formats.
- `run_e2e_image_diagnostic` chains vision extraction with diagnostic inference for a full image-to-recommendation flow.
- `prompts.py` stores system prompt templates for future integration with actual SLM runtimes.

## Development Tips

- Ensure `python-multipart` is installed before using image upload endpoints.
- Add a `requirements.txt` or `pyproject.toml` for reproducible dependency management.
- Add a license file if this repository will be shared publicly.

## License

This project is currently unlicensed. Add a `LICENSE` file before distributing.