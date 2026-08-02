# AgriPulse AI

AgriPulse AI is a lightweight FastAPI service for agricultural intelligence, providing crop disease diagnosis and climate-based advisory responses. The project is designed for low-latency, energy-efficient inference workflows and includes schema-driven request/response validation.

## Features

- FastAPI-based REST API
- Crop disease diagnostic endpoint with severity scoring and remediation guidance
- Climate advisory endpoint for irrigation and fertilization risk assessment
- Pydantic schemas for structured validation
- Mock routing logic for fast vs. full diagnostic model selection

## Project Structure

- `main.py` - FastAPI application and endpoint definitions
- `schemas.py` - Pydantic request/response models and enums
- `prompts.py` - system prompts for model-driven inference logic

## Requirements

- Python 3.10+ (recommended)
- `fastapi`
- `pydantic`
- `uvicorn`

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
pip install fastapi pydantic uvicorn
```

## Running the API

Start the app with Uvicorn:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Then open the interactive API docs:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## API Endpoints

### `GET /`

Returns service health and metadata.

### `POST /api/v1/diagnose`

Request body: `DiagnosticRequest`

Example request:

```json
{
  "crop_type": "Maize",
  "location": "Oyo, Nigeria",
  "symptom_tags": ["yellowing_leaves", "brown_spots"],
  "user_notes": "Noticed 3 days after heavy rainfall"
}
```

Response body: `DiagnosticResponse`

### `POST /api/v1/advisory/climate`

Request body: `ClimateAdvisoryRequest`

Example request:

```json
{
  "crop_type": "Cassava",
  "location": "Ibadan, Nigeria",
  "temperature_c": 31.5,
  "humidity_percent": 78.0,
  "rainfall_mm_expected": 45.0
}
```

Response body: `ClimateAdvisoryResponse`

## Notes

- The current implementation returns mocked diagnostic outputs for demonstration.
- `prompts.py` contains system prompt templates intended for future integration with language or stage models.
- Extend the model routing and inference logic for real agricultural AI deployments.

## License

This project does not include a license file. Add one if sharing or open sourcing the repository.
