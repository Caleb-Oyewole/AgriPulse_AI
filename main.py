import time
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from typing import List, Optional

from schemas import (
    DiagnosticRequest, 
    DiagnosticResponse, 
    RemediationPlan, 
    SeverityLevel, 
    ModelTier,
    ClimateAdvisoryRequest,
    ClimateAdvisoryResponse
)
from prompts import DIAGNOSTIC_SYSTEM_PROMPT, CLIMATE_SYSTEM_PROMPT

app = FastAPI(
    title="AgriPulse AI",
    description="Low-Latency, Energy-Efficient Agricultural Intelligence API (Arm Cloud Optimized)",
    version="2.0.0"
)

@app.get("/")
async def root():
    return {
        "service": "AgriPulse AI API",
        "status": "online",
        "optimization_target": "Arm Neoverse / KleidiAI"
    }

@app.post("/api/v1/diagnose", response_model=DiagnosticResponse)
async def diagnose_crop(request: DiagnosticRequest):
    """
    Primary endpoint for crop disease diagnosis using extracted symptom tags or user notes.
    """
    start_time = time.perf_counter()

    # Step-by-Step Mock Routing Logic: Simple queries route to 1.5B; complex to 7B model
    if len(request.symptom_tags) <= 2 and not request.user_notes:
        selected_model = ModelTier.ROUTER_FAST
    else:
        selected_model = ModelTier.FULL_DIAGNOSTIC

    # Endpoint stub: Mocking SLM inference response until Day 2/Day 3 model wiring
    mock_remediation = RemediationPlan(
        immediate_actions=[
            "Prune infected bottom leaves immediately and dispose away from field.",
            "Avoid overhead irrigation to keep leaf surfaces dry."
        ],
        organic_treatments=[
            "Apply neem oil extract or diluted copper sulfate solution."
        ],
        chemical_treatments=[
            "Spray broad-spectrum triazole fungicide if >20% crop canopy is affected."
        ],
        prevention_tips=[
            "Practice crop rotation with non-host crops like legumes next season.",
            "Ensure wider row spacing for better airflow."
        ]
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return DiagnosticResponse(
        suspected_disease="Northern Corn Leaf Blight (Exserohilum turcicum)",
        confidence_score=0.89,
        severity=SeverityLevel.MEDIUM,
        summary="Your maize crop shows characteristic long, grayish-green lesions indicating leaf blight, likely accelerated by recent ambient humidity.",
        remediation=mock_remediation,
        model_used=selected_model,
        inference_time_ms=round(elapsed_ms, 2)
    )

@app.post("/api/v1/advisory/climate", response_model=ClimateAdvisoryResponse)
async def climate_advisory(request: ClimateAdvisoryRequest):
    """
    Secondary endpoint providing micro-climate advisory for irrigation and fertilizing schedules.
    """
    # Simple routing assignment
    selected_model = ModelTier.ROUTER_FAST

    return ClimateAdvisoryResponse(
        recommendation="Delay top-dress nitrogen fertilizer application by 48 hours until heavy rainfall subsides to prevent runoff.",
        risk_assessment="High risk of fungal sporangia proliferation due to >75% humidity and wet soil.",
        model_used=selected_model
    )