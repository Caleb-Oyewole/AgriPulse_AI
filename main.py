from fastapi import FastAPI, HTTPException, status  # type: ignore[import]
from schemas import (
    DiagnosticRequest, 
    DiagnosticResponse, 
    RemediationPlan,
    ClimateAdvisoryRequest,
    ClimateAdvisoryResponse
)
from inference import InferenceEngine

app = FastAPI(
    title="AgriPulse AI",
    description="Low-Latency, Energy-Efficient Agricultural Intelligence API (Arm Cloud Optimized)",
    version="2.0.0"
)

@app.get("/", tags=["Health"])
async def root():
    return {
        "service": "AgriPulse AI API",
        "status": "online",
        "target_hardware": "Arm Neoverse (AWS Graviton4 / GCP Axion)"
    }

@app.post(
    "/api/v1/diagnose", 
    response_model=DiagnosticResponse,
    status_code=status.HTTP_200_OK,
    tags=["Diagnostics"]
)
async def diagnose_crop(request: DiagnosticRequest):
    """
    Primary Diagnostic Endpoint:
    Processes crop type, symptoms, and context notes. Routes to optimal SLM tier.
    """
    try:
        raw_data, model_used, inference_time_ms = await InferenceEngine.run_diagnostic_inference(request)
        
        remediation = RemediationPlan(**raw_data["remediation"])
        
        return DiagnosticResponse(
            suspected_disease=raw_data["suspected_disease"],
            confidence_score=raw_data["confidence_score"],
            severity=raw_data["severity"],
            summary=raw_data["summary"],
            remediation=remediation,
            model_used=model_used,
            inference_time_ms=inference_time_ms
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Diagnostic processing failure: {str(e)}"
        )

@app.post(
    "/api/v1/advisory/climate", 
    response_model=ClimateAdvisoryResponse,
    status_code=status.HTTP_200_OK,
    tags=["Advisory"]
)
@app.post(
    "/api/v1/advisory/climate", 
    response_model=ClimateAdvisoryResponse,
    status_code=status.HTTP_200_OK,
    tags=["Advisory"]
)
async def climate_advisory(request: ClimateAdvisoryRequest):
    """
    Climate Advisory Endpoint:
    Synthesizes micro-weather inputs to issue irrigation and planting recommendations.
    """
    try:
        raw_data, model_used, inference_time_ms = await InferenceEngine.run_climate_inference(request)
        
        return ClimateAdvisoryResponse(
            recommendation=raw_data["recommendation"],
            risk_assessment=raw_data["risk_assessment"],
            model_used=model_used,
            inference_time_ms=inference_time_ms
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Climate advisory processing failure: {str(e)}"
        )