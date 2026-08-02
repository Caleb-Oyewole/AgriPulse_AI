from typing import Optional
from fastapi import FastAPI, HTTPException, status, UploadFile, File, Form #type: ignore
from schemas import (
    DiagnosticRequest, 
    DiagnosticResponse, 
    RemediationPlan,
    ClimateAdvisoryRequest,
    ClimateAdvisoryResponse,
    VisionTagExtractionResponse,
    ImageDiagnosticResponse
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
    "/api/v1/vision/extract-tags",
    response_model=VisionTagExtractionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Vision Assist"]
)
async def extract_symptom_tags(file: UploadFile = File(...)):
    """
    Vision-Assist Image Upload Endpoint:
    Accepts an uploaded crop image file, processes it via MobileNetV3, 
    and returns structured symptom tags to pre-fill diagnostic queries.
    """
    try:
        image_bytes = await file.read()
        
        raw_data, processing_time_ms = await InferenceEngine.run_vision_inference(
            filename=file.filename,
            image_bytes=image_bytes
        )

        return VisionTagExtractionResponse(
            filename=file.filename,
            detected_crop=raw_data["detected_crop"],
            extracted_tags=raw_data["extracted_tags"],
            confidence_score=raw_data["confidence_score"],
            processing_time_ms=processing_time_ms
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Vision model processing failure: {str(e)}"
        )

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
    "/api/v1/diagnose/image",
    response_model=ImageDiagnosticResponse,
    status_code=status.HTTP_200_OK,
    tags=["Diagnostics"]
)
async def diagnose_crop_from_image(
    file: UploadFile = File(...),
    location: Optional[str] = Form(None),
    user_notes: Optional[str] = Form(None)
):
    """
    End-to-End Image Diagnostic Endpoint:
    Accepts an image upload, extracts symptom tags via vision model, 
    and immediately feeds them to the SLM diagnostic pipeline in a single request.
    """
    try:
        image_bytes = await file.read()

        # Unpack slm_time_ms directly to pass into DiagnosticResponse
        vision_data, slm_data, model_used, slm_time_ms, total_pipeline_ms = await InferenceEngine.run_e2e_image_diagnostic(
            filename=file.filename,
            image_bytes=image_bytes,
            location=location,
            user_notes=user_notes
        )

        # Format Vision Sub-response
        vision_res = VisionTagExtractionResponse(
            filename=file.filename,
            detected_crop=vision_data["detected_crop"],
            extracted_tags=vision_data["extracted_tags"],
            confidence_score=vision_data["confidence_score"],
            processing_time_ms=vision_data["processing_time_ms"]
        )

        # Format Diagnostic Sub-response with accurate slm_time_ms
        remediation = RemediationPlan(**slm_data["remediation"])
        diagnostic_res = DiagnosticResponse(
            suspected_disease=slm_data["suspected_disease"],
            confidence_score=slm_data["confidence_score"],
            severity=slm_data["severity"],
            summary=slm_data["summary"],
            remediation=remediation,
            model_used=model_used,
            inference_time_ms=slm_time_ms
        )

        return ImageDiagnosticResponse(
            image_metadata=vision_res,
            diagnostic_result=diagnostic_res,
            total_pipeline_time_ms=total_pipeline_ms
        )

    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"End-to-End pipeline execution failure: {str(e)}"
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