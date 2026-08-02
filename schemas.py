from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum

class SeverityLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class ModelTier(str, Enum):
    ROUTER_FAST = "qwen-2.5-1.5b"  # Fast-path for simple queries
    FULL_DIAGNOSTIC = "qwen-2.5-7b" # Full diagnostic model

# --- Diagnostic Request & Response Schemas ---

class DiagnosticRequest(BaseModel):
    crop_type: str = Field(..., json_schema_extra={"example": "Maize"}, description="Type of crop affected")
    location: Optional[str] = Field(None, json_schema_extra={"example": "Oyo, Nigeria"}, description="Geographic location of the farm")
    symptom_tags: List[str] = Field(
        default_factory=list, 
        json_schema_extra={"example": ["yellowing_leaves", "brown_spots"]}, 
        description="Extracted tags from MobileNetV3 vision-assist or fallback manual input"
    )
    user_notes: Optional[str] = Field(None, json_schema_extra={"example": "Noticed 3 days after heavy rainfall"}, description="Additional context provided by farmer")

class RemediationPlan(BaseModel):
    immediate_actions: List[str] = Field(..., description="Actionable steps the farmer must take within 24-48 hours")
    organic_treatments: List[str] = Field(default_factory=list, description="Low-cost, non-chemical intervention options")
    chemical_treatments: List[str] = Field(default_factory=list, description="Targeted fungicide/pesticide options if severe")
    prevention_tips: List[str] = Field(..., description="Long-term cultural practices to prevent recurrence")

class DiagnosticResponse(BaseModel):
    suspected_disease: str = Field(..., json_schema_extra={"example": "Northern Corn Leaf Blight"})
    confidence_score: float = Field(..., ge=0.0, le=1.0, json_schema_extra={"example": 0.88})
    severity: SeverityLevel
    summary: str = Field(..., description="Concise, non-technical explanation for the farmer")
    remediation: RemediationPlan
    model_used: ModelTier = Field(..., description="Which routed SLM tier answered the query")
    inference_time_ms: float = Field(..., description="Latency of the response in milliseconds")

# --- Climate Advisory Schemas ---

class ClimateAdvisoryRequest(BaseModel):
    crop_type: str = Field(..., json_schema_extra={"example": "Cassava"})
    location: str = Field(..., json_schema_extra={"example": "Ibadan, Nigeria"})
    temperature_c: float = Field(..., json_schema_extra={"example": 31.5})
    humidity_percent: float = Field(..., json_schema_extra={"example": 78.0})
    rainfall_mm_expected: float = Field(..., json_schema_extra={"example": 45.0})
    
class ClimateAdvisoryResponse(BaseModel):
    recommendation: str = Field(..., description="Actionable planting, irrigation, or fertilizer guidance")
    risk_assessment: str = Field(..., description="Identified fungal/pest risks based on micro-climate")
    model_used: ModelTier
    inference_time_ms: float = Field(..., description="Latency of the response in milliseconds")
    
# --- Vision Assist Schemas ---

class VisionTagExtractionResponse(BaseModel):
    filename: str = Field(..., description="Name of the uploaded crop image file")
    detected_crop: str = Field(..., json_schema_extra={"example": "Maize"}, description="Crop identified by the vision model")
    extracted_tags: List[str] = Field(
        ..., 
        json_schema_extra={"example": ["yellowing_leaves", "brown_spots", "lesions"]}, 
        description="Symptom tags ready to feed into the diagnostic SLM"
    )
    confidence_score: float = Field(..., ge=0.0, le=1.0, json_schema_extra={"example": 0.92})
    processing_time_ms: float = Field(..., description="Vision model execution latency in milliseconds")
    
class ImageDiagnosticResponse(BaseModel):
    image_metadata: VisionTagExtractionResponse = Field(..., description="Extracted vision tags and detected crop metadata")
    diagnostic_result: DiagnosticResponse = Field(..., description="Full SLM diagnostic and remediation plan generated from tags")
    total_pipeline_time_ms: float = Field(..., description="Total end-to-end execution latency in milliseconds")