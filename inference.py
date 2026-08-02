import json
import time
from typing import Tuple, Dict, Any, Optional
from schemas import DiagnosticRequest, ClimateAdvisoryRequest, ModelTier
from prompts import DIAGNOSTIC_SYSTEM_PROMPT, CLIMATE_SYSTEM_PROMPT

class InferenceEngine:
    """
    Handles prompt construction, SLM tier routing, and execution against 
    the Arm-optimized (KleidiAI) model runtime.
    """
    
    @staticmethod
    def route_diagnostic_query(request: DiagnosticRequest) -> ModelTier:
        """
        Smart Router Logic:
        - Simple query (<= 2 tags, no notes) -> Qwen-2.5-1.5B (Fast Path)
        - Complex query (> 2 tags OR farmer notes present) -> Qwen-2.5-7B (Full Diagnostic)
        """
        if len(request.symptom_tags) <= 2 and not request.user_notes:
            return ModelTier.ROUTER_FAST
        return ModelTier.FULL_DIAGNOSTIC

    @classmethod
    async def run_diagnostic_inference(cls, request: DiagnosticRequest) -> Tuple[Dict[str, Any], ModelTier, float]:
        start_time = time.perf_counter()
        
        # 1. Determine SLM tier via router
        selected_model = cls.route_diagnostic_query(request)
        
        # 2. Build contextual prompt for the SLM
        user_prompt = f"Crop: {request.crop_type}\n"
        if request.location:
            user_prompt += f"Location: {request.location}\n"
        if request.symptom_tags:
            user_prompt += f"Observed Symptoms: {', '.join(request.symptom_tags)}\n"
        if request.user_notes:
            user_prompt += f"Farmer Notes: {request.user_notes}\n"

        # 3. Model Inference Execution Hook 
        # (Connects to llama.cpp/vLLM HTTP server on Arm instance in Day 3/4)
        raw_slm_output = cls._call_model_runtime(
            system_prompt=DIAGNOSTIC_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            model_tier=selected_model
        )
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        parsed_response = json.loads(raw_slm_output)
        
        return parsed_response, selected_model, round(elapsed_ms, 2)

    @classmethod
    async def run_climate_inference(cls, request: ClimateAdvisoryRequest) -> Tuple[Dict[str, Any], ModelTier, float]:
        start_time = time.perf_counter()
        
        # Climate queries route to fast path by default
        selected_model = ModelTier.ROUTER_FAST
        
        user_prompt = (
            f"Crop: {request.crop_type}\n"
            f"Location: {request.location}\n"
            f"Temperature: {request.temperature_c}°C\n"
            f"Humidity: {request.humidity_percent}%\n"
            f"Expected Rainfall: {request.rainfall_mm_expected}mm\n"
        )
        
        raw_slm_output = cls._call_climate_runtime(
            system_prompt=CLIMATE_SYSTEM_PROMPT,
            user_prompt=user_prompt
        )
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        parsed_response = json.loads(raw_slm_output)
        
        return parsed_response, selected_model, round(elapsed_ms, 2)

    @staticmethod
    def _call_model_runtime(system_prompt: str, user_prompt: str, model_tier: ModelTier) -> str:
        """
        Temporary internal mock output matching the structured JSON contract.
        Replaced with actual HTTP/gRPC call to llama.cpp KleidiAI socket.
        """
        return json.dumps({
            "suspected_disease": "Northern Corn Leaf Blight (Exserohilum turcicum)",
            "confidence_score": 0.91 if model_tier == ModelTier.FULL_DIAGNOSTIC else 0.82,
            "severity": "medium",
            "summary": f"Targeted diagnosis generated via {model_tier.value}. Leaf lesions indicate fungal blight promoted by high humidity.",
            "remediation": {
                "immediate_actions": [
                    "Prune heavily infected bottom leaves immediately.",
                    "Avoid overhead irrigation to keep canopy dry."
                ],
                "organic_treatments": [
                    "Apply neem oil or diluted copper-based spray every 7 days."
                ],
                "chemical_treatments": [
                    "Apply triazole fungicide if >20% canopy is affected."
                ],
                "prevention_tips": [
                    "Rotate with legumes next planting season.",
                    "Increase row spacing for adequate air circulation."
                ]
            }
        })

    @staticmethod
    def _call_climate_runtime(system_prompt: str, user_prompt: str) -> str:
        return json.dumps({
            "recommendation": "Hold off top-dress nitrogen fertilizer for 48 hours to prevent wash-off.",
            "risk_assessment": "High risk of fungal spore germination due to high moisture."
        })
    
    @classmethod
    async def run_vision_inference(cls, filename: str, image_bytes: bytes) -> Tuple[Dict[str, Any], float]:
        """
        Vision Assist Engine:
        Processes raw crop image bytes using MobileNetV3/EfficientNet-Lite to extract symptom tags.
        """
        start_time = time.perf_counter()

        # Simple file format validation check
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
            raise ValueError("Unsupported image format. Please upload JPG, PNG, or WEBP.")

        # Stub logic simulating MobileNetV3 quantized inference against image bytes
        # Dev 2 will hook the ONNX/GGUF vision runtime here in Day 3
        mock_vision_output = {
            "detected_crop": "Maize",
            "extracted_tags": ["yellowing_leaves", "elongated_lesions", "marginal_necrosis"],
            "confidence_score": 0.94
        }

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return mock_vision_output, round(elapsed_ms, 2)

    @classmethod
    async def run_e2e_image_diagnostic(
        cls, 
        filename: str, 
        image_bytes: bytes, 
        location: Optional[str] = None, 
        user_notes: Optional[str] = None
    ) -> Tuple[Dict[str, Any], Dict[str, Any], ModelTier, float, float]:
        """
        End-to-End Pipeline:
        1. Takes raw leaf image bytes and extracts symptom tags via Vision Engine.
        2. Constructs a DiagnosticRequest using extracted tags + optional user notes.
        3. Routes and runs the SLM diagnostic inference engine.
        
        Returns: (vision_output, slm_output, model_used, slm_time_ms, total_pipeline_ms)
        """
        pipeline_start = time.perf_counter()

        # Step 1: Extract Vision Tags
        vision_output, vision_time_ms = await cls.run_vision_inference(filename, image_bytes)

        # Step 2: Build synthetic DiagnosticRequest from extracted vision outputs
        diagnostic_req = DiagnosticRequest(
            crop_type=vision_output["detected_crop"],
            location=location,
            symptom_tags=vision_output["extracted_tags"],
            user_notes=user_notes
        )

        # Step 3: Run Diagnostic SLM Inference
        slm_output, model_used, slm_time_ms = await cls.run_diagnostic_inference(diagnostic_req)

        total_pipeline_ms = (time.perf_counter() - pipeline_start) * 1000

        # Attach processing time to vision payload dictionary
        vision_output["processing_time_ms"] = vision_time_ms

        return vision_output, slm_output, model_used, slm_time_ms, round(total_pipeline_ms, 2)