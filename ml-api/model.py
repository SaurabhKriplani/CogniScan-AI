import os
import io
import re
import json
import time
import logging
from typing import Literal, Optional

import httpx
import numpy as np
from PIL import Image
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, field_validator

from compliance import check_compliance
from layout import group_into_lines as _group_into_lines
from preprocessing import apply_preprocessing, parse_step_names

# --------------------------------------------------
# Environment
# --------------------------------------------------

load_dotenv()

os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"

logger = logging.getLogger(__name__)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()
DEFAULT_MODELS = {
    "groq": "qwen/qwen3.8-27b",
    "huggingface": "Qwen/Qwen2.5-72B-Instruct",
}
LLM_MODEL = os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(LLM_PROVIDER, "qwen/qwen3.8-27b")
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
LLM_MAX_RETRIES = max(0, int(os.getenv("LLM_MAX_RETRIES", "2")))
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

OCR_PREPROCESSING_STEPS = parse_step_names(os.getenv("OCR_PREPROCESSING_STEPS", ""))
OCR_LAYOUT_MODE = os.getenv("OCR_LAYOUT_MODE", "multicolumn").strip().lower()


# --------------------------------------------------
# Exceptions
# --------------------------------------------------

class LLMExtractionError(RuntimeError):
    """Raised when the LLM fails to return valid structured data."""


class LLMTimeoutError(LLMExtractionError):
    """Raised when a call to the LLM endpoint times out."""


# --------------------------------------------------
# Pydantic Schema
# --------------------------------------------------

EntityStatus = Literal["PRESENT", "MISSING", "VALUE_MISSING"]


def _coerce_optional_str(value):
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return value


class BasicEntity(BaseModel):
    status: EntityStatus = "MISSING"
    value: Optional[str] = None

    @field_validator("value", mode="before")
    @classmethod
    def coerce_value(cls, v):
        return _coerce_optional_str(v)


class NetQuantityEntity(BasicEntity):
    unit: Optional[str] = None

    @field_validator("unit", mode="before")
    @classmethod
    def coerce_unit(cls, v):
        return _coerce_optional_str(v)


class MrpEntity(BasicEntity):
    currency: Optional[str] = None

    @field_validator("currency", mode="before")
    @classmethod
    def coerce_currency(cls, v):
        return _coerce_optional_str(v)


class CommodityEntities(BaseModel):
    manufacturer: BasicEntity = Field(default_factory=BasicEntity)
    address: BasicEntity = Field(default_factory=BasicEntity)
    product_name: BasicEntity = Field(default_factory=BasicEntity)
    net_quantity: NetQuantityEntity = Field(default_factory=NetQuantityEntity)
    mrp: MrpEntity = Field(default_factory=MrpEntity)
    manufacturing_date: BasicEntity = Field(default_factory=BasicEntity)
    best_before: BasicEntity = Field(default_factory=BasicEntity)
    customer_care: BasicEntity = Field(default_factory=BasicEntity)
    country_of_origin: BasicEntity = Field(default_factory=BasicEntity)


# --------------------------------------------------
# Lazy Model Loaders
# --------------------------------------------------

_ocr = None
_chain = None


def get_ocr():
    global _ocr
    if _ocr is None:
        from paddleocr import PaddleOCR

        logger.info("Loading PaddleOCR...")
        _ocr = PaddleOCR(
            lang="en",
            enable_mkldnn=False
        )
        logger.info("PaddleOCR loaded successfully.")
    return _ocr


class _LLMMessage:
    def __init__(self, content: str):
        self.content = content


class _GroqChain:
    def __init__(self, api_key: str, model_name: str, timeout: int):
        self.api_key = api_key
        self.model_name = model_name
        self.timeout = timeout

    def invoke(self, inputs: dict) -> _LLMMessage:
        rendered_prompt = prompt.format(**inputs)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": "Return ONLY a valid JSON object matching the requested schema.",
                },
                {"role": "user", "content": rendered_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 1000,
            "response_format": {"type": "json_object"},
        }

        try:
            response = httpx.post(
                GROQ_API_URL,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        except httpx.TimeoutException as exc:
            raise TimeoutError(str(exc)) from exc

        if response.status_code >= 400:
            detail = response.text
            try:
                err_json = response.json()
                detail = err_json.get("error", {}).get("message", detail)
            except ValueError:
                pass
            raise LLMExtractionError(
                f"Groq API error (HTTP {response.status_code}): {detail}"
            )

        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise LLMExtractionError("Groq API returned no choices.")
        content = choices[0].get("message", {}).get("content", "")
        return _LLMMessage(content)


def get_chain():
    global _chain
    if _chain is None:
        if LLM_PROVIDER == "groq":
            groq_api_key = os.getenv("GROQ_API_KEY")
            if not groq_api_key:
                raise RuntimeError(
                    "GROQ_API_KEY not found. Please add GROQ_API_KEY to ml-api/.env"
                )
            logger.info("Configuring Groq LLM (%s)...", LLM_MODEL)
            _chain = _GroqChain(groq_api_key, LLM_MODEL, LLM_TIMEOUT_SECONDS)
            logger.info("Groq LLM configured successfully.")
        elif LLM_PROVIDER == "huggingface":
            from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

            hf_token = os.getenv("HF_TOKEN")
            if not hf_token:
                raise RuntimeError(
                    "HF_TOKEN not found. Please add HF_TOKEN to ml-api/.env"
                )

            logger.info("Loading Hugging Face LLM (%s)...", LLM_MODEL)
            llm = HuggingFaceEndpoint(
                repo_id=LLM_MODEL,
                task="text-generation",
                max_new_tokens=1000,
                temperature=0.0,
                timeout=LLM_TIMEOUT_SECONDS,
                huggingfacehub_api_token=hf_token
            )
            chat_model = ChatHuggingFace(llm=llm)
            _chain = prompt | chat_model
            logger.info("Hugging Face LLM configured successfully.")
        else:
            raise RuntimeError(
                f"Unsupported LLM_PROVIDER '{LLM_PROVIDER}'. Use 'groq' or 'huggingface'."
            )
    return _chain


# --------------------------------------------------
# LLM Prompt
# --------------------------------------------------

from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate(
    input_variables=["ocr_text", "retry_feedback"],
    template="""
You are an OCR post-processing and structured information
extraction system for packaged commodity labels in India.

The following text was extracted from an image using OCR.

OCR TEXT:
--------------------
{ocr_text}
--------------------

Your task is ONLY to normalize the OCR text and extract
structured product information.

IMPORTANT RULES:

1. Correct obvious OCR errors only when the intended text
   is clear.

2. Merge fragmented words when the intended word is clear.

3. DO NOT invent or guess missing information.

4. Preserve numerical values unless there is an obvious
   OCR error.

5. Preserve currency information.

6. Normalize:
   - Rs
   - Rs.
   - INR

   to:

   INR

7. Normalize units where possible.

8. Distinguish between:

   PRESENT:
   The declaration exists and a value was found.

   VALUE_MISSING:
   The declaration exists but its value could not be found.

   MISSING:
   The declaration itself is not present.

9. If information is uncertain, use null.

10. Return ONLY valid JSON with no markdown fences or extra text.
{retry_feedback}
Return exactly this structure:

{{
    "manufacturer": {{
        "status": "PRESENT | MISSING | VALUE_MISSING",
        "value": null
    }},

    "address": {{
        "status": "PRESENT | MISSING | VALUE_MISSING",
        "value": null
    }},

    "product_name": {{
        "status": "PRESENT | MISSING | VALUE_MISSING",
        "value": null
    }},

    "net_quantity": {{
        "status": "PRESENT | MISSING | VALUE_MISSING",
        "value": null,
        "unit": null
    }},

    "mrp": {{
        "status": "PRESENT | MISSING | VALUE_MISSING",
        "value": null,
        "currency": null
    }},

    "manufacturing_date": {{
        "status": "PRESENT | MISSING | VALUE_MISSING",
        "value": null
    }},

    "best_before": {{
        "status": "PRESENT | MISSING | VALUE_MISSING",
        "value": null
    }},

    "customer_care": {{
        "status": "PRESENT | MISSING | VALUE_MISSING",
        "value": null
    }},

    "country_of_origin": {{
        "status": "PRESENT | MISSING | VALUE_MISSING",
        "value": null
    }}
}}
"""
)


# --------------------------------------------------
# OCR helpers
# --------------------------------------------------

def group_into_lines(ocr_data, y_threshold=15, mode=None):
    selected_mode = OCR_LAYOUT_MODE if mode is None else mode
    return _group_into_lines(ocr_data, mode=selected_mode, y_threshold=y_threshold)


def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\bRs\.?\b", "INR", text, flags=re.IGNORECASE)
    return text.strip()


# --------------------------------------------------
# JSON Parsing + Pydantic Validation
# --------------------------------------------------

_JSON_DECODER = json.JSONDecoder()


def parse_llm_entities(response_text: str) -> CommodityEntities:
    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("LLM returned an empty response.")

    start = response_text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in LLM response.")

    payload, _ = _JSON_DECODER.raw_decode(response_text, start)

    if not isinstance(payload, dict):
        raise ValueError("LLM JSON payload must be an object.")

    return CommodityEntities.model_validate(payload)


def _is_timeout_error(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    return "timeout" in name or "timed out" in message or "timeout" in message


# --------------------------------------------------
# Call Qwen with Pydantic validation & bounded retries
# --------------------------------------------------

def extract_structured_data(
    cleaned_text: str,
    max_retries: Optional[int] = None,
    llm_chain=None
) -> dict:
    retries = LLM_MAX_RETRIES if max_retries is None else max(0, max_retries)
    chain = llm_chain if llm_chain is not None else get_chain()

    retry_feedback = ""
    last_error = None

    for attempt in range(retries + 1):
        logger.info(
            "Calling LLM (%s), attempt %d/%d (%d chars)...",
            LLM_MODEL,
            attempt + 1,
            retries + 1,
            len(cleaned_text),
        )
        t_llm = time.perf_counter()
        try:
            response = chain.invoke({
                "ocr_text": cleaned_text,
                "retry_feedback": retry_feedback
            })
        except LLMExtractionError:
            raise
        except Exception as exc:
            if _is_timeout_error(exc):
                raise LLMTimeoutError(
                    f"LLM request timed out after {LLM_TIMEOUT_SECONDS}s."
                ) from exc
            raise LLMExtractionError(
                f"LLM service error: {exc}"
            ) from exc

        logger.info("LLM responded in %.2fs.", time.perf_counter() - t_llm)
        response_text = response.content if hasattr(response, "content") else str(response)

        try:
            validated = parse_llm_entities(response_text)
            return validated.model_dump()
        except (ValueError, json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            logger.warning(
                "LLM output validation failed on attempt %d/%d: %s",
                attempt + 1,
                retries + 1,
                exc
            )
            retry_feedback = (
                f"\nYour previous output was invalid ({exc}). "
                "Respond ONLY with a single valid JSON object matching the exact schema.\n"
            )

    raise LLMExtractionError(
        f"LLM returned invalid structured output after {retries + 1} attempts: {last_error}"
    )


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def extract_text(image_bytes, preprocess_steps=None, layout_mode=None):
    # Fail fast if LLM credentials/config are missing before running slow OCR
    get_chain()

    steps = OCR_PREPROCESSING_STEPS if preprocess_steps is None else list(preprocess_steps)
    mode = OCR_LAYOUT_MODE if layout_mode is None else layout_mode

    # 1. Convert image & optional OpenCV preprocessing
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_array = np.array(image)

    t_pre = time.perf_counter()
    if steps:
        image_array = apply_preprocessing(image_array, steps)
        logger.info("Preprocessing steps %s finished in %.2fs.", steps, time.perf_counter() - t_pre)
    preprocessing_s = time.perf_counter() - t_pre

    # 2. PaddleOCR
    logger.info("Running PaddleOCR on image %dx%d...", image_array.shape[1], image_array.shape[0])
    t_ocr = time.perf_counter()
    result = get_ocr().predict(image_array)
    ocr_s = time.perf_counter() - t_ocr
    logger.info("PaddleOCR finished in %.2fs.", ocr_s)

    ocr_data = []

    for res in result:
        texts = res["rec_texts"]
        scores = res["rec_scores"]
        polys = res["rec_polys"]

        for text, score, poly in zip(texts, scores, polys):
            if float(score) < 0.3:
                continue

            xs = poly[:, 0]
            ys = poly[:, 1]
            x1 = int(np.min(xs))
            y1 = int(np.min(ys))
            x2 = int(np.max(xs))
            y2 = int(np.max(ys))

            ocr_data.append({
                "text": text,
                "score": float(score),
                "x": x1,
                "y": y1,
                "x2": x2,
                "y2": y2,
                "height": max(1, y2 - y1),
                "poly": [[int(pt[0]), int(pt[1])] for pt in poly],
            })

    logger.info("OCR kept %d text segments (score >= 0.3).", len(ocr_data))

    # 3. Arrange OCR into lines (relative median height / multi-column)
    lines = group_into_lines(ocr_data, mode=mode)
    raw_text = "\n".join(lines)

    # 4. Clean OCR text
    cleaned_lines = [clean_text(line) for line in lines]
    cleaned_lines = [line for line in cleaned_lines if line]
    cleaned_text = "\n".join(cleaned_lines)

    # 5. LLM structured extraction
    t_llm = time.perf_counter()
    structured_data = extract_structured_data(cleaned_text)
    llm_s = time.perf_counter() - t_llm

    # 6. Deterministic Legal Metrology compliance check (no LLM)
    compliance_result = check_compliance(
        entities=structured_data,
        raw_text=raw_text,
        cleaned_text=cleaned_text,
    )

    # 7. Return everything (preserve existing top-level keys)
    return {
        "raw_text": raw_text,
        "cleaned_text": cleaned_text,
        "entities": structured_data,
        "compliance": compliance_result,
        "ocr_boxes": ocr_data,
        "image_size": {"width": int(image_array.shape[1]), "height": int(image_array.shape[0])},
        "timings": {
            "preprocessing_s": round(preprocessing_s, 4),
            "ocr_s": round(ocr_s, 4),
            "llm_s": round(llm_s, 4),
            "total_s": round(preprocessing_s + ocr_s + llm_s, 4),
        },
    }
