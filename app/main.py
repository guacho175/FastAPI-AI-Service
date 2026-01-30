from dotenv import load_dotenv
import os
from pathlib import Path

# 🔴 FUERZA la carga del .env desde la raíz del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

from fastapi import FastAPI
from app.schemas import ParseRequest, ParseResponse
from app.gemini_client import gemini_parse

app = FastAPI(title="AI Service", version="1.0.0")

AI_PROVIDER = os.getenv("AI_PROVIDER", "gemini").lower()
CONF_THRESHOLD = float(os.getenv("AI_CONFIDENCE_THRESHOLD", 0.7))


@app.get("/health")
def health():
    return {
        "ok": True,
        "provider": AI_PROVIDER,
        "has_api_key": bool(os.getenv("GEMINI_API_KEY"))
    }


@app.post("/parse", response_model=ParseResponse)
def parse(req: ParseRequest):
    text = req.text.strip()

    if not text:
        return ParseResponse(
            intent="unknown",
            confidence=0.0,
            entities={},
            missing=[],
            suggested_next_step="fallback_buttons",
            reply_hint="¿Deseas agendar? Responde SI o NO."
        )

    result = gemini_parse(text)

    if result.confidence < CONF_THRESHOLD:
        result.suggested_next_step = "fallback_buttons"
        print("API_RESULT>>>", result.model_dump())


    return result
