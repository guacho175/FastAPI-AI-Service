import os
import json
from google import genai
from app.schemas import ParseResponse


# ========= CONFIG =========

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise RuntimeError("❌ Falta GEMINI_API_KEY / GOOGLE_API_KEY en el entorno (.env no cargado).")

client = genai.Client(api_key=API_KEY)

# Allowlist (hardcodeado) para evitar que te metan cualquier string por env
ALLOWED_MODELS = {
    "gemini-2.5-flash": "gemini-2.5-flash",
    "gemini-2.5-pro": "gemini-2.5-pro",
    "gemini-2.0-flash": "gemini-2.0-flash",
    "gemini-2.0-flash-001": "gemini-2.0-flash-001",
}

DEFAULT_MODEL_KEY = "gemini-2.5-flash"

SYSTEM_PROMPT = (
    "Devuelve SOLO JSON válido, sin markdown ni texto extra.\n"
    "Formato exacto:\n"
    "{\"intent\":\"saludo|agendar|cancelar|reprogramar|confirmar|negar|unknown\","
    "\"confidence\":0.0,\"entities\":{},\"missing\":[],"
    "\"suggested_next_step\":\"greet|ask_date|ask_time|confirm_details|fallback_buttons\","
    "\"reply_hint\":\"string\"}\n"
    "REGLAS:\n"
    "- suggested_next_step SOLO puede ser: greet, ask_date, ask_time, confirm_details, fallback_buttons.\n"
    "- Si no estás seguro: intent=unknown, confidence=0.0, suggested_next_step=fallback_buttons.\n"
    "- NO inventes texto fuera del JSON."
)


def _get_model_try_order() -> list[str]:
    """
    Construye el orden de intento de modelos:
    1) GEMINI_MODEL (si es válido)
    2) GEMINI_MODEL_FALLBACKS (si son válidos)
    3) DEFAULT_MODEL_KEY (como último recurso)
    """
    primary = (os.getenv("GEMINI_MODEL") or DEFAULT_MODEL_KEY).strip()

    fallbacks_raw = os.getenv("GEMINI_MODEL_FALLBACKS", "").strip()
    fallbacks = [m.strip() for m in fallbacks_raw.split(",") if m.strip()]

    order_keys = [primary] + [m for m in fallbacks if m != primary]
    if DEFAULT_MODEL_KEY not in order_keys:
        order_keys.append(DEFAULT_MODEL_KEY)

    # filtra por allowlist
    return [ALLOWED_MODELS[k] for k in order_keys if k in ALLOWED_MODELS]


def _fallback() -> ParseResponse:
    return ParseResponse(
        intent="unknown",
        confidence=0.0,
        entities={},
        missing=[],
        suggested_next_step="fallback_buttons",
        reply_hint="¿Deseas agendar? Responde SI o NO."
    )


def gemini_parse(text: str) -> ParseResponse:
    prompt = f"{SYSTEM_PROMPT}\nUsuario: {text}"

    last_error = None
    for model_name in _get_model_try_order():
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "temperature": 0.0,
                    "max_output_tokens": 256,
                    "response_mime_type": "application/json",
                }
            )

            raw = (resp.text or "").strip()
            print(f"GEMINI_MODEL_USED>>> {model_name}")
            print("GEMINI_RAW>>>", raw)

            # Limpieza defensiva mínima
            start = raw.find("{")
            end = raw.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise ValueError("Respuesta no parece JSON completo")

            raw = raw[start:end + 1]

            data = json.loads(raw)

            return ParseResponse(
                intent=data.get("intent", "unknown"),
                confidence=float(data.get("confidence", 0.0)),
                entities=data.get("entities", {}) or {},
                missing=data.get("missing", []) or [],
                suggested_next_step=data.get("suggested_next_step", "fallback_buttons"),
                reply_hint=data.get("reply_hint", "¿Deseas agendar? Responde SI o NO.")
            )

        except Exception as e:
            last_error = e
            print(f"GEMINI_ERROR>>> model={model_name} err={type(e).__name__}: {e}")
            continue

    # Si todos fallan → fallback controlado
    return _fallback()
