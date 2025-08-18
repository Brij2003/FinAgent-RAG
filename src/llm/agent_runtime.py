import json
import logging
from typing import Any, Dict, Optional


logger = logging.getLogger(__name__)


def _configure_client() -> Optional[Any]:
    # Reuse Gemini configuration from the existing client
    try:
        from src.llm.gemini_client import _configure_client as _cfg
    except Exception:
        return None
    return _cfg()


def llm_json_call(system_prompt: str, user_prompt: str, model_name: Optional[str] = None) -> Dict[str, Any]:
    """Call Gemini with a system and user prompt expecting strict JSON output.

    Returns a dict; empty dict if parsing fails or model is unavailable.
    """
    client = _configure_client()
    if client is None:
        return {}

    model = client.GenerativeModel(model_name or "gemini-1.5-flash")

    prompt = f"""
{system_prompt}

{user_prompt}

Return only strict JSON.
""".strip()

    try:
        resp = model.generate_content(prompt)
    except Exception as e:
        logger.warning("LLM JSON call failed: %s", e)
        return {}
    text = getattr(resp, "text", None) or (
        resp.candidates[0].content.parts[0].text if getattr(resp, "candidates", None) else ""
    )

    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    # Attempt best-effort JSON extraction
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(text[start : end + 1])
            if isinstance(data, dict):
                return data
        except Exception:
            return {}
    return {}


