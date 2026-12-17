"""Estado global da interface e persistência de configurações em data/settings.json."""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from src.config import DATA_DIR, MacviConfig, ensure_directories
from src.gemini_advisor import (
    AVAILABLE_GEMINI_MODELS,
    DEFAULT_GEMINI_MODEL,
    get_gemini_key_status,
)

SETTINGS_PATH = DATA_DIR / "settings.json"


def _default_settings_dict() -> dict[str, Any]:
    defaults = MacviConfig()
    return {
        "macvi": {
            "min_detection_conf": defaults.min_detection_conf,
            "high_confidence_threshold": defaults.high_confidence_threshold,
            "iou_conflict_threshold": defaults.iou_conflict_threshold,
            "min_sharpness_laplacian": defaults.min_sharpness_laplacian,
            "enable_tta_consistency": defaults.enable_tta_consistency,
        },
        "gemini": {
            "model": DEFAULT_GEMINI_MODEL,
            "auto_run": True,
        },
    }


def load_persisted_settings() -> dict[str, Any]:
    """Lê data/settings.json combinando com defaults seguros."""
    base = _default_settings_dict()
    if not SETTINGS_PATH.exists():
        return base
    try:
        raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            if isinstance(raw.get("macvi"), dict):
                base["macvi"].update(raw["macvi"])
            if isinstance(raw.get("gemini"), dict):
                base["gemini"].update(raw["gemini"])
    except (OSError, json.JSONDecodeError):
        return base
    return base


def save_persisted_settings(macvi_dict: dict[str, Any], gemini_dict: dict[str, Any]) -> None:
    """Salva configurações em data/settings.json e sincroniza session_state."""
    ensure_directories()
    min_conf = float(macvi_dict.get("min_detection_conf", 0.25))
    high_conf = max(float(macvi_dict.get("high_confidence_threshold", 0.65)), min_conf + 0.05)

    payload = {
        "macvi": {
            "min_detection_conf": round(min_conf, 2),
            "high_confidence_threshold": round(high_conf, 2),
            "iou_conflict_threshold": round(float(macvi_dict.get("iou_conflict_threshold", 0.50)), 2),
            "min_sharpness_laplacian": round(float(macvi_dict.get("min_sharpness_laplacian", 55.0)), 1),
            "enable_tta_consistency": bool(macvi_dict.get("enable_tta_consistency", True)),
        },
        "gemini": {
            "model": str(gemini_dict.get("model", DEFAULT_GEMINI_MODEL)),
            "auto_run": bool(gemini_dict.get("auto_run", True)),
        },
    }
    SETTINGS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    st.session_state["macvi_cfg"] = payload["macvi"]
    st.session_state["gemini_prefs"] = payload["gemini"]


def reset_persisted_settings() -> dict[str, Any]:
    """Restaura os valores padrão e persiste em data/settings.json."""
    defaults = _default_settings_dict()
    save_persisted_settings(defaults["macvi"], defaults["gemini"])
    return defaults


def _read_secret_gemini_key() -> str:
    """Lê GEMINI_API_KEY de st.secrets sem falhar caso secrets.toml não exista."""
    try:
        val = st.secrets.get("GEMINI_API_KEY", "")
        return str(val).strip() if val else ""
    except Exception:
        return ""


def get_macvi_config() -> MacviConfig:
    """Monta MacviConfig a partir de session_state / data/settings.json (ou defaults)."""
    persisted = load_persisted_settings()["macvi"]
    raw = st.session_state.get("macvi_cfg")
    if isinstance(raw, dict):
        merged = {**persisted, **raw}
    else:
        merged = persisted
        st.session_state["macvi_cfg"] = dict(merged)

    min_conf = float(merged.get("min_detection_conf", 0.25))
    high_conf = float(merged.get("high_confidence_threshold", 0.65))
    return MacviConfig(
        min_detection_conf=min_conf,
        high_confidence_threshold=max(high_conf, min_conf + 0.05),
        iou_conflict_threshold=float(merged.get("iou_conflict_threshold", 0.50)),
        min_sharpness_laplacian=float(merged.get("min_sharpness_laplacian", 55.0)),
        enable_tta_consistency=bool(merged.get("enable_tta_consistency", True)),
    )


def get_gemini_config() -> dict[str, Any]:
    """Retorna configuração efetiva do Gemini usando apenas st.secrets ou variável de ambiente."""
    persisted = load_persisted_settings()["gemini"]
    prefs = st.session_state.get("gemini_prefs")
    if isinstance(prefs, dict):
        merged = {**persisted, **prefs}
    else:
        merged = persisted
        st.session_state["gemini_prefs"] = dict(merged)

    model = str(merged.get("model", DEFAULT_GEMINI_MODEL))
    if model not in AVAILABLE_GEMINI_MODELS:
        model = DEFAULT_GEMINI_MODEL

    secret_key = _read_secret_gemini_key()
    key_status = get_gemini_key_status(secret_key or None)
    auto_run_pref = bool(merged.get("auto_run", True))

    return {
        "api_key": secret_key,
        "model": model,
        "auto_run": auto_run_pref and bool(key_status["configured"]),
        "auto_run_pref": auto_run_pref,
        "key_status": key_status,
    }


def get_inference_mode() -> str:
    """Retorna o modo padrão de inferência do detector."""
    return "auto"
