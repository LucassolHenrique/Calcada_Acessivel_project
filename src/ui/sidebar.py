"""Barra lateral de configuração do motor de inferência, MACVI e Google Gemini."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.config import CUSTOM_MODEL_PATH, MacviConfig
from src.gemini_advisor import AVAILABLE_GEMINI_MODELS, get_gemini_key_status


def render_sidebar() -> tuple[str, MacviConfig, dict[str, Any]]:
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-code">PAINEL DE CONTROLE // V1.0</div>
            <div class="sidebar-brand-title">Parâmetros do Pipeline</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    has_custom = CUSTOM_MODEL_PATH.exists()
    st.sidebar.markdown('<div class="sidebar-section-label">Motor de Inferência</div>', unsafe_allow_html=True)

    if has_custom:
        st.sidebar.success(f"Pesos customizados carregados: `{CUSTOM_MODEL_PATH.name}`")
    else:
        st.sidebar.info(
            "Pesos `models/best.pt` não encontrados. Operando em modo protótipo (YOLO base + OpenCV)."
        )

    selected_mode = "auto"

    st.sidebar.divider()
    st.sidebar.markdown('<div class="sidebar-section-label">Camada MACVI (Auditoria)</div>', unsafe_allow_html=True)

    min_conf = st.sidebar.slider(
        "Confiança mínima de detecção",
        min_value=0.10,
        max_value=0.80,
        value=0.25,
        step=0.05,
        help="Detecções abaixo deste limiar são descartadas.",
    )
    high_conf = st.sidebar.slider(
        "Limiar de aprovação automática",
        min_value=0.40,
        max_value=0.95,
        value=0.65,
        step=0.05,
        help="Detecções entre a confiança mínima e este valor entram na zona de incerteza MACVI.",
    )
    iou_conflict = st.sidebar.slider(
        "IoU para conflito inter-classe",
        min_value=0.25,
        max_value=0.85,
        value=0.50,
        step=0.05,
        help="Sobreposição mínima entre caixas de classes diferentes para disparar alerta de inconsistência.",
    )
    min_sharpness = st.sidebar.slider(
        "Nitidez mínima (Laplaciano)",
        min_value=10.0,
        max_value=150.0,
        value=55.0,
        step=5.0,
    )
    enable_tta = st.sidebar.checkbox(
        "Consistência sob espelhamento (TTA)",
        value=True,
        help="Reexecuta a inferência na imagem espelhada horizontalmente para detectar instabilidade.",
    )

    macvi_cfg = MacviConfig(
        min_detection_conf=min_conf,
        high_confidence_threshold=max(high_conf, min_conf + 0.05),
        iou_conflict_threshold=iou_conflict,
        min_sharpness_laplacian=min_sharpness,
        enable_tta_consistency=enable_tta,
    )

    st.sidebar.divider()
    st.sidebar.markdown('<div class="sidebar-section-label">Segunda IA // Google Gemini</div>', unsafe_allow_html=True)

    api_key_input = st.sidebar.text_input(
        "GEMINI_API_KEY (opcional)",
        type="password",
        placeholder="Informe sua chave ou use variável de ambiente",
    )
    cleaned_key = api_key_input.strip()
    key_status = get_gemini_key_status(cleaned_key)
    if key_status["configured"]:
        st.sidebar.success(key_status["message"])
        if key_status["format_warning"]:
            st.sidebar.warning(key_status["format_warning"])
    else:
        st.sidebar.warning(key_status["message"])

    gemini_model = st.sidebar.selectbox(
        "Modelo multimodal",
        options=AVAILABLE_GEMINI_MODELS,
        index=0,
    )
    auto_run_gemini = st.sidebar.checkbox(
        "Consultar Gemini automaticamente",
        value=False,
        disabled=not key_status["configured"],
        help="Quando ativo e com chave configurada, solicita laudo técnico logo após a análise local.",
    )
    gemini_cfg: dict[str, Any] = {
        "api_key": cleaned_key,
        "model": gemini_model,
        "auto_run": auto_run_gemini and key_status["configured"],
        "key_status": key_status,
    }

    st.sidebar.divider()
    st.sidebar.caption(
        "ODS 11 — Metas 11.2 e 11.7\n\n"
        "Stack: Python | Ultralytics YOLO | OpenCV | Google Gemini | Streamlit | SQLite | Folium | MACVI"
    )
    return selected_mode, macvi_cfg, gemini_cfg
