"""Componentes visuais compartilhados (DSGov), recursos em cache e helpers de imagem."""

from __future__ import annotations

import html
import uuid
from typing import Any, Sequence

import cv2
import numpy as np
import streamlit as st

from src.config import CATEGORIES, CUSTOM_MODEL_PATH, UPLOADS_DIR
from src.database import OccurrenceDatabase
from src.detector import SidewalkDetector
from src.ui import copy


@st.cache_resource
def get_database() -> OccurrenceDatabase:
    return OccurrenceDatabase()


@st.cache_resource
def get_detector(mode: str, custom_model_exists: bool) -> SidewalkDetector:
    _ = custom_model_exists
    return SidewalkDetector(mode=mode, custom_model_path=CUSTOM_MODEL_PATH)


def decode_uploaded_image(raw_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def save_image_pair(
    original_bgr: np.ndarray,
    annotated_bgr: np.ndarray,
) -> tuple[str, str]:
    token = uuid.uuid4().hex[:12]
    orig_name = f"{token}_orig.jpg"
    ann_name = f"{token}_annotated.jpg"
    cv2.imwrite(str(UPLOADS_DIR / orig_name), original_bgr)
    cv2.imwrite(str(UPLOADS_DIR / ann_name), annotated_bgr)
    return orig_name, ann_name


def render_stepper(steps: Sequence[str], current_step: int) -> None:
    """Renderiza stepper horizontal de 3 passos (current_step é 1-indexado)."""
    parts: list[str] = []
    for idx, label in enumerate(steps, start=1):
        if idx < current_step:
            cls = "ca-step ca-step-done"
            num_txt = "✓"
        elif idx == current_step:
            cls = "ca-step ca-step-active"
            num_txt = str(idx)
        else:
            cls = "ca-step"
            num_txt = str(idx)

        parts.append(
            f'<div class="{cls}">'
            f'<span class="ca-step-circle" aria-hidden="true">{num_txt}</span>'
            f'<span class="ca-step-label">{html.escape(label)}</span>'
            f"</div>"
        )

    st.html(f'<div class="ca-stepper" role="navigation" aria-label="Etapas do relato">{"".join(parts)}</div>')


def render_stat_card(value: str | int, label: str, help_text: str = "") -> None:
    """Renderiza card de indicador numérico."""
    help_html = f'<div class="ca-stat-help">{html.escape(help_text)}</div>' if help_text else ""
    st.html(
        f"""
        <div class="ca-stat-card">
            <div class="ca-stat-value">{html.escape(str(value))}</div>
            <div class="ca-stat-label">{html.escape(label)}</div>
            {help_html}
        </div>
        """
    )


def render_status_badge(review_status: str, label_override: str | None = None) -> str:
    """Retorna o HTML de um badge de situação com texto (nunca só cor)."""
    label = label_override or copy.public_status_label(review_status)
    variant = copy.public_status_variant(review_status)
    return f'<span class="ca-badge ca-badge-{variant}">{html.escape(label)}</span>'


def category_chips_html(category_keys: Sequence[str]) -> str:
    """Retorna HTML dos chips de categoria usando sempre cores de CATEGORIES."""
    unique_keys = [k for k in dict.fromkeys(category_keys) if k and k != "nenhum"]
    if not unique_keys:
        return '<span class="ca-badge ca-badge-info">Sem problemas identificados</span>'

    chips: list[str] = []
    for key in unique_keys:
        spec = CATEGORIES.get(key)
        color = spec.color_hex if spec else "#1351B4"
        label = spec.label if spec else key
        chips.append(
            f'<span class="ca-chip">'
            f'<span class="ca-dot" style="background-color: {color};" aria-hidden="true"></span>'
            f'{html.escape(label)}'
            f"</span>"
        )
    return f'<div class="ca-chips-row">{"".join(chips)}</div>'


def render_category_chips(category_keys: Sequence[str]) -> None:
    """Renderiza chips coloridos de categorias no portal."""
    st.html(category_chips_html(category_keys))


def render_category_cards() -> None:
    """Renderiza os 3 cards de categorias com faixa superior de 4px (sem códigos CLS-0x)."""
    cols = st.columns(len(CATEGORIES), gap="medium")
    for col, spec in zip(cols, CATEGORIES.values()):
        with col:
            st.html(
                f"""
                <div class="ca-cat-card" style="border-top: 4px solid {spec.color_hex};">
                    <div class="ca-cat-title">
                        <span class="ca-dot" style="background-color: {spec.color_hex};" aria-hidden="true"></span>
                        <span>{html.escape(spec.label)}</span>
                    </div>
                    <div class="ca-cat-desc">{html.escape(spec.description)}</div>
                </div>
                """
            )


def render_empty_state(title: str, body: str, icon: str = "○") -> None:
    """Renderiza bloco visual padronizado de estado vazio."""
    st.html(
        f"""
        <div class="ca-empty">
            <div class="ca-empty-icon" aria-hidden="true">{html.escape(icon)}</div>
            <div class="ca-empty-title">{html.escape(title)}</div>
            <p class="ca-empty-body">{html.escape(body)}</p>
        </div>
        """
    )


def render_macvi_alerts(alerts: list[dict[str, Any]]) -> None:
    """Renderiza alertas técnicos MACVI (usado apenas na Área Restrita ou expander técnico)."""
    if not alerts:
        st.success("Nenhum alerta de incerteza ou inconsistência identificado pela camada MACVI.")
        return

    for alert in alerts:
        sev = alert.get("severity", "media")
        title = alert.get("title", "Alerta MACVI")
        detail = alert.get("detail", "")
        code = alert.get("code", "")
        msg = f"**[{code}] {title}** — {detail}"
        if sev == "alta":
            st.error(msg)
        elif sev == "media":
            st.warning(msg)
        else:
            st.info(msg)


def render_gemini_report_card(
    report: dict[str, Any],
    *,
    show_technical_validation: bool = False,
    show_protocol_code: bool = True,
) -> None:
    """Exibe o parecer técnico do Gemini no novo estilo DSGov."""
    risk = str(report.get("nivel_risco", "moderado")).lower()
    risk_map = {
        "baixo": ("Baixo", "success"),
        "moderado": ("Moderado", "warning"),
        "alto": ("Alto", "danger"),
        "critico": ("Crítico", "danger"),
    }
    risk_label, risk_variant = risk_map.get(risk, (risk.capitalize(), "info"))

    grupos = report.get("grupos_mais_afetados") or []
    grupos_str = ", ".join(str(g) for g in grupos) if grupos else "Pedestres em geral"

    validation_row = ""
    if show_technical_validation and report.get("validacao_macvi"):
        validation_row = (
            f'<div class="ca-gemini-row">'
            f'<strong>Validação técnica:</strong> {html.escape(str(report.get("validacao_macvi", "")))}'
            f"</div>"
        )

    st.html(
        f"""
        <div class="ca-gemini-card">
            <div class="ca-gemini-row">
                <strong>Nível de risco:</strong>&nbsp;
                <span class="ca-badge ca-badge-{risk_variant}">{html.escape(risk_label)}</span>
            </div>
            <div class="ca-gemini-row">
                <strong>Resumo:</strong> {html.escape(str(report.get("resumo_executivo", "")))}
            </div>
            <div class="ca-gemini-row">
                <strong>Grupos mais afetados:</strong> {html.escape(grupos_str)}
            </div>
            {validation_row}
            <div class="ca-gemini-row">
                <strong>Ação recomendada:</strong> {html.escape(str(report.get("acao_recomendada", "")))}
            </div>
        </div>
        """
    )
    if show_protocol_code and report.get("texto_protocolo_prefeitura"):
        st.markdown("**Texto pronto para o Protocolo 156:**")
        st.code(report.get("texto_protocolo_prefeitura", ""), language=None, wrap_lines=True)
