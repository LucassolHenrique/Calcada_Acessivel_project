"""Página de consulta e acompanhamento de protocolo com linha do tempo vertical."""

from __future__ import annotations

import html
from typing import Any

import cv2
import streamlit as st
from streamlit_folium import st_folium

from src.config import UPLOADS_DIR
from src.geo_utils import validate_coordinates
from src.map_builder import build_location_picker_map
from src.ui import copy, layout
from src.ui.components import (
    category_chips_html,
    get_database,
    render_empty_state,
    render_status_badge,
)


def _render_timeline(occ: dict[str, Any]) -> None:
    status = occ.get("review_status", "pendente")
    created_br = copy.format_datetime_br(occ.get("created_at"))
    reviewed_br = copy.format_datetime_br(occ.get("reviewed_at"))

    steps: list[tuple[str, str, str]] = [
        ("is-done", "Relato recebido", f"Registrado em {created_br}"),
    ]

    if status == "pendente":
        steps.append(
            ("is-current", "Em análise pela equipe", "Nossa equipe está conferindo a foto e as informações enviadas.")
        )
        steps.append(("", "Conclusão", "Aguardando confirmação para publicação definitiva no mapa."))
    elif status == "auto_aprovado":
        steps.append(("is-done", "Verificação concluída", "Análise automática com alta confiabilidade."))
        steps.append(("is-done", "Confirmado no mapa", f"Disponível no mapa público desde {created_br}."))
    elif status == "aprovado":
        steps.append(("is-done", "Revisado pela equipe", f"Confirmado em {reviewed_br}."))
        steps.append(("is-done", "Confirmado no mapa", "Problema validado e visível no mapa público."))
    elif status == "corrigido":
        steps.append(("is-done", "Revisado pela equipe", f"Classificação ajustada em {reviewed_br}."))
        steps.append(("is-done", "Confirmado no mapa", "Problema validado e visível no mapa público."))
    elif status == "rejeitado":
        steps.append(("is-done", "Revisado pela equipe", f"Avaliado em {reviewed_br}."))
        steps.append(("is-danger", "Descartado", "A equipe não confirmou um problema de acessibilidade nesta foto."))
    else:
        steps.append(("is-done", "Sem problemas identificados", f"Avaliado em {created_br}."))

    items_html = []
    for cls, title, meta in steps:
        items_html.append(
            f'<div class="ca-timeline-step {cls}">'
            f'<span class="ca-timeline-dot" aria-hidden="true"></span>'
            f'<div class="ca-timeline-title">{html.escape(title)}</div>'
            f'<div class="ca-timeline-meta">{html.escape(meta)}</div>'
            f"</div>"
        )
    st.html(f'<div class="ca-timeline">{"".join(items_html)}</div>')


def render() -> None:
    layout.breadcrumb(["Início", "Acompanhar"])
    layout.page_title(copy.TRACK_PAGE_TITLE, copy.TRACK_PAGE_SUBTITLE)

    prefill = st.session_state.pop("track_protocol_prefill", None)
    if prefill:
        st.session_state["track_protocol_query"] = str(prefill)

    with st.form("ca_track_form", clear_on_submit=False):
        c_in, c_btn = st.columns([3.5, 1.1], vertical_alignment="bottom")
        with c_in:
            raw_query = st.text_input(
                copy.TRACK_INPUT_LABEL,
                value=st.session_state.get("track_protocol_query", ""),
                placeholder=copy.TRACK_INPUT_PLACEHOLDER,
                key="track_protocol_input",
            )
        with c_btn:
            submitted = st.form_submit_button("Consultar", type="primary", use_container_width=True)

    if submitted:
        st.session_state["track_protocol_query"] = raw_query.strip()

    active_query = st.session_state.get("track_protocol_query", "").strip()
    if not active_query:
        render_empty_state(
            "Consulte o andamento do seu relato",
            "Digite o código recebido ao final do envio (por exemplo, CA-2026-000001 ou apenas 1).",
            icon="⌕",
        )
        return

    occ_id = copy.parse_protocol_id(active_query)
    if occ_id is None:
        render_empty_state(copy.TRACK_NOT_FOUND_TITLE, copy.TRACK_NOT_FOUND_BODY, icon="!")
        return

    db = get_database()
    occ = db.get_occurrence(occ_id)
    if occ is None:
        render_empty_state(copy.TRACK_NOT_FOUND_TITLE, copy.TRACK_NOT_FOUND_BODY, icon="!")
        return

    protocol_code = copy.format_protocol(occ["id"], occ.get("created_at"))
    cats = [
        d.get("corrected_category") or d.get("category")
        for d in occ.get("detections", [])
        if (d.get("corrected_category") or d.get("category")) not in (None, "", "nenhum")
    ]
    status_badge = render_status_badge(occ.get("review_status", ""))
    address = occ.get("address_note") or "Porto Alegre, RS"

    with st.container(border=True):
        st.html(
            f"""
            <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;margin-bottom:8px;">
                <span class="ca-mono" style="font-size:1.35rem;font-weight:700;color:#071D41;">{html.escape(protocol_code)}</span>
                {status_badge}
            </div>
            {category_chips_html(cats)}
            <div style="font-size:0.95rem;color:#333333;margin-top:6px;">
                <strong>Local:</strong> {html.escape(address)}
            </div>
            """
        )

        col_left, col_right = st.columns([1.15, 1.0], gap="large")
        with col_left:
            st.markdown("#### Andamento")
            _render_timeline(occ)

            if occ.get("reviewer_notes"):
                st.html(
                    f'<div class="ca-info-box"><strong>Observação da equipe:</strong> '
                    f'{html.escape(str(occ["reviewer_notes"]))}</div>'
                )

        with col_right:
            img_name = occ.get("annotated_filename") or occ.get("image_filename")
            img_path = (UPLOADS_DIR / img_name) if img_name else None
            if img_path and img_path.exists():
                bgr = cv2.imread(str(img_path))
                if bgr is not None:
                    st.image(
                        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                        caption=f"Foto registrada no protocolo {protocol_code}",
                        use_container_width=True,
                    )

            if validate_coordinates(occ.get("latitude"), occ.get("longitude")):
                mini_map = build_location_picker_map(
                    float(occ["latitude"]),
                    float(occ["longitude"]),
                    zoom=16,
                )
                st_folium(
                    mini_map,
                    height=220,
                    width=None,
                    returned_objects=[],
                    key=f"track_minimap_{occ['id']}",
                )
