"""Área restrita — Fila de revisão humana (human-in-the-loop) alimentada pela MACVI."""

from __future__ import annotations

import html
from typing import Any

import cv2
import streamlit as st

from src.config import CATEGORIES, CATEGORY_KEYS, UPLOADS_DIR
from src.database import OccurrenceDatabase
from src.ui import auth, copy, layout
from src.ui.components import (
    get_database,
    render_empty_state,
    render_macvi_alerts,
)


@st.dialog("Confirmar rejeição (falso positivo)")
def _confirm_reject_dialog(db: OccurrenceDatabase, occ_id: int, reviewer_notes: str) -> None:
    st.write(
        f"Tem certeza de que deseja marcar o registro **#{occ_id}** como **falso positivo (Descartado)**? "
        "Ele deixará de aparecer nos filtros padrão do mapa público."
    )
    c_cancel, c_confirm = st.columns(2)
    with c_cancel:
        if st.button("Cancelar", use_container_width=True, key=f"cancel_rej_{occ_id}"):
            st.rerun()
    with c_confirm:
        if st.button(
            "Confirmar rejeição",
            type="primary",
            use_container_width=True,
            key=f"confirm_rej_{occ_id}",
        ):
            db.submit_human_review(occ_id, decision="rejeitado", reviewer_notes=reviewer_notes)
            st.session_state["_admin_toast"] = f"Ocorrência #{occ_id} rejeitada como falso positivo."
            st.rerun()


def render() -> None:
    if not auth.is_admin():
        st.warning("Acesso restrito. Faça login para continuar.")
        return

    pending_toast = st.session_state.pop("_admin_toast", None)
    if pending_toast:
        st.toast(pending_toast)

    layout.breadcrumb(["Início", "Área restrita", "Fila de revisão"])
    layout.page_title(
        "Fila de revisão",
        "Análise humana de registros com menor confiabilidade ou alertas de consistência (MACVI).",
    )

    db = get_database()
    pending = db.list_occurrences(only_pending_review=True)

    if not pending:
        render_empty_state(
            "Tudo revisado!",
            "Nenhuma ocorrência aguardando revisão humana no momento.",
            icon="✓",
        )
        pages = st.session_state.get("_pages") or {}
        if "admin_dashboard" in pages:
            _, c_btn, _ = st.columns([1.2, 1.4, 1.2])
            with c_btn:
                st.page_link(pages["admin_dashboard"], label="Ver painel", use_container_width=True)
        return

    c_count, c_sort = st.columns([2, 1.2], vertical_alignment="center")
    with c_count:
        st.markdown(f"**{len(pending)} ocorrência(s) aguardando revisão técnica**")
    with c_sort:
        sort_mode = st.selectbox(
            "Ordenar por",
            options=["Menor confiança primeiro", "Mais recentes primeiro", "Mais antigos primeiro"],
            index=0,
            key="admin_review_sort",
            help="Priorize os registros com menor Score MACVI para revisar primeiro os casos mais incertos.",
        )

    if sort_mode == "Menor confiança primeiro":
        pending = sorted(pending, key=lambda o: float(o.get("macvi_trust_score", 0.0)))
    elif sort_mode == "Mais antigos primeiro":
        pending = sorted(pending, key=lambda o: int(o["id"]))
    else:
        pending = sorted(pending, key=lambda o: int(o["id"]), reverse=True)

    for occ in pending:
        occ_id = occ["id"]
        protocol_code = copy.format_protocol(occ_id, occ.get("created_at"))
        date_br = copy.format_datetime_br(occ.get("created_at"))
        trust_pct = f"{float(occ.get('macvi_trust_score', 0.0)):.0%}"

        with st.container(border=True):
            st.html(
                f"""
                <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px;">
                    <div>
                        <span class="ca-mono" style="font-weight:700;color:#071D41;font-size:1.05rem;">{html.escape(protocol_code)}</span>
                        <span style="color:#555555;font-size:0.875rem;margin-left:8px;">ID #{occ_id} · {html.escape(date_br)}</span>
                    </div>
                    <span class="ca-badge ca-badge-warning">Score MACVI: {html.escape(trust_pct)}</span>
                </div>
                <div style="font-size:0.93rem;color:#333333;margin-bottom:12px;">
                    <strong>Local:</strong> {html.escape(occ.get('address_note') or 'Sem endereço informado')}
                </div>
                """
            )

            c_img, c_info = st.columns([1.0, 1.35], gap="large")
            with c_img:
                ann_file = occ.get("annotated_filename") or occ.get("image_filename")
                img_path = (UPLOADS_DIR / ann_file) if ann_file else None
                if img_path and img_path.exists():
                    img_bgr = cv2.imread(str(img_path))
                    if img_bgr is not None:
                        st.image(
                            cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                            caption=f"Imagem anotada ({protocol_code})",
                            use_container_width=True,
                        )
                else:
                    st.info("Registro demonstrativo sem arquivo de imagem anexado.")

                metrics: dict[str, Any] = occ.get("image_metrics") or {}
                if metrics:
                    st.caption(
                        f"Qualidade — Nitidez (Laplaciano): {metrics.get('sharpness', 0):.1f} | "
                        f"Brilho: {metrics.get('brightness', 0):.1f} | "
                        f"Contraste: {metrics.get('contrast', 0):.1f}"
                    )

            with c_info:
                st.markdown("**Alertas MACVI**")
                render_macvi_alerts(occ.get("macvi_alerts", []))

                g_occ = occ.get("gemini_report")
                if g_occ:
                    st.info(
                        f"**Parecer Gemini (Risco: {str(g_occ.get('nivel_risco', '')).upper()}):** "
                        f"{g_occ.get('validacao_macvi', '')}"
                    )

                st.markdown("**Detecções para conferência / correção**")
                corrections: dict[int, str] = {}
                option_keys = CATEGORY_KEYS + ["nenhum"]
                option_labels = {k: CATEGORIES[k].label for k in CATEGORY_KEYS}
                option_labels["nenhum"] = "Remover (falso positivo)"

                detections = occ.get("detections", [])
                if detections:
                    for idx, det in enumerate(detections, start=1):
                        det_id = det["id"]
                        default_cat = det.get("corrected_category") or det["category"]
                        default_idx = option_keys.index(default_cat) if default_cat in option_keys else 0
                        orig_label = (
                            CATEGORIES[det["category"]].label
                            if det["category"] in CATEGORIES
                            else det["category"]
                        )
                        chosen = st.selectbox(
                            f"Detecção #{idx} (original: {orig_label}, confiança: {det['confidence']:.0%})",
                            options=option_keys,
                            index=default_idx,
                            format_func=lambda k: option_labels[k],
                            key=f"rev_det_{occ_id}_{det_id}",
                            help="Selecione a categoria correta ou marque como falso positivo.",
                        )
                        corrections[det_id] = chosen
                else:
                    st.caption("Registro enviado sem detecções automáticas para revisão manual.")

                reviewer_notes = st.text_input(
                    "Observação do revisor",
                    placeholder="Ex.: Confirmado desnível de ~4 cm na placa de concreto.",
                    key=f"rev_note_{occ_id}",
                    help="Esta observação fica visível para o cidadão na consulta de protocolo.",
                )

                b1, b2, b3 = st.columns(3)
                with b1:
                    if st.button(
                        "Aprovar como está",
                        key=f"btn_ok_{occ_id}",
                        type="primary",
                        use_container_width=True,
                    ):
                        db.submit_human_review(
                            occ_id,
                            decision="aprovado",
                            reviewer_notes=reviewer_notes,
                        )
                        st.session_state["_admin_toast"] = f"Ocorrência #{occ_id} aprovada."
                        st.rerun()

                with b2:
                    if st.button(
                        "Salvar correções",
                        key=f"btn_fix_{occ_id}",
                        use_container_width=True,
                    ):
                        db.submit_human_review(
                            occ_id,
                            decision="corrigido",
                            reviewer_notes=reviewer_notes,
                            category_corrections=corrections,
                        )
                        st.session_state["_admin_toast"] = f"Correções da ocorrência #{occ_id} salvas."
                        st.rerun()

                with b3:
                    if st.button(
                        "Rejeitar (Falso Positivo)",
                        key=f"btn_rej_{occ_id}",
                        use_container_width=True,
                    ):
                        _confirm_reject_dialog(db, occ_id, reviewer_notes)
