"""Aba 3 — Fila de revisão humana (human-in-the-loop) alimentada pela MACVI."""

from __future__ import annotations

import cv2
import streamlit as st

from src.config import CATEGORIES, CATEGORY_KEYS, UPLOADS_DIR
from src.database import OccurrenceDatabase
from src.ui.components import render_macvi_alerts, render_section_header


def tab_macvi_review_queue(db: OccurrenceDatabase) -> None:
    render_section_header(
        "HUMAN-IN-THE-LOOP // MACVI",
        "Fila de Revisão Humana de Casos Incertos",
        "Predições em zona de incerteza, conflitos inter-classe por IoU, imagens degradadas ou instabilidade sob TTA.",
    )

    pending = db.list_occurrences(only_pending_review=True)
    if not pending:
        st.success("Fila de revisão limpa. Nenhuma ocorrência pendente no momento.")
        return

    st.info(f"{len(pending)} ocorrência(s) aguardando auditoria humana.")

    for occ in pending:
        occ_id = occ["id"]
        header = (
            f"Ocorrência #{occ_id}  |  Score MACVI: {occ['macvi_trust_score']:.0%}  |  "
            f"{occ['address_note'] or 'Sem endereço informado'}"
        )
        with st.expander(header, expanded=True):
            c_img, c_info = st.columns([1.0, 1.35], gap="large")

            with c_img:
                ann_file = occ.get("annotated_filename")
                img_path = (UPLOADS_DIR / ann_file) if ann_file else None
                if img_path and img_path.exists():
                    img_bgr = cv2.imread(str(img_path))
                    if img_bgr is not None:
                        st.image(
                            cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                            caption=f"Imagem anotada (ID #{occ_id})",
                            use_container_width=True,
                        )
                else:
                    st.info("Registro demonstrativo sem arquivo de imagem anexado.")

                metrics = occ.get("image_metrics") or {}
                if metrics:
                    st.caption(
                        f"Métricas da imagem — Nitidez: {metrics.get('sharpness', 0):.1f} | "
                        f"Brilho: {metrics.get('brightness', 0):.1f} | "
                        f"Contraste: {metrics.get('contrast', 0):.1f}"
                    )

            with c_info:
                st.markdown("**Alertas registrados pela MACVI:**")
                render_macvi_alerts(occ.get("macvi_alerts", []))

                g_occ = occ.get("gemini_report")
                if g_occ:
                    st.info(
                        f"**Segunda opinião Gemini (Risco: {str(g_occ.get('nivel_risco', '')).upper()}):** "
                        f"{g_occ.get('validacao_macvi', '')}"
                    )

                st.markdown("**Detecções para conferência / correção:**")
                corrections: dict[int, str] = {}
                option_keys = CATEGORY_KEYS + ["nenhum"]
                option_labels = {k: CATEGORIES[k].label for k in CATEGORY_KEYS}
                option_labels["nenhum"] = "Remover (falso positivo)"

                for idx, det in enumerate(occ.get("detections", []), start=1):
                    det_id = det["id"]
                    default_cat = det.get("corrected_category") or det["category"]
                    default_idx = option_keys.index(default_cat) if default_cat in option_keys else 0
                    orig_label = (
                        CATEGORIES[det["category"]].label
                        if det["category"] in CATEGORIES
                        else det["category"]
                    )
                    chosen = st.selectbox(
                        f"Detecção #{idx} (original: {orig_label}, conf={det['confidence']:.0%})",
                        options=option_keys,
                        index=default_idx,
                        format_func=lambda k: option_labels[k],
                        key=f"rev_det_{occ_id}_{det_id}",
                    )
                    corrections[det_id] = chosen

                reviewer_notes = st.text_input(
                    "Observação técnica do avaliador",
                    placeholder="Ex.: Confirmado desnível de ~4 cm na placa de concreto.",
                    key=f"rev_note_{occ_id}",
                )

                b1, b2, b3 = st.columns(3)
                if b1.button("Aprovar como está", key=f"btn_ok_{occ_id}", type="primary", use_container_width=True):
                    db.submit_human_review(occ_id, decision="aprovado", reviewer_notes=reviewer_notes)
                    st.success(f"Ocorrência #{occ_id} aprovada.")
                    st.rerun()

                if b2.button("Salvar correções", key=f"btn_fix_{occ_id}", use_container_width=True):
                    db.submit_human_review(
                        occ_id,
                        decision="corrigido",
                        reviewer_notes=reviewer_notes,
                        category_corrections=corrections,
                    )
                    st.success(f"Correções da ocorrência #{occ_id} registradas.")
                    st.rerun()

                if b3.button("Rejeitar (Falso Positivo)", key=f"btn_rej_{occ_id}", use_container_width=True):
                    db.submit_human_review(occ_id, decision="rejeitado", reviewer_notes=reviewer_notes)
                    st.warning(f"Ocorrência #{occ_id} marcada como falso positivo.")
                    st.rerun()
