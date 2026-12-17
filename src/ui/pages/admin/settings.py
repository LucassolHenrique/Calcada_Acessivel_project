"""Área restrita — Configurações do pipeline MACVI, Gemini e dados de demonstração."""

from __future__ import annotations

import streamlit as st

from src.config import CUSTOM_MODEL_PATH
from src.database import OccurrenceDatabase
from src.gemini_advisor import AVAILABLE_GEMINI_MODELS
from src.ui import auth, layout, state
from src.ui.components import get_database


@st.dialog("Carregar dados de demonstração")
def _confirm_seed_dialog(db: OccurrenceDatabase) -> None:
    st.write(
        "Esta ação vai inserir **4 ocorrências demonstrativas** georreferenciadas em Porto Alegre (RS) "
        "no banco local (2 aprovadas automaticamente e 2 pendentes na fila de revisão)."
    )
    c_cancel, c_ok = st.columns(2)
    with c_cancel:
        if st.button("Cancelar", use_container_width=True, key="cancel_seed_demo"):
            st.rerun()
    with c_ok:
        if st.button("Confirmar carga", type="primary", use_container_width=True, key="confirm_seed_demo"):
            count = db.seed_demo_occurrences()
            st.session_state["_settings_toast"] = f"{count} ocorrências demonstrativas inseridas."
            st.rerun()


def render() -> None:
    if not auth.is_admin():
        st.warning("Acesso restrito. Faça login para continuar.")
        return

    pending_toast = st.session_state.pop("_settings_toast", None)
    if pending_toast:
        st.toast(pending_toast)

    layout.breadcrumb(["Início", "Área restrita", "Configurações"])
    layout.page_title(
        "Configurações",
        "Parâmetros de detecção e confiabilidade (MACVI), parecer por IA e dados de demonstração.",
    )

    macvi_cfg = state.get_macvi_config()
    gemini_cfg = state.get_gemini_config()
    db = get_database()

    # 1. Detecção e confiabilidade (MACVI)
    with st.container(border=True):
        st.markdown("### Detecção e confiabilidade (MACVI)")
        st.caption(
            "Os ajustes salvos aqui são persistidos em `data/settings.json` e aplicados a todas as novas análises."
        )

        c1, c2 = st.columns(2, gap="large")
        with c1:
            min_conf = st.slider(
                "Confiança mínima de detecção",
                min_value=0.10,
                max_value=0.80,
                value=float(macvi_cfg.min_detection_conf),
                step=0.05,
                help="Detecções abaixo deste limiar são descartadas antes da auditoria.",
            )
            high_conf = st.slider(
                "Limiar de aprovação automática",
                min_value=0.40,
                max_value=0.95,
                value=float(macvi_cfg.high_confidence_threshold),
                step=0.05,
                help="Detecções entre a confiança mínima e este valor entram na zona de incerteza MACVI.",
            )
            iou_conflict = st.slider(
                "IoU para conflito inter-classe",
                min_value=0.25,
                max_value=0.85,
                value=float(macvi_cfg.iou_conflict_threshold),
                step=0.05,
                help="Sobreposição mínima (Intersection over Union) entre classes diferentes para disparar alerta.",
            )

        with c2:
            min_sharpness = st.slider(
                "Nitidez mínima (Laplaciano)",
                min_value=10.0,
                max_value=150.0,
                value=float(macvi_cfg.min_sharpness_laplacian),
                step=5.0,
                help="Variância mínima do operador Laplaciano para considerar a foto nítida.",
            )
            enable_tta = st.checkbox(
                "Consistência sob espelhamento (TTA)",
                value=bool(macvi_cfg.enable_tta_consistency),
                help="Reexecuta a inferência na imagem espelhada horizontalmente (Test-Time Augmentation) para detectar instabilidade.",
            )

    st.write("")

    # 2. Parecer por IA (Gemini) — SEM campo de input de chave
    with st.container(border=True):
        st.markdown("### Parecer por IA (Google Gemini)")
        key_status = gemini_cfg["key_status"]
        if key_status["configured"]:
            st.success(key_status["message"])
            if key_status.get("format_warning"):
                st.warning(key_status["format_warning"])
        else:
            st.warning(
                "Chave `GEMINI_API_KEY` não configurada. Defina em `.streamlit/secrets.toml` ou "
                "na variável de ambiente do servidor para habilitar o parecer automático."
            )

        g1, g2 = st.columns([1.2, 1.0], vertical_alignment="center")
        with g1:
            current_model_idx = (
                AVAILABLE_GEMINI_MODELS.index(gemini_cfg["model"])
                if gemini_cfg["model"] in AVAILABLE_GEMINI_MODELS
                else 0
            )
            selected_model = st.selectbox(
                "Modelo multimodal",
                options=AVAILABLE_GEMINI_MODELS,
                index=current_model_idx,
                help="Modelo usado para gerar o parecer técnico e o texto do protocolo 156.",
            )
        with g2:
            auto_run_gemini = st.toggle(
                "Gerar parecer automaticamente",
                value=bool(gemini_cfg["auto_run_pref"]),
                disabled=not key_status["configured"],
                help="Quando ativo e com chave configurada, gera o parecer técnico automaticamente ao analisar a foto.",
            )

    st.write("")
    b_save, b_reset = st.columns([1.5, 1.0])
    with b_save:
        if st.button("Salvar configurações", type="primary", use_container_width=True, key="btn_save_settings"):
            state.save_persisted_settings(
                macvi_dict={
                    "min_detection_conf": min_conf,
                    "high_confidence_threshold": max(high_conf, min_conf + 0.05),
                    "iou_conflict_threshold": iou_conflict,
                    "min_sharpness_laplacian": min_sharpness,
                    "enable_tta_consistency": enable_tta,
                },
                gemini_dict={
                    "model": selected_model,
                    "auto_run": auto_run_gemini,
                },
            )
            st.session_state["_settings_toast"] = "Configurações salvas em data/settings.json."
            st.rerun()

    with b_reset:
        if st.button("Restaurar padrões", use_container_width=True, key="btn_reset_settings"):
            state.reset_persisted_settings()
            st.session_state["_settings_toast"] = "Configurações padrão restauradas."
            st.rerun()

    st.write("")

    # 3. Modelo de detecção e Dados de demonstração
    col_model, col_demo = st.columns(2, gap="large")
    with col_model:
        with st.container(border=True):
            st.markdown("### Modelo de detecção")
            if CUSTOM_MODEL_PATH.exists():
                st.success(f"Pesos treinados carregados: `{CUSTOM_MODEL_PATH.name}`")
            else:
                st.info(
                    "Arquivo `models/best.pt` não encontrado. Operando em modo protótipo (YOLO base + OpenCV)."
                )

    with col_demo:
        with st.container(border=True):
            st.markdown("### Dados de demonstração")
            st.caption(
                "Insere 4 registros georreferenciados em Porto Alegre (RS) para testes do mapa e da fila de revisão."
            )
            if st.button("Carregar 4 exemplos em Porto Alegre", use_container_width=True, key="btn_seed_demo"):
                _confirm_seed_dialog(db)
