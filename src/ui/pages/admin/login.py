"""Página de login da área restrita (equipe técnica)."""

from __future__ import annotations

import streamlit as st

from src.ui import auth, layout


def render() -> None:
    layout.breadcrumb(["Início", "Área restrita"])
    layout.page_title(
        "Área restrita da equipe técnica",
        "Acesso exclusivo para revisão de ocorrências, exportação de dados e ajustes do modelo.",
    )

    _, center_col, _ = st.columns([1, 1.4, 1])
    with center_col:
        with st.container(border=True):
            st.markdown("### Entrar na área restrita")
            st.caption(
                "Informe a senha configurada para acessar a fila de revisão, "
                "o painel gerencial e as configurações do sistema."
            )
            auth.login_form()
