"""Autenticação simples da área restrita via st.secrets["admin"]["password"]."""

from __future__ import annotations

import hmac

import streamlit as st


def is_admin() -> bool:
    """Retorna True se o usuário atual estiver autenticado na área restrita."""
    return bool(st.session_state.get("is_admin", False))


def _get_configured_admin_password() -> str | None:
    """Retorna a senha configurada em st.secrets['admin']['password'], ou None se ausente."""
    try:
        admin_section = st.secrets["admin"]
        password = admin_section["password"]
        cleaned = str(password).strip()
        return cleaned if cleaned else None
    except Exception:
        return None


def verify_password(candidate: str) -> bool:
    """Compara a senha informada com a senha configurada usando tempo constante."""
    expected = _get_configured_admin_password()
    if not expected:
        return False
    return hmac.compare_digest(candidate, expected)


def logout() -> None:
    """Encerra a sessão da área restrita."""
    st.session_state["is_admin"] = False
    st.rerun()


def login_form() -> None:
    """Renderiza formulário de login centralizado para a área restrita."""
    configured_password = _get_configured_admin_password()
    if configured_password is None:
        st.warning(
            "Configure `.streamlit/secrets.toml` com a seção `[admin]` e a chave `password` "
            "para habilitar o acesso à área restrita. Consulte `.streamlit/secrets.toml.example`."
        )
        return

    with st.form("ca_admin_login_form", clear_on_submit=False):
        password_input = st.text_input(
            "Senha da equipe técnica",
            type="password",
            placeholder="Digite a senha de acesso",
            autocomplete="current-password",
        )
        submitted = st.form_submit_button("Entrar", type="primary", use_container_width=True)

    if submitted:
        if verify_password(password_input):
            st.session_state["is_admin"] = True
            st.rerun()
        else:
            st.error("Senha incorreta. Verifique com a equipe responsável e tente novamente.")
