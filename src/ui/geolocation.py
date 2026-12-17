"""Componentes e cache de geolocalização no navegador e busca de endereços."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.geo_utils import search_addresses


@st.cache_data(ttl=300, show_spinner=False)
def cached_search_addresses(query: str) -> list[dict[str, Any]]:
    return search_addresses(query, limit=6)


@st.cache_resource
def get_browser_geolocation_component() -> Any:
    """Registra componente client-side que solicita GPS real ao navegador."""
    html_markup = """
    <div class="geo-wrap">
        <button id="geo-btn" type="button">Usar minha localização (GPS do navegador)</button>
        <div id="geo-status" class="geo-status"></div>
    </div>
    """
    css_styles = """
    .geo-wrap {
        display: flex;
        flex-direction: column;
        gap: 0.35rem;
        margin: 0.15rem 0 0.45rem 0;
        font-family: 'Rawline', 'Raleway', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    #geo-btn {
        width: 100%;
        min-height: 40px;
        padding: 0 1.25rem;
        border-radius: 100em;
        border: 1.5px solid #1351B4;
        background: #FFFFFF;
        color: #1351B4;
        font-size: 0.9375rem;
        font-weight: 600;
        cursor: pointer;
        transition: border-color 0.15s ease, background-color 0.15s ease, color 0.15s ease;
    }
    #geo-btn:hover:not(:disabled) {
        border-color: #1351B4;
        background: #DBE8FB;
        color: #0C326F;
    }
    #geo-btn:focus-visible {
        outline: 4px dashed #C2850C;
        outline-offset: 4px;
    }
    #geo-btn:disabled {
        opacity: 0.65;
        cursor: wait;
    }
    .geo-status {
        font-size: 0.8125rem;
        color: #555555;
        min-height: 1rem;
    }
    """
    js_code = """
    export default function(component) {
        const { parentElement, setTriggerValue } = component;
        const btn = parentElement.querySelector('#geo-btn');
        const status = parentElement.querySelector('#geo-status');
        if (!btn || btn.dataset.bound === '1') {
            return;
        }
        btn.dataset.bound = '1';
        btn.addEventListener('click', () => {
            if (!navigator.geolocation) {
                const msg = 'Seu navegador não suporta geolocalização GPS.';
                status.textContent = msg;
                setTriggerValue('location', { error: msg, ts: Date.now() });
                return;
            }
            btn.disabled = true;
            status.textContent = 'Solicitando permissão de localização ao navegador...';
            navigator.geolocation.getCurrentPosition(
                (pos) => {
                    btn.disabled = false;
                    const lat = Number(pos.coords.latitude.toFixed(6));
                    const lon = Number(pos.coords.longitude.toFixed(6));
                    const accuracy = Math.round(pos.coords.accuracy || 0);
                    status.textContent = `GPS obtido (±${accuracy} m). Atualizando mapa...`;
                    setTriggerValue('location', { lat, lon, accuracy, ts: Date.now() });
                },
                (err) => {
                    btn.disabled = false;
                    let msg = 'Não foi possível obter a localização pelo navegador.';
                    if (err && err.code === 1) {
                        msg = 'Permissão de localização negada no navegador. Libere no ícone de cadeado da barra de endereço ou clique no mapa.';
                    } else if (err && err.code === 2) {
                        msg = 'Sinal de localização indisponível no dispositivo. Busque a rua acima ou clique no mapa.';
                    } else if (err && err.code === 3) {
                        msg = 'Tempo esgotado ao aguardar a localização do navegador.';
                    }
                    status.textContent = msg;
                    setTriggerValue('location', { error: msg, ts: Date.now() });
                },
                { enableHighAccuracy: true, timeout: 10000, maximumAge: 0 }
            );
        });
    }
    """
    return st.components.v2.component(
        "acessibilidade_browser_geolocation",
        html=html_markup,
        css=css_styles,
        js=js_code,
    )
