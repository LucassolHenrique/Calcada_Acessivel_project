"""Aba 4 — Painel de indicadores consolidados e exportação CSV/GeoJSON."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import CATEGORIES, CATEGORY_KEYS
from src.database import OccurrenceDatabase
from src.geo_utils import occurrences_to_geojson
from src.ui.components import render_section_header


def tab_dashboard(db: OccurrenceDatabase) -> None:
    render_section_header(
        "TELEMETRIA & EXPORTAÇÃO",
        "Painel de Monitoramento e Dados",
        "Indicadores consolidados do banco SQLite, distribuição por categoria e exportação para SIG / QGIS.",
    )

    stats = db.get_summary_metrics()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total", stats["total_occurrences"])
    c2.metric("Auto-aprovadas", stats["auto_approved"])
    c3.metric("Fila MACVI", stats["pending_review"])
    c4.metric("Revisadas", stats["reviewed_count"])
    c5.metric("Score Médio", f"{stats['avg_trust_score']:.0%}")

    st.write("")
    col_chart, col_actions = st.columns([1.45, 1.0], gap="large")

    with col_chart:
        with st.container(border=True):
            st.markdown("##### Distribuição de ocorrências válidas por categoria")
            cat_counts = {
                CATEGORIES[k].label: stats["by_category"].get(k, 0) for k in CATEGORY_KEYS
            }
            chart_df = pd.DataFrame(
                {"Categoria": list(cat_counts.keys()), "Quantidade": list(cat_counts.values())}
            ).set_index("Categoria")
            st.bar_chart(chart_df, color="#38BDF8")

    with col_actions:
        with st.container(border=True):
            st.markdown("##### Exportação de Dados (CSV & GeoJSON)")
            all_occ = db.list_occurrences(limit=2000)

            if all_occ:
                flat_rows = []
                for occ in all_occ:
                    cats = [
                        d.get("corrected_category") or d.get("category")
                        for d in occ["detections"]
                        if (d.get("corrected_category") or d.get("category")) != "nenhum"
                    ]
                    flat_rows.append(
                        {
                            "id": occ["id"],
                            "created_at": occ["created_at"],
                            "latitude": occ["latitude"],
                            "longitude": occ["longitude"],
                            "address_note": occ["address_note"],
                            "categories": ";".join(cats),
                            "detection_count": len(cats),
                            "model_mode": occ["model_mode"],
                            "macvi_status": occ["macvi_status"],
                            "macvi_trust_score": occ["macvi_trust_score"],
                            "review_status": occ["review_status"],
                            "reviewer_notes": occ["reviewer_notes"],
                        }
                    )
                csv_bytes = pd.DataFrame(flat_rows).to_csv(index=False).encode("utf-8")
                geojson_bytes = json.dumps(
                    occurrences_to_geojson(all_occ),
                    ensure_ascii=False,
                    indent=2,
                ).encode("utf-8")

                st.download_button(
                    "Exportar CSV (.csv)",
                    data=csv_bytes,
                    file_name="ocorrencias_calcadas.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                st.download_button(
                    "Exportar GeoJSON (.geojson / QGIS)",
                    data=geojson_bytes,
                    file_name="ocorrencias_calcadas.geojson",
                    mime="application/geo+json",
                    use_container_width=True,
                )
            else:
                st.caption("Registre ou importe ocorrências para habilitar a exportação.")

            st.divider()
            st.markdown("##### Carga de Demonstração")
            st.caption("Insere 4 registros georreferenciados em Porto Alegre (RS) para testes do mapa e da fila MACVI.")
            if st.button("Carregar 4 exemplos em Porto Alegre", use_container_width=True):
                count = db.seed_demo_occurrences()
                st.success(f"{count} ocorrências demonstrativas inseridas no SQLite.")
                st.rerun()
