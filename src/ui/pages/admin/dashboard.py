"""Área restrita — Painel gerencial com gráficos Altair e exportação CSV/GeoJSON."""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from src.config import CATEGORIES, CATEGORY_KEYS
from src.geo_utils import occurrences_to_geojson
from src.ui import auth, copy, layout
from src.ui.components import get_database, render_empty_state


def render() -> None:
    if not auth.is_admin():
        st.warning("Acesso restrito. Faça login para continuar.")
        return

    layout.breadcrumb(["Início", "Área restrita", "Painel & dados"])
    layout.page_title(
        "Painel & dados",
        "Indicadores operacionais, distribuição por categoria e exportação em CSV e GeoJSON.",
    )

    db = get_database()
    stats = db.get_summary_metrics()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total", stats["total_occurrences"])
    c2.metric("Auto-aprovadas", stats["auto_approved"])
    c3.metric("Em revisão", stats["pending_review"])
    c4.metric("Revisadas", stats["reviewed_count"])
    c5.metric(
        "Confiabilidade média",
        f"{stats['avg_trust_score']:.0%}",
        help="Média do Score MACVI nas ocorrências registradas.",
    )

    st.write("")
    all_occ = db.list_occurrences(limit=2000)

    col_charts, col_export = st.columns([1.6, 1.0], gap="large")

    with col_charts:
        with st.container(border=True):
            st.markdown("#### Problemas válidos por categoria")
            labels = [CATEGORIES[k].label for k in CATEGORY_KEYS]
            colors = [CATEGORIES[k].color_hex for k in CATEGORY_KEYS]
            values = [int(stats["by_category"].get(k, 0)) for k in CATEGORY_KEYS]
            cat_df = pd.DataFrame({"Categoria": labels, "Quantidade": values})

            if sum(values) == 0:
                render_empty_state(
                    "Sem dados de categorias ainda",
                    "Registre uma ocorrência ou carregue os dados de demonstração em Configurações.",
                    icon="▤",
                )
            else:
                bars = (
                    alt.Chart(cat_df)
                    .mark_bar(cornerRadiusEnd=4, height=34)
                    .encode(
                        x=alt.X("Quantidade:Q", title=None, axis=alt.Axis(tickMinStep=1)),
                        y=alt.Y(
                            "Categoria:N",
                            sort="-x",
                            title=None,
                            axis=alt.Axis(labelLimit=200, labelFontSize=13),
                        ),
                        color=alt.Color(
                            "Categoria:N",
                            scale=alt.Scale(domain=labels, range=colors),
                            legend=None,
                        ),
                        tooltip=["Categoria:N", "Quantidade:Q"],
                    )
                )
                text = bars.mark_text(
                    align="left",
                    baseline="middle",
                    dx=6,
                    fontWeight="bold",
                    color="#333333",
                ).encode(text="Quantidade:Q")

                chart = (bars + text).properties(height=180).configure_view(strokeWidth=0)
                st.altair_chart(chart, use_container_width=True)

        st.write("")
        with st.container(border=True):
            st.markdown("#### Ocorrências por dia")
            if not all_occ:
                st.caption("Nenhuma ocorrência registrada para compor a série diária.")
            else:
                day_counts: dict[str, int] = {}
                for occ in all_occ:
                    day_str = copy.format_date_br(occ.get("created_at"))
                    if day_str != "—":
                        day_counts[day_str] = day_counts.get(day_str, 0) + 1
                day_df = pd.DataFrame(
                    [{"Dia": k, "Ocorrências": v} for k, v in day_counts.items()]
                )
                if not day_df.empty:
                    day_df["sort_dt"] = pd.to_datetime(day_df["Dia"], format="%d/%m/%Y", errors="coerce")
                    day_df = day_df.sort_values("sort_dt")
                    line_chart = (
                        alt.Chart(day_df)
                        .mark_line(point=True, color="#1351B4", strokeWidth=2.5)
                        .encode(
                            x=alt.X("Dia:N", sort=list(day_df["Dia"]), title=None),
                            y=alt.Y("Ocorrências:Q", title=None, axis=alt.Axis(tickMinStep=1)),
                            tooltip=["Dia:N", "Ocorrências:Q"],
                        )
                        .properties(height=210)
                        .configure_view(strokeWidth=0)
                    )
                    st.altair_chart(line_chart, use_container_width=True)

    with col_export:
        with st.container(border=True):
            st.markdown("#### Exportar dados")
            st.caption(
                "Baixe todos os registros georreferenciados em formato tabular (CSV) ou espacial (GeoJSON para QGIS)."
            )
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
                            "protocolo": copy.format_protocol(occ["id"], occ.get("created_at")),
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
                render_empty_state(
                    "Nenhum dado para exportar",
                    "Registre ocorrências ou carregue exemplos em Configurações.",
                    icon="⇩",
                )
