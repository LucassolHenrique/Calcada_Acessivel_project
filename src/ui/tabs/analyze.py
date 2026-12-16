"""Aba 1 — Ingestão de fotografia, georreferenciamento, inferência YOLO/MACVI e Gemini."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import time
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.config import (
    CATEGORIES,
    CUSTOM_MODEL_PATH,
    DEFAULT_MAP_CENTER,
    MACVI_STATUS_LABELS,
    MacviConfig,
)
from src.database import OccurrenceDatabase
from src.detector import annotate_image
from src.gemini_advisor import (
    DEFAULT_GEMINI_TIMEOUT_SECONDS,
    analyze_sidewalk_with_gemini,
    format_gemini_error,
)
from src.geo_utils import (
    extract_gps_from_image_bytes,
    reverse_geocode,
    validate_coordinates,
)
from src.macvi import MacviMonitor, evaluate_image_quality
from src.map_builder import build_location_picker_map
from src.ui.components import (
    decode_uploaded_image,
    get_detector,
    render_category_legend,
    render_gemini_report_card,
    render_macvi_alerts,
    render_section_header,
    save_image_pair,
)
from src.ui.geolocation import (
    cached_search_addresses,
    get_browser_geolocation_component,
)


def _init_location_state() -> None:
    """Inicializa coordenadas e estado de busca/GPS na sessão do Streamlit."""
    if "picker_lat" not in st.session_state:
        st.session_state["picker_lat"] = DEFAULT_MAP_CENTER[0]
        st.session_state["picker_lon"] = DEFAULT_MAP_CENTER[1]
        st.session_state["last_exif_hash"] = None
    if "selected_address_label" not in st.session_state:
        st.session_state["selected_address_label"] = ""
    if "location_feedback" not in st.session_state:
        st.session_state["location_feedback"] = None
    if "search_suggestions" not in st.session_state:
        st.session_state["search_suggestions"] = []
    if "last_search_query" not in st.session_state:
        st.session_state["last_search_query"] = ""
    if "last_picked_suggestion" not in st.session_state:
        st.session_state["last_picked_suggestion"] = None
    if "last_browser_geo_ts" not in st.session_state:
        st.session_state["last_browser_geo_ts"] = None


def _render_image_input() -> bytes | None:
    """Renderiza seletor de fonte (upload ou câmera) e retorna bytes da imagem."""
    with st.container(border=True):
        source_choice = st.radio(
            "Fonte da imagem",
            options=["Upload de arquivo (JPG / PNG / WEBP)", "Captura direta pela câmera"],
            horizontal=True,
        )

        if source_choice.startswith("Upload"):
            uploaded = st.file_uploader(
                "Selecione a fotografia da calçada",
                type=["jpg", "jpeg", "png", "webp"],
            )
            return uploaded.getvalue() if uploaded is not None else None

        camera_img = st.camera_input("Capturar imagem pela câmera")
        return camera_img.getvalue() if camera_img is not None else None


def _sync_uploaded_image_exif(uploaded_bytes: bytes | None) -> None:
    """Extrai GPS EXIF quando uma nova imagem é carregada e limpa análise anterior."""
    if uploaded_bytes is not None:
        img_hash = hashlib.sha256(uploaded_bytes).hexdigest()
        if st.session_state.get("last_exif_hash") != img_hash:
            exif_gps = extract_gps_from_image_bytes(uploaded_bytes)
            st.session_state["last_exif_hash"] = img_hash
            st.session_state["exif_detected"] = exif_gps is not None
            st.session_state.pop("last_analysis", None)
            if exif_gps is not None:
                st.session_state["picker_lat"], st.session_state["picker_lon"] = exif_gps
                resolved_addr = reverse_geocode(*exif_gps)
                if resolved_addr:
                    st.session_state["selected_address_label"] = resolved_addr
                    st.session_state["location_feedback"] = (
                        "success",
                        f"Localização da foto identificada: {resolved_addr}",
                    )
    else:
        st.session_state["last_exif_hash"] = None
        st.session_state["exif_detected"] = False
        st.session_state.pop("last_analysis", None)


def _render_location_picker() -> str:
    """Renderiza busca Nominatim, GPS do navegador e mapa interativo; retorna o rótulo do local."""
    render_section_header(
        "GEORREFERENCIAMENTO",
        "1. Localização da Ocorrência",
        "Pesquise a rua para ver opções em Porto Alegre, use o GPS do navegador ou clique no mapa.",
    )
    if st.session_state.get("exif_detected"):
        st.success("Localização extraída automaticamente dos metadados GPS da foto.")

    col_in, col_btn = st.columns([3.2, 1.1], vertical_alignment="bottom")
    search_query = col_in.text_input(
        "Pesquisar rua, bairro ou ponto de referência",
        key="address_search_input",
        placeholder="Ex.: Av. Borges de Medeiros, Parque Farroupilha...",
    )
    search_clicked = col_btn.button("Buscar", use_container_width=True)

    cleaned_query = search_query.strip()
    if search_clicked and not cleaned_query:
        st.session_state["location_feedback"] = (
            "warning",
            "Digite o nome da rua, bairro ou ponto de referência antes de buscar.",
        )
    elif not cleaned_query and st.session_state["last_search_query"]:
        st.session_state["last_search_query"] = ""
        st.session_state["search_suggestions"] = []
        st.session_state["last_picked_suggestion"] = None
        st.session_state.pop("address_suggestion_select", None)
    elif cleaned_query and (
        search_clicked or cleaned_query != st.session_state["last_search_query"]
    ):
        results = cached_search_addresses(cleaned_query)
        st.session_state["last_search_query"] = cleaned_query
        st.session_state["search_suggestions"] = results
        st.session_state["last_picked_suggestion"] = None
        st.session_state.pop("address_suggestion_select", None)
        if results:
            st.session_state["location_feedback"] = (
                "info",
                f"{len(results)} opção(ões) encontrada(s). Selecione a rua na lista abaixo.",
            )
        else:
            st.session_state["location_feedback"] = (
                "warning",
                f"Nenhuma rua ou local encontrado para '{cleaned_query}'. Tente incluir o bairro ou clique no mapa.",
            )

    suggestions = st.session_state.get("search_suggestions") or []
    if suggestions:
        option_labels = ["— Selecione a rua / local na lista —"] + [
            item["short_address"] for item in suggestions
        ]
        picked_idx = st.selectbox(
            f"Ruas e locais encontrados ({len(suggestions)})",
            options=list(range(len(option_labels))),
            format_func=lambda i: option_labels[i],
            key="address_suggestion_select",
        )
        if picked_idx > 0 and picked_idx != st.session_state.get("last_picked_suggestion"):
            chosen = suggestions[picked_idx - 1]
            st.session_state["picker_lat"] = chosen["latitude"]
            st.session_state["picker_lon"] = chosen["longitude"]
            st.session_state["selected_address_label"] = chosen["short_address"]
            st.session_state["exif_detected"] = False
            st.session_state["last_picked_suggestion"] = picked_idx
            st.session_state["location_feedback"] = (
                "success",
                f"Local selecionado no mapa: {chosen['short_address']}",
            )
            st.rerun()

    geo_component = get_browser_geolocation_component()
    geo_result = geo_component(
        key="browser_geo_btn",
        on_location_change=lambda: None,
    )
    geo_payload = geo_result.get("location") if geo_result else None
    if isinstance(geo_payload, dict) and geo_payload.get("ts") != st.session_state.get(
        "last_browser_geo_ts"
    ):
        st.session_state["last_browser_geo_ts"] = geo_payload.get("ts")
        if "error" in geo_payload:
            st.session_state["location_feedback"] = (
                "warning",
                str(geo_payload["error"]),
            )
        else:
            try:
                gps_lat = round(float(geo_payload["lat"]), 6)
                gps_lon = round(float(geo_payload["lon"]), 6)
                gps_acc = int(geo_payload.get("accuracy") or 0)
            except (KeyError, TypeError, ValueError):
                gps_lat = None
                gps_lon = None
                gps_acc = 0

            if gps_lat is not None and gps_lon is not None and validate_coordinates(
                gps_lat, gps_lon
            ):
                st.session_state["picker_lat"] = gps_lat
                st.session_state["picker_lon"] = gps_lon
                st.session_state["exif_detected"] = False
                st.session_state["search_suggestions"] = []
                st.session_state["last_picked_suggestion"] = None
                st.session_state.pop("address_suggestion_select", None)
                resolved_addr = reverse_geocode(gps_lat, gps_lon) or "Localização atual (GPS)"
                st.session_state["selected_address_label"] = resolved_addr
                acc_txt = f" (±{gps_acc} m)" if gps_acc > 0 else ""
                st.session_state["location_feedback"] = (
                    "success",
                    f"Localização GPS do navegador obtida{acc_txt}: {resolved_addr}",
                )
                st.rerun()

    feedback = st.session_state.get("location_feedback")
    if feedback:
        level, msg = feedback
        if level == "success":
            st.success(msg)
        elif level == "info":
            st.info(msg)
        else:
            st.warning(msg)

    lat_val = float(st.session_state["picker_lat"])
    lon_val = float(st.session_state["picker_lon"])
    picker_map = build_location_picker_map(lat_val, lon_val)
    picker_state = st_folium(
        picker_map,
        height=300,
        width=None,
        key="location_picker_map",
        returned_objects=["last_clicked"],
    )
    if picker_state and picker_state.get("last_clicked"):
        clicked = picker_state["last_clicked"]
        new_lat = round(float(clicked["lat"]), 6)
        new_lon = round(float(clicked["lng"]), 6)
        if abs(new_lat - lat_val) > 1e-6 or abs(new_lon - lon_val) > 1e-6:
            st.session_state["picker_lat"] = new_lat
            st.session_state["picker_lon"] = new_lon
            st.session_state["exif_detected"] = False
            clicked_addr = reverse_geocode(new_lat, new_lon)
            if clicked_addr:
                st.session_state["selected_address_label"] = clicked_addr
                st.session_state["location_feedback"] = (
                    "success",
                    f"Ponto ajustado no mapa: {clicked_addr}",
                )
            else:
                st.session_state["location_feedback"] = (
                    "info",
                    "Ponto ajustado diretamente no mapa.",
                )
            st.rerun()

    address_note = st.session_state.get("selected_address_label") or cleaned_query
    st.caption(
        f"Local marcado no mapa: {address_note or 'Porto Alegre, RS'} (clique no mapa para ajustar)"
    )
    return address_note


def _run_local_analysis(
    image_bgr: np.ndarray,
    mode: str,
    macvi_cfg: MacviConfig,
    gemini_cfg: dict[str, Any],
    address_note: str,
) -> dict[str, Any]:
    """Executa detecção YOLO/OpenCV, auditoria MACVI e (se ativo) consulta automática ao Gemini."""
    detector = get_detector(mode, CUSTOM_MODEL_PATH.exists())
    outcome = detector.detect(
        image_bgr,
        conf_threshold=macvi_cfg.min_detection_conf,
        run_tta_flip=macvi_cfg.enable_tta_consistency,
    )
    image_metrics = evaluate_image_quality(image_bgr)
    monitor = MacviMonitor(macvi_cfg)
    macvi_report = monitor.evaluate(
        detections=outcome.detections,
        image_shape=image_bgr.shape[:2],
        image_metrics=image_metrics,
        flipped_detections=outcome.flipped_detections,
    )
    annotated_bgr = annotate_image(image_bgr, outcome.detections)
    gemini_report_dict: dict[str, Any] | None = None
    gemini_error_msg: str | None = None
    gemini_meta: dict[str, Any] | None = None

    if gemini_cfg["auto_run"]:
        if not gemini_cfg["key_status"]["configured"]:
            gemini_error_msg = gemini_cfg["key_status"]["message"]
        else:
            t0 = time.perf_counter()
            with st.spinner("Consultando segunda opinião multimodal no Google Gemini..."):
                try:
                    g_res = analyze_sidewalk_with_gemini(
                        image_bgr=image_bgr,
                        detections=outcome.detections,
                        macvi_report=macvi_report,
                        address_note=address_note,
                        latitude=st.session_state["picker_lat"],
                        longitude=st.session_state["picker_lon"],
                        api_key=gemini_cfg["api_key"] or None,
                        model=gemini_cfg["model"],
                        timeout_seconds=DEFAULT_GEMINI_TIMEOUT_SECONDS,
                    )
                    gemini_report_dict = g_res.model_dump()
                    gemini_meta = {
                        "model": gemini_cfg["model"],
                        "elapsed": time.perf_counter() - t0,
                    }
                except Exception as exc:
                    gemini_error_msg = format_gemini_error(exc)

    return {
        "original_bgr": image_bgr,
        "annotated_bgr": annotated_bgr,
        "outcome": outcome,
        "macvi_report": macvi_report,
        "gemini_report": gemini_report_dict,
        "gemini_error": gemini_error_msg,
        "gemini_meta": gemini_meta,
        "saved_id": None,
    }


def _render_gemini_section(
    analysis: dict[str, Any],
    gemini_cfg: dict[str, Any],
    address_note: str,
) -> None:
    """Renderiza botão sob demanda, progresso e resultado do laudo Google Gemini."""
    outcome = analysis["outcome"]
    macvi_report = analysis["macvi_report"]

    st.divider()
    render_section_header(
        "AUDITORIA MULTIMODAL",
        "Segunda Opinião & Protocolo 156 (Google Gemini)",
    )
    key_status = gemini_cfg["key_status"]

    if not key_status["configured"]:
        st.warning(
            "Sem GEMINI_API_KEY configurada — nenhuma requisição será enviada ao Google Gemini. "
            "Informe sua chave do Google AI Studio na barra lateral para habilitar o laudo técnico."
        )
    else:
        if key_status["format_warning"]:
            st.warning(key_status["format_warning"])

        btn_label = (
            "Gerar laudo técnico e Protocolo 156 com Gemini"
            if analysis.get("gemini_report") is None
            else "Atualizar laudo técnico com Gemini"
        )
        if st.button(btn_label, key="btn_run_gemini", use_container_width=True):
            t0 = time.perf_counter()
            timeout_s = DEFAULT_GEMINI_TIMEOUT_SECONDS
            with st.status(
                f"Enviando requisição multimodal para {gemini_cfg['model']}...",
                expanded=True,
            ) as status_box:
                st.write("1. Verificando GEMINI_API_KEY e preparando imagem + contexto MACVI...")
                timer_placeholder = st.empty()
                progress_bar = st.progress(0.0)
                try:
                    with ThreadPoolExecutor(max_workers=1) as executor:
                        future = executor.submit(
                            analyze_sidewalk_with_gemini,
                            image_bgr=analysis["original_bgr"],
                            detections=outcome.detections,
                            macvi_report=macvi_report,
                            address_note=address_note,
                            latitude=st.session_state["picker_lat"],
                            longitude=st.session_state["picker_lon"],
                            api_key=gemini_cfg["api_key"] or None,
                            model=gemini_cfg["model"],
                            timeout_seconds=timeout_s,
                        )
                        while not future.done():
                            elapsed_now = time.perf_counter() - t0
                            timer_placeholder.markdown(
                                f"<div class='mono' style='font-size:0.86rem;color:#38BDF8;'>"
                                f"Tempo decorrido: <strong>{elapsed_now:04.1f}s</strong> / {timeout_s:.0f}s "
                                f"— aguardando resposta de {html.escape(gemini_cfg['model'])}..."
                                f"</div>",
                                unsafe_allow_html=True,
                            )
                            progress_bar.progress(min(elapsed_now / timeout_s, 0.99))
                            time.sleep(0.15)
                        g_res = future.result()

                    elapsed = time.perf_counter() - t0
                    progress_bar.progress(1.0)
                    timer_placeholder.markdown(
                        f"<div class='mono' style='font-size:0.86rem;color:#34D399;'>"
                        f"Tempo total da requisição: <strong>{elapsed:.2f}s</strong>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    analysis["gemini_report"] = g_res.model_dump()
                    analysis["gemini_error"] = None
                    analysis["gemini_meta"] = {
                        "model": gemini_cfg["model"],
                        "elapsed": elapsed,
                    }
                    status_box.update(
                        label=f"Laudo técnico gerado com sucesso em {elapsed:.2f}s ({gemini_cfg['model']}).",
                        state="complete",
                        expanded=False,
                    )
                except Exception as exc:
                    elapsed = time.perf_counter() - t0
                    progress_bar.empty()
                    timer_placeholder.markdown(
                        f"<div class='mono' style='font-size:0.86rem;color:#FB7185;'>"
                        f"Requisição encerrada com erro após <strong>{elapsed:.2f}s</strong>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    err_msg = format_gemini_error(exc)
                    analysis["gemini_error"] = f"{err_msg} (tempo decorrido: {elapsed:.2f}s)"
                    analysis["gemini_meta"] = None
                    status_box.update(
                        label=f"Falha na requisição ao Google Gemini após {elapsed:.2f}s.",
                        state="error",
                        expanded=False,
                    )

    if analysis.get("gemini_error"):
        st.error(analysis["gemini_error"])
    elif analysis.get("gemini_report"):
        meta = analysis.get("gemini_meta") or {}
        if meta:
            st.success(
                f"Requisição ao Google Gemini concluída com sucesso "
                f"(modelo: {meta.get('model', gemini_cfg['model'])} | tempo: {meta.get('elapsed', 0.0):.1f}s)."
            )
        render_gemini_report_card(analysis["gemini_report"])
    elif key_status["configured"]:
        st.info(
            f"{key_status['message']} Clique no botão acima para enviar a requisição "
            "e gerar o laudo técnico + Protocolo 156."
        )


def _render_persistence_section(
    db: OccurrenceDatabase,
    analysis: dict[str, Any],
    address_note: str,
) -> None:
    """Renderiza botão de persistência da ocorrência no SQLite."""
    outcome = analysis["outcome"]
    macvi_report = analysis["macvi_report"]

    st.write("")
    if analysis["saved_id"] is None:
        if st.button("Registrar ocorrência no mapa e banco SQLite", type="primary", use_container_width=True):
            orig_file, ann_file = save_image_pair(
                analysis["original_bgr"],
                analysis["annotated_bgr"],
            )
            occ_id = db.save_occurrence(
                image_filename=orig_file,
                annotated_filename=ann_file,
                latitude=st.session_state["picker_lat"],
                longitude=st.session_state["picker_lon"],
                address_note=address_note,
                model_mode=outcome.active_mode,
                macvi_status=macvi_report.status,
                macvi_trust_score=macvi_report.trust_score,
                macvi_alerts=[a.to_dict() for a in macvi_report.alerts],
                image_metrics=macvi_report.image_metrics,
                detections=[d.to_dict() for d in outcome.detections],
                gemini_report=analysis.get("gemini_report"),
            )
            analysis["saved_id"] = occ_id
            if macvi_report.needs_human_review:
                st.warning(
                    f"Ocorrência #{occ_id} persistida e encaminhada para a Fila MACVI (Revisão Humana)."
                )
            else:
                st.success(f"Ocorrência #{occ_id} registrada com sucesso no mapa urbano.")
    else:
        st.success(f"Ocorrência já persistida no SQLite sob o ID #{analysis['saved_id']}.")


def _render_analysis_results(
    db: OccurrenceDatabase,
    analysis: dict[str, Any],
    gemini_cfg: dict[str, Any],
    address_note: str,
) -> None:
    """Exibe imagem anotada, métricas MACVI, tabela de detecções, seção Gemini e salvamento."""
    outcome = analysis["outcome"]
    macvi_report = analysis["macvi_report"]
    annotated_rgb = cv2.cvtColor(analysis["annotated_bgr"], cv2.COLOR_BGR2RGB)

    st.caption(outcome.mode_notice)
    st.image(
        annotated_rgb,
        caption=f"Saída anotada ({len(outcome.detections)} detecção(ões))",
        use_container_width=True,
    )

    short_macvi_status = {
        "aprovado_auto": "Confiável",
        "revisao_humana": "Revisão MACVI",
        "sem_ocorrencias": "Sem Alertas",
    }.get(macvi_report.status, MACVI_STATUS_LABELS.get(macvi_report.status, macvi_report.status))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Detecções", len(outcome.detections))
    m2.metric("Score MACVI", f"{macvi_report.trust_score:.0%}")
    m3.metric("Nitidez", f"{macvi_report.image_metrics.get('sharpness', 0):.0f}")
    m4.metric("Status", short_macvi_status)

    st.markdown(f"**Diagnóstico MACVI:** {macvi_report.summary}")
    render_macvi_alerts([a.to_dict() for a in macvi_report.alerts])

    if outcome.detections:
        det_rows = []
        for idx, det in enumerate(outcome.detections, start=1):
            spec = CATEGORIES.get(det.category)
            det_rows.append(
                {
                    "#": idx,
                    "Categoria": spec.label if spec else det.category,
                    "Confiança": f"{det.confidence:.1%}",
                    "Sinalizado MACVI": "Sim" if det.is_uncertain else "Não",
                    "Origem": det.source_label or outcome.active_mode,
                }
            )
        st.dataframe(pd.DataFrame(det_rows), use_container_width=True, hide_index=True)

    _render_gemini_section(analysis, gemini_cfg, address_note)
    _render_persistence_section(db, analysis, address_note)


def tab_analyze_photo(
    db: OccurrenceDatabase,
    mode: str,
    macvi_cfg: MacviConfig,
    gemini_cfg: dict[str, Any],
) -> None:
    render_section_header(
        "ETAPA 01 // TAXONOMIA & INGESTÃO",
        "Análise de Fotografia de Calçada",
        "Padronização em 3 classes de acessibilidade urbana com extração automática de GPS EXIF e auditoria MACVI.",
    )
    render_category_legend()
    st.write("")

    uploaded_bytes = _render_image_input()
    _init_location_state()
    _sync_uploaded_image_exif(uploaded_bytes)

    st.write("")
    col_loc, col_preview = st.columns([1.05, 1.35], gap="large")

    with col_loc:
        address_note = _render_location_picker()

    with col_preview:
        render_section_header(
            "INFERÊNCIA & AUDITORIA",
            "2. Detecção YOLO + Monitoramento MACVI",
            "Executa detecção de objetos, métricas de nitidez/brilho, validação TTA e pontuação de confiabilidade.",
        )
        if uploaded_bytes is None:
            st.info("Envie ou capture uma fotografia na seção acima para iniciar o pipeline de inferência.")
            return

        image_bgr = decode_uploaded_image(uploaded_bytes)
        if image_bgr is None:
            st.error("Não foi possível decodificar o arquivo de imagem enviado.")
            return

        if st.button("Executar análise de acessibilidade", type="primary", use_container_width=True):
            with st.spinner("Executando inferência e auditoria MACVI..."):
                st.session_state["last_analysis"] = _run_local_analysis(
                    image_bgr=image_bgr,
                    mode=mode,
                    macvi_cfg=macvi_cfg,
                    gemini_cfg=gemini_cfg,
                    address_note=address_note,
                )

        analysis = st.session_state.get("last_analysis")
        if not analysis:
            st.image(
                cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
                caption="Pré-visualização da imagem carregada",
                use_container_width=True,
            )
            return

        _render_analysis_results(db, analysis, gemini_cfg, address_note)
