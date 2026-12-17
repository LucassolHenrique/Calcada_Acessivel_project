"""Página de relato de problema em calçada — Wizard em 3 passos (Foto -> Local -> Resultado)."""

from __future__ import annotations

import hashlib
import html
import time
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.config import CATEGORIES, CUSTOM_MODEL_PATH, DEFAULT_MAP_CENTER
from src.detector import annotate_image
from src.models import Detection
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
from src.ui import copy, layout, state
from src.ui.components import (
    decode_uploaded_image,
    get_database,
    get_detector,
    render_category_chips,
    render_gemini_report_card,
    render_macvi_alerts,
    render_stepper,
    save_image_pair,
)
from src.ui.geolocation import (
    cached_search_addresses,
    get_browser_geolocation_component,
)


def _init_location_state() -> None:
    """Inicializa coordenadas e estado do wizard na sessão do Streamlit."""
    if "report_step" not in st.session_state:
        st.session_state["report_step"] = 1
    if "picker_lat" not in st.session_state:
        st.session_state["picker_lat"] = DEFAULT_MAP_CENTER[0]
        st.session_state["picker_lon"] = DEFAULT_MAP_CENTER[1]
        st.session_state["last_exif_hash"] = None
    if "selected_address_label" not in st.session_state:
        st.session_state["selected_address_label"] = ""
    if "report_reference_note" not in st.session_state:
        st.session_state["report_reference_note"] = ""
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


def _reset_wizard() -> None:
    """Limpa o estado do wizard para iniciar um novo relato."""
    for key in (
        "report_step",
        "report_image_bytes",
        "last_exif_hash",
        "exif_detected",
        "last_analysis",
        "report_reference_note",
        "location_feedback",
        "search_suggestions",
        "last_search_query",
        "last_picked_suggestion",
        "address_suggestion_select",
        "address_search_input",
    ):
        st.session_state.pop(key, None)
    st.session_state["report_step"] = 1


def _sync_uploaded_image_exif(uploaded_bytes: bytes | None) -> None:
    """Extrai GPS EXIF quando uma nova imagem é carregada e limpa análise anterior."""
    if uploaded_bytes is None:
        return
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
                    f"{copy.REPORT_EXIF_FOUND} ({resolved_addr})",
                )
            else:
                st.session_state["location_feedback"] = ("success", copy.REPORT_EXIF_FOUND)


def _render_location_picker() -> str:
    """Renderiza busca de endereço, GPS do navegador e mapa interativo."""
    st.caption(copy.REPORT_LOCATION_HELP)
    if st.session_state.get("exif_detected"):
        st.success(copy.REPORT_EXIF_FOUND)

    col_in, col_btn = st.columns([3.5, 1.0], vertical_alignment="bottom")
    search_query = col_in.text_input(
        "Buscar rua, bairro ou local",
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
                f"{len(results)} opção(ões) encontrada(s). Selecione o endereço na lista abaixo.",
            )
        else:
            st.session_state["location_feedback"] = (
                "warning",
                f"Nenhum local encontrado para '{cleaned_query}'. Tente incluir o bairro ou clique no mapa.",
            )

    suggestions = st.session_state.get("search_suggestions") or []
    if suggestions:
        option_labels = ["— Selecione o local na lista —"] + [
            item["short_address"] for item in suggestions
        ]
        picked_idx = st.selectbox(
            f"Locais encontrados ({len(suggestions)})",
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
                f"Local selecionado: {chosen['short_address']}",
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
                resolved_addr = reverse_geocode(gps_lat, gps_lon) or "Localização atual"
                st.session_state["selected_address_label"] = resolved_addr
                acc_txt = f" (±{gps_acc} m)" if gps_acc > 0 else ""
                st.session_state["location_feedback"] = (
                    "success",
                    f"Localização atual obtida{acc_txt}: {resolved_addr}",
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
        height=340,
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

    base_addr = st.session_state.get("selected_address_label") or cleaned_query
    st.caption(
        f"Local selecionado: {base_addr or 'Porto Alegre, RS'} (clique no mapa para ajustar)"
    )
    return base_addr


def _compose_full_address(base_addr: str, reference_note: str) -> str:
    base_clean = (base_addr or "").strip()
    ref_clean = (reference_note or "").strip()
    if base_clean and ref_clean:
        return f"{base_clean} — Ref.: {ref_clean}"
    return base_clean or ref_clean or "Porto Alegre, RS"


def _run_analysis_with_status(
    image_bgr: np.ndarray,
    address_note: str,
) -> dict[str, Any]:
    """Executa detecção, auditoria de confiabilidade e parecer (se ativo) com st.status."""
    mode = state.get_inference_mode()
    macvi_cfg = state.get_macvi_config()
    gemini_cfg = state.get_gemini_config()

    with st.status("Analisando sua foto…", expanded=True) as status_box:
        st.write("Verificando qualidade da imagem…")
        image_metrics = evaluate_image_quality(image_bgr)

        st.write("Identificando problemas…")
        detector = get_detector(mode, CUSTOM_MODEL_PATH.exists())
        outcome = detector.detect(
            image_bgr,
            conf_threshold=macvi_cfg.min_detection_conf,
            run_tta_flip=macvi_cfg.enable_tta_consistency,
        )

        st.write("Conferindo confiabilidade…")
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
            st.write("Gerando parecer…")
            t0 = time.perf_counter()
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
                # Se o Gemini identificou categorias na imagem e o detector local não detectou nada,
                # incorpora a identificação visual do Gemini como detecção complementar.
                gemini_cats = [
                    c for c in (gemini_report_dict.get("categorias_identificadas") or [])
                    if c in CATEGORIES
                ]
                if gemini_cats and not outcome.detections:
                    h, w = image_bgr.shape[:2]
                    for cat_key in dict.fromkeys(gemini_cats):
                        outcome.detections.append(
                            Detection(
                                category=cat_key,
                                confidence=0.80,
                                bbox=(w * 0.08, h * 0.08, w * 0.92, h * 0.92),
                                source_label="gemini_multimodal",
                                is_uncertain=False,
                            )
                        )
                    macvi_report = monitor.evaluate(
                        detections=outcome.detections,
                        image_shape=image_bgr.shape[:2],
                        image_metrics=image_metrics,
                        flipped_detections=outcome.flipped_detections,
                    )
                    annotated_bgr = annotate_image(image_bgr, outcome.detections)
            except Exception as exc:
                gemini_error_msg = format_gemini_error(exc)

        status_box.update(label="Análise concluída!", state="complete", expanded=False)

    return {
        "original_bgr": image_bgr,
        "annotated_bgr": annotated_bgr,
        "outcome": outcome,
        "macvi_report": macvi_report,
        "gemini_report": gemini_report_dict,
        "gemini_error": gemini_error_msg,
        "gemini_meta": gemini_meta,
        "address_note": address_note,
        "saved_id": None,
        "saved_protocol": None,
    }


def _persist_report(analysis: dict[str, Any], *, force_human_review: bool = False) -> None:
    """Salva o relato no banco e registra protocolo no estado da análise."""
    db = get_database()
    outcome = analysis["outcome"]
    macvi_report = analysis["macvi_report"]
    orig_file, ann_file = save_image_pair(
        analysis["original_bgr"],
        analysis["annotated_bgr"],
    )
    effective_macvi_status = "revisao_humana" if force_human_review else macvi_report.status
    occ_id = db.save_occurrence(
        image_filename=orig_file,
        annotated_filename=ann_file,
        latitude=st.session_state["picker_lat"],
        longitude=st.session_state["picker_lon"],
        address_note=analysis.get("address_note") or "Porto Alegre, RS",
        model_mode=outcome.active_mode,
        macvi_status=effective_macvi_status,
        macvi_trust_score=macvi_report.trust_score,
        macvi_alerts=[a.to_dict() for a in macvi_report.alerts],
        image_metrics=macvi_report.image_metrics,
        detections=[d.to_dict() for d in outcome.detections],
        gemini_report=analysis.get("gemini_report"),
    )
    analysis["saved_id"] = occ_id
    analysis["saved_protocol"] = copy.format_protocol(occ_id)


def _render_step_1_photo() -> None:
    st.markdown("### 1. Envie ou tire uma foto da calçada")
    source_choice = st.segmented_control(
        "Como deseja enviar a imagem?",
        options=[copy.REPORT_SOURCE_UPLOAD, copy.REPORT_SOURCE_CAMERA],
        default=copy.REPORT_SOURCE_UPLOAD,
        key="report_source_choice",
    )

    st.html(
        f'<div class="ca-info-box"><strong>Dica:</strong> {html.escape(copy.REPORT_PHOTO_TIP)}</div>'
    )

    new_bytes: bytes | None = None
    if source_choice == copy.REPORT_SOURCE_CAMERA:
        cam_img = st.camera_input(copy.REPORT_CAMERA_LABEL, key="report_camera_input")
        if cam_img is not None:
            new_bytes = cam_img.getvalue()
    else:
        uploaded = st.file_uploader(
            copy.REPORT_UPLOAD_LABEL,
            type=["jpg", "jpeg", "png", "webp"],
            key="report_file_uploader",
        )
        if uploaded is not None:
            new_bytes = uploaded.getvalue()

    if new_bytes is not None:
        st.session_state["report_image_bytes"] = new_bytes
        _sync_uploaded_image_exif(new_bytes)

    stored_bytes: bytes | None = st.session_state.get("report_image_bytes")
    if stored_bytes is not None:
        image_bgr = decode_uploaded_image(stored_bytes)
        if image_bgr is None:
            st.error("Não foi possível abrir esta imagem. Tente enviar outro arquivo JPG, PNG ou WEBP.")
            st.session_state.pop("report_image_bytes", None)
            stored_bytes = None
        else:
            if st.session_state.get("exif_detected"):
                st.success(copy.REPORT_EXIF_FOUND)
            st.image(
                cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
                caption="Prévia da foto selecionada para análise",
                use_container_width=True,
            )

    st.write("")
    _, next_col = st.columns([3, 1.2])
    with next_col:
        if st.button(
            copy.REPORT_NEXT_BTN,
            type="primary",
            disabled=stored_bytes is None,
            use_container_width=True,
            key="report_step1_next",
        ):
            st.session_state["report_step"] = 2
            st.rerun()


def _render_step_2_location() -> None:
    st.markdown("### 2. Confirme o local do problema")
    base_addr = _render_location_picker()

    reference_note = st.text_input(
        copy.REPORT_REFERENCE_LABEL,
        value=st.session_state.get("report_reference_note", ""),
        placeholder=copy.REPORT_REFERENCE_PLACEHOLDER,
        key="report_reference_input",
    )
    st.session_state["report_reference_note"] = reference_note

    st.write("")
    back_col, _, analyze_col = st.columns([1.2, 1.6, 1.4])
    with back_col:
        if st.button(copy.REPORT_BACK_BTN, use_container_width=True, key="report_step2_back"):
            st.session_state["report_step"] = 1
            st.rerun()

    with analyze_col:
        if st.button(
            copy.REPORT_ANALYZE_BTN,
            type="primary",
            use_container_width=True,
            key="report_step2_analyze",
        ):
            raw_bytes: bytes | None = st.session_state.get("report_image_bytes")
            if raw_bytes is None:
                st.error("Nenhuma foto selecionada. Volte ao passo 1 para enviar uma imagem.")
                return
            image_bgr = decode_uploaded_image(raw_bytes)
            if image_bgr is None:
                st.error("Não foi possível ler a imagem selecionada. Tente novamente no passo 1.")
                return
            full_address = _compose_full_address(base_addr, reference_note)
            st.session_state["last_analysis"] = _run_analysis_with_status(
                image_bgr=image_bgr,
                address_note=full_address,
            )
            st.session_state["report_step"] = 3
            st.rerun()


def _render_success_screen(analysis: dict[str, Any]) -> None:
    protocol_code = analysis["saved_protocol"]
    outcome = analysis["outcome"]
    gemini_report = analysis.get("gemini_report") or {}
    protocol_156_text = gemini_report.get("texto_protocolo_prefeitura") or copy.build_fallback_protocol_156(
        protocol_code=protocol_code,
        categories=[d.category for d in outcome.detections],
        address_note=analysis.get("address_note") or "",
        latitude=st.session_state.get("picker_lat"),
        longitude=st.session_state.get("picker_lon"),
    )

    st.html(
        f"""
        <div class="ca-success-box">
            <div class="ca-success-icon" aria-hidden="true">✓</div>
            <h2 style="margin: 0 0 8px 0; color: #0E5A16;">{html.escape(copy.REPORT_SUCCESS_TITLE)}</h2>
            <p style="margin: 0; color: #333333;">{html.escape(copy.REPORT_SUCCESS_SUBTITLE)}</p>
        </div>
        """
    )

    st.markdown("**Número do seu protocolo:**")
    st.code(protocol_code, language=None)

    st.markdown("**Texto pronto para registrar no 156 (Prefeitura de Porto Alegre):**")
    st.code(protocol_156_text, language=None, wrap_lines=True)

    pages = st.session_state.get("_pages") or {}
    st.write("")
    c1, c2, c3 = st.columns(3)
    with c1:
        if "map" in pages:
            st.page_link(pages["map"], label="Ver no mapa", use_container_width=True)
    with c2:
        if st.button("Acompanhar protocolo", use_container_width=True, key="report_go_track"):
            st.session_state["track_protocol_prefill"] = protocol_code
            if "track" in pages:
                st.switch_page(pages["track"])
    with c3:
        if st.button(
            "Relatar outro problema",
            type="primary",
            use_container_width=True,
            key="report_start_new",
        ):
            _reset_wizard()
            st.rerun()


def _render_step_3_result() -> None:
    analysis: dict[str, Any] | None = st.session_state.get("last_analysis")
    if not analysis:
        st.info("Envie uma foto e confirme o local antes de ver o resultado.")
        if st.button("Ir para o passo 1", type="primary"):
            st.session_state["report_step"] = 1
            st.rerun()
        return

    if analysis.get("saved_id") is not None:
        _render_success_screen(analysis)
        return

    outcome = analysis["outcome"]
    macvi_report = analysis["macvi_report"]
    detections = outcome.detections

    st.markdown(f"### {copy.problem_count_headline(len(detections))}")
    if detections:
        render_category_chips([d.category for d in detections])
    else:
        st.html(
            f'<div class="ca-info-box">{html.escape(copy.REPORT_NO_PROBLEM_BODY)}</div>'
        )

    # Coluna esquerda = imagem (aparece primeiro ao empilhar no mobile)
    col_img, col_summary = st.columns([1.25, 1.0], gap="large")
    with col_img:
        annotated_rgb = cv2.cvtColor(analysis["annotated_bgr"], cv2.COLOR_BGR2RGB)
        caption_txt = (
            f"Foto analisada com {len(detections)} problema(s) destacado(s)"
            if detections
            else "Foto analisada sem problemas destacados automaticamente"
        )
        st.image(annotated_rgb, caption=caption_txt, use_container_width=True)

    with col_summary:
        with st.container(border=True):
            band_label, band_variant = copy.confidence_band(macvi_report.trust_score)
            st.markdown("**Confiabilidade da análise**")
            st.progress(min(max(float(macvi_report.trust_score), 0.0), 1.0))
            st.html(
                f'<span class="ca-badge ca-badge-{band_variant}">{html.escape(band_label)} '
                f'({macvi_report.trust_score:.0%})</span>'
            )

            st.caption(f"Local: {analysis.get('address_note') or 'Porto Alegre, RS'}")

            if macvi_report.needs_human_review:
                st.html(
                    f'<div class="ca-warn-box">{html.escape(copy.REPORT_HUMAN_REVIEW_NOTICE)}</div>'
                )

        if analysis.get("gemini_report"):
            st.markdown("#### Parecer da IA sobre a imagem")
            render_gemini_report_card(
                analysis["gemini_report"],
                show_technical_validation=False,
                show_protocol_code=False,
            )

    # Único local do portal público onde termos técnicos podem aparecer
    with st.expander("Detalhes técnicos", expanded=False):
        st.caption(outcome.mode_notice)
        if analysis.get("gemini_error"):
            st.warning(f"Parecer Gemini indisponível: {analysis['gemini_error']}")
        metrics = macvi_report.image_metrics or {}
        st.write(
            f"Nitidez (Laplaciano): **{metrics.get('sharpness', 0):.1f}** · "
            f"Brilho: **{metrics.get('brightness', 0):.1f}** · "
            f"Contraste: **{metrics.get('contrast', 0):.1f}**"
        )
        render_macvi_alerts([a.to_dict() for a in macvi_report.alerts])
        if detections:
            det_rows = []
            for idx, det in enumerate(detections, start=1):
                spec = CATEGORIES.get(det.category)
                det_rows.append(
                    {
                        "#": idx,
                        "Categoria": spec.label if spec else det.category,
                        "Confiança": f"{det.confidence:.1%}",
                        "Revisão sinalizada": "Sim" if det.is_uncertain else "Não",
                        "Origem": det.source_label or outcome.active_mode,
                    }
                )
            st.dataframe(pd.DataFrame(det_rows), use_container_width=True, hide_index=True)

    st.write("")
    if detections:
        back_col, send_col = st.columns([1.0, 2.5])
        with back_col:
            if st.button(copy.REPORT_BACK_BTN, use_container_width=True, key="report_step3_back"):
                st.session_state["report_step"] = 2
                st.rerun()
        with send_col:
            if st.button(
                copy.REPORT_SEND_BTN,
                type="primary",
                use_container_width=True,
                key="report_step3_send",
            ):
                _persist_report(analysis, force_human_review=False)
                st.rerun()
    else:
        c_try, c_send = st.columns(2)
        with c_try:
            if st.button(
                copy.REPORT_TRY_ANOTHER_BTN,
                use_container_width=True,
                key="report_try_another",
            ):
                st.session_state.pop("last_analysis", None)
                st.session_state["report_step"] = 1
                st.rerun()
        with c_send:
            if st.button(
                copy.REPORT_SEND_ANYWAY_BTN,
                type="primary",
                use_container_width=True,
                key="report_send_anyway",
            ):
                _persist_report(analysis, force_human_review=True)
                st.rerun()


def render() -> None:
    _init_location_state()
    layout.breadcrumb(["Início", copy.REPORT_PAGE_TITLE])
    layout.page_title(copy.REPORT_PAGE_TITLE, copy.REPORT_PAGE_SUBTITLE)

    # Se recarregar no passo 3 com last_analysis preservado, mantém passo 3
    current_step = int(st.session_state.get("report_step", 1))
    if current_step not in (1, 2, 3):
        current_step = 1
        st.session_state["report_step"] = 1

    render_stepper(copy.REPORT_STEPS, current_step)

    if current_step == 1:
        _render_step_1_photo()
    elif current_step == 2:
        _render_step_2_location()
    else:
        _render_step_3_result()
