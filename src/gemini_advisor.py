"""Camada multimodal com Google Gemini para segunda opinião e geração de protocolo 156."""

from __future__ import annotations

import base64
import os
from typing import Any, Literal, Sequence

import cv2
import numpy as np
from pydantic import BaseModel, Field

from src.config import CATEGORIES
from src.macvi import MacviReport
from src.models import Detection

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
AVAILABLE_GEMINI_MODELS = ["gemini-2.5-flash", "gemini-4-hydrogen", "gemini-3.5-flash-lite"]
DEFAULT_GEMINI_TIMEOUT_SECONDS = 30.0

SYSTEM_INSTRUCTION = (
    "Você é um especialista em acessibilidade urbana (NBR 9050 e ODS 11). "
    "Analise diretamente a fotografia da calçada para identificar problemas reais de acessibilidade "
    "(pavimento_danificado, desnivel, obstaculo), considerando também o diagnóstico auxiliar do detector local e da camada MACVI. "
    "Responda sempre em português do Brasil seguindo exatamente o JSON schema."
)


class GeminiConfigurationError(RuntimeError):
    """Erro lançado quando nenhuma chave de API do Gemini está configurada."""


class GeminiAccessibilityReport(BaseModel):
    """Laudo estruturado retornado pela análise multimodal do Google Gemini."""

    categorias_identificadas: list[Literal["pavimento_danificado", "desnivel", "obstaculo"]] = Field(
        default_factory=list,
        description=(
            "Lista das categorias de problemas de acessibilidade visíveis na foto: "
            "'pavimento_danificado' (buracos, rachaduras, piso quebrado), "
            "'desnivel' (placas levantadas, degraus abruptos), "
            "'obstaculo' (objetos, postes, entulho ou veículos bloqueando a passagem). "
            "Deixe vazia se a calçada estiver íntegra e acessível."
        ),
    )
    resumo_executivo: str = Field(
        description="Síntese técnica e objetiva dos problemas de acessibilidade observados na imagem."
    )
    nivel_risco: Literal["baixo", "moderado", "alto", "critico"] = Field(
        description="Classificação de risco para a circulação segura de pedestres e pessoas com deficiência."
    )
    grupos_mais_afetados: list[str] = Field(
        description="Lista dos grupos mais impactados (ex.: cadeirantes, idosos, pessoas com deficiência visual)."
    )
    validacao_macvi: str = Field(
        description="Segunda opinião multimodal confirmando, refinando ou contestando as detecções YOLO e alertas MACVI."
    )
    acao_recomendada: str = Field(
        description="Intervenção técnica ou medida corretiva recomendada (ex.: nivelamento de piso, tapa-buraco, desobstrução)."
    )
    texto_protocolo_prefeitura: str = Field(
        description="Texto formal, claro e pronto para copiar e registrar solicitação/protocolo 156 na prefeitura."
    )


def has_env_api_key() -> bool:
    """Retorna True quando `GEMINI_API_KEY` está definida no ambiente."""
    return bool((os.environ.get("GEMINI_API_KEY") or "").strip())


def resolve_gemini_api_key(api_key: str | None = None) -> tuple[str, str]:
    """Resolve a chave Gemini a partir da sessão ou do ambiente.

    Retorna `(chave, origem)` onde origem é `'session'`, `'env'` ou `'missing'`.
    """
    session_key = (api_key or "").strip()
    if session_key:
        return session_key, "session"
    env_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if env_key:
        return env_key, "env"
    return "", "missing"


def get_gemini_key_status(api_key: str | None = None) -> dict[str, Any]:
    """Retorna diagnóstico estruturado sobre a disponibilidade e formato da GEMINI_API_KEY."""
    resolved, source = resolve_gemini_api_key(api_key)
    if not resolved:
        return {
            "configured": False,
            "source": "missing",
            "message": "Nenhuma GEMINI_API_KEY configurada. Requisições ao Gemini estão bloqueadas.",
            "format_warning": None,
        }

    format_warning: str | None = None
    if not resolved.startswith("AIza"):
        format_warning = (
            "A chave informada não começa com 'AIza' (padrão do Google AI Studio). "
            "Se for uma chave Vertex AI / Express (ex.: 'AQ...'), a chamada pode ser recusada pela API padrão."
        )

    source_label = "sessão atual" if source == "session" else "variável de ambiente GEMINI_API_KEY"
    return {
        "configured": True,
        "source": source,
        "message": f"Chave Gemini detectada ({source_label}).",
        "format_warning": format_warning,
    }


def format_gemini_error(exc: Exception) -> str:
    """Traduz erros do SDK/HTTP do Gemini em mensagens claras para a interface."""
    if isinstance(exc, GeminiConfigurationError):
        return str(exc)

    raw = str(exc).strip() or exc.__class__.__name__
    low = raw.lower()
    if "timeout" in low or "timed out" in low:
        return (
            "Tempo limite excedido ao aguardar resposta do Google Gemini (30s). "
            "Verifique sua conexão ou tente novamente."
        )
    if "401" in low or "403" in low or "api key" in low or "permission" in low or "unauthenticated" in low:
        return (
            f"Falha de autenticação na API do Google Gemini (chave inválida ou sem permissão). Detalhe: {raw}"
        )
    if "404" in low or "not found" in low:
        return (
            f"Modelo Gemini indisponível para esta chave/endpoint. Tente outro modelo na barra lateral. Detalhe: {raw}"
        )
    if "503" in low or "high demand" in low or "service_unavailable" in low or "overloaded" in low:
        return (
            "O modelo selecionado está com alta demanda temporária nos servidores do Google (HTTP 503). "
            "Troque o modelo na barra lateral (ex.: gemini-3.5-flash-lite) ou tente novamente em alguns segundos."
        )
    if "429" in low or "quota" in low or "resource_exhausted" in low:
        return f"Cota da API do Google Gemini excedida (HTTP 429). Detalhe: {raw}"
    return f"Erro ao consultar a API do Google Gemini: {raw}"


def _encode_bgr_to_jpeg_base64(image_bgr: np.ndarray, max_dim: int = 1024) -> str:
    """Redimensiona opcionalmente a imagem BGR e codifica em JPEG base64."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Imagem vazia ou inválida para envio ao Gemini.")

    h, w = image_bgr.shape[:2]
    target = image_bgr
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        target = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    ok, encoded = cv2.imencode(".jpg", target, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise ValueError("Falha ao codificar imagem em JPEG para análise do Gemini.")
    return base64.b64encode(encoded.tobytes()).decode("utf-8")


def _extract_det_fields(det: Detection | dict[str, Any]) -> tuple[str, float, bool, str]:
    if isinstance(det, dict):
        cat = str(det.get("category", ""))
        conf = float(det.get("confidence", 0.0))
        uncertain = bool(det.get("is_uncertain", False))
        source = str(det.get("source_label", ""))
        return cat, conf, uncertain, source
    return det.category, float(det.confidence), bool(det.is_uncertain), det.source_label


def _extract_macvi_fields(
    macvi_report: MacviReport | dict[str, Any],
) -> tuple[str, float, list[dict[str, Any]], dict[str, Any]]:
    if isinstance(macvi_report, dict):
        status = str(macvi_report.get("status", ""))
        trust = float(macvi_report.get("trust_score", 0.0))
        alerts = list(macvi_report.get("alerts", []))
        metrics = dict(macvi_report.get("image_metrics", {}))
        return status, trust, alerts, metrics

    alerts = [a.to_dict() for a in macvi_report.alerts]
    return macvi_report.status, float(macvi_report.trust_score), alerts, dict(macvi_report.image_metrics)


def build_sidewalk_prompt(
    detections: Sequence[Detection | dict[str, Any]],
    macvi_report: MacviReport | dict[str, Any],
    address_note: str = "",
    latitude: float | None = None,
    longitude: float | None = None,
) -> str:
    """Monta o prompt contextualizado com os resultados do YOLO/OpenCV, MACVI e geolocalização."""
    if detections:
        det_lines = []
        for idx, det in enumerate(detections, start=1):
            cat, conf, uncertain, source = _extract_det_fields(det)
            spec = CATEGORIES.get(cat)
            label = spec.label if spec else cat
            flag = " [sinalizado como incerto pela MACVI]" if uncertain else ""
            src_txt = f" | origem: {source}" if source else ""
            det_lines.append(f"- #{idx}: {label} (confiança={conf:.0%}{src_txt}){flag}")
        det_summary = "\n".join(det_lines)
    else:
        det_summary = "- Nenhuma ocorrência detectada automaticamente pelo detector local."

    macvi_status, trust_score, alerts, metrics = _extract_macvi_fields(macvi_report)
    if alerts:
        alert_lines = [
            f"- [{a.get('code', '')}] {a.get('title', '')}: {a.get('detail', '')}"
            for a in alerts
        ]
        alerts_summary = "\n".join(alert_lines)
    else:
        alerts_summary = "- Nenhum alerta de inconsistência gerado pela MACVI."

    coord_text = (
        f"Latitude {latitude:.6f}, Longitude {longitude:.6f}"
        if latitude is not None and longitude is not None
        else "Coordenadas não informadas"
    )
    address_text = address_note.strip() or "Endereço não informado (região padrão: Porto Alegre, RS)"

    return (
        "Analise a fotografia da calçada anexada atuando como segunda opinião multimodal "
        "alinhada à NBR 9050 e ao ODS 11 (Metas 11.2 e 11.7).\n\n"
        f"Localização informada: {address_text} ({coord_text}).\n"
        f"Métricas de qualidade da imagem (OpenCV): nitidez={metrics.get('sharpness', 'N/A')}, "
        f"brilho={metrics.get('brightness', 'N/A')}, contraste={metrics.get('contrast', 'N/A')}.\n\n"
        f"Detecções locais (YOLO/OpenCV):\n{det_summary}\n\n"
        f"Diagnóstico da camada MACVI (status={macvi_status}, confiabilidade={trust_score:.0%}):\n"
        f"{alerts_summary}\n\n"
        "Com base na imagem real e nesses dados técnicos:\n"
        "1. Identifique visualmente na foto quais problemas existem e preencha `categorias_identificadas` "
        "usando apenas as chaves válidas (`pavimento_danificado`, `desnivel`, `obstaculo`), mesmo que o detector local não tenha encontrado.\n"
        "2. Avalie o risco para pedestres, idosos e pessoas com deficiência.\n"
        "3. Dê uma opinião clara descrevendo o que aparece na imagem e validando ou corrigindo os achados locais e os alertas da MACVI.\n"
        "4. Recomende a intervenção urbana adequada.\n"
        "5. Redija um texto formal e objetivo pronto para abertura de protocolo 156 na prefeitura."
    )


def analyze_sidewalk_with_gemini(
    *,
    image_bgr: np.ndarray,
    detections: Sequence[Detection | dict[str, Any]],
    macvi_report: MacviReport | dict[str, Any],
    address_note: str = "",
    latitude: float | None = None,
    longitude: float | None = None,
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    client: Any = None,
    timeout_seconds: float = DEFAULT_GEMINI_TIMEOUT_SECONDS,
) -> GeminiAccessibilityReport:
    """Executa segunda opinião multimodal via Interactions API do SDK `google-genai`."""
    image_b64 = _encode_bgr_to_jpeg_base64(image_bgr)
    prompt = build_sidewalk_prompt(
        detections=detections,
        macvi_report=macvi_report,
        address_note=address_note,
        latitude=latitude,
        longitude=longitude,
    )

    request_kwargs: dict[str, Any] = {
        "model": model,
        "system_instruction": SYSTEM_INSTRUCTION,
        "input": [
            {"type": "text", "text": prompt},
            {
                "type": "image",
                "data": image_b64,
                "mime_type": "image/jpeg",
            },
        ],
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": GeminiAccessibilityReport.model_json_schema(),
        },
        "store": False,
    }

    if client is None:
        resolved_key, _ = resolve_gemini_api_key(api_key)
        if not resolved_key:
            raise GeminiConfigurationError(
                "Chave GEMINI_API_KEY não configurada. Defina em .streamlit/secrets.toml ou na variável de ambiente."
            )
        from google import genai
        from google.genai import types

        client_kwargs: dict[str, Any] = {"api_key": resolved_key}
        if timeout_seconds and timeout_seconds > 0:
            client_kwargs["http_options"] = {"timeout": int(max(timeout_seconds, 10.0) * 1000)}

        jpeg_bytes = base64.b64decode(image_b64)
        with genai.Client(**client_kwargs) as owned_client:
            response = owned_client.models.generate_content(
                model=model,
                contents=[
                    prompt,
                    types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                ],
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    response_schema=GeminiAccessibilityReport,
                ),
            )
        output_text = getattr(response, "text", None)
    else:
        interaction = client.interactions.create(**request_kwargs)
        output_text = getattr(interaction, "output_text", None)

    if not output_text:
        raise RuntimeError("O modelo Gemini não retornou conteúdo JSON na resposta.")

    return GeminiAccessibilityReport.model_validate_json(output_text)
