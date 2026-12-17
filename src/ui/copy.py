"""Textos, rótulos cidadãos e helpers de formatação do portal Calçada Acessível.

Regra do manual (seção 10): nenhum texto voltado ao cidadão fica hardcoded nas páginas.
Termos técnicos (MACVI, IoU, TTA, YOLO, SQLite, Laplaciano) NÃO entram aqui.
"""

from __future__ import annotations

from datetime import datetime, timezone
import re
from zoneinfo import ZoneInfo

from src.config import CATEGORIES

BRT_TZ = ZoneInfo("America/Sao_Paulo")

PRODUCT_NAME = "Calçada Acessível"
PRODUCT_FULL_NAME = "Calçada Acessível — Porto Alegre"
PRODUCT_CITY = "Porto Alegre · RS"
PRODUCT_TAGLINE = (
    "Fotografe um problema na calçada. Nós identificamos, "
    "localizamos no mapa e encaminhamos para a prefeitura."
)
TOPBAR_TEXT = "Projeto ODS 11 · Porto Alegre"
TOPBAR_BADGE = "Acessibilidade urbana colaborativa"
FOOTER_DISCLAIMER = (
    "Projeto acadêmico independente — não é um serviço oficial da Prefeitura de Porto Alegre."
)
FOOTER_TECH_NOTE = "Tecnologia: visão computacional + revisão humana"
FOOTER_EMERGENCY_156 = "Para registro oficial, ligue 156 — Prefeitura de Porto Alegre."
FOOTER_EMERGENCY_EXTRA = (
    "Em situações de risco imediato à vida ou à circulação, acione a Defesa Civil (199) ou a EPTC (118)."
)

# Glossário oficial de status no portal público (seção 10)
PUBLIC_STATUS: dict[str, str] = {
    "auto_aprovado": "Confirmado",
    "aprovado": "Confirmado",
    "corrigido": "Confirmado",
    "pendente": "Em análise",
    "rejeitado": "Descartado",
    "sem_ocorrencias": "Sem problemas identificados",
}

PUBLIC_STATUS_GROUPS: dict[str, list[str]] = {
    "Confirmado": ["auto_aprovado", "aprovado", "corrigido"],
    "Em análise": ["pendente"],
    "Descartado": ["rejeitado"],
}

PUBLIC_STATUS_BADGE_VARIANT: dict[str, str] = {
    "auto_aprovado": "success",
    "aprovado": "success",
    "corrigido": "success",
    "pendente": "warning",
    "rejeitado": "danger",
    "sem_ocorrencias": "info",
}

# Navegação
NAV_LABELS: dict[str, str] = {
    "Início": "Início",
    "Relatar problema": "Relatar",
    "Mapa": "Mapa",
    "Acompanhar": "Acompanhar",
    "Sobre": "Sobre",
}

# Página Início
HOME_HERO_TITLE = "Calçadas mais seguras para todo mundo"
HOME_HERO_SUBTITLE = (
    "Fotografe um buraco, desnível ou obstáculo. Nós identificamos o problema, "
    "marcamos no mapa e geramos o texto para o protocolo 156."
)
HOME_CTA_REPORT = "Relatar um problema"
HOME_CTA_MAP = "Ver o mapa"
HOME_HOW_TITLE = "Como funciona"
HOME_HOW_STEPS: list[tuple[str, str, str]] = [
    (
        "1",
        "Fotografe",
        "Tire uma foto nítida do trecho com problema ou envie uma imagem da galeria do celular.",
    ),
    (
        "2",
        "Confirme o local",
        "Busque o endereço, use a localização do navegador ou ajuste o pino diretamente no mapa.",
    ),
    (
        "3",
        "Acompanhe",
        "Receba seu protocolo na hora, copie o texto pronto para o 156 e acompanhe o andamento.",
    ),
]
HOME_CATEGORIES_TITLE = "O que você pode relatar"
HOME_FINAL_CTA_TITLE = "Viu um problema hoje?"
HOME_FINAL_CTA_SUBTITLE = (
    "Seu relato ajuda a mapear barreiras nas calçadas e dá visibilidade a pontos que precisam de manutenção."
)
HOME_FINAL_CTA_BUTTON = "Relatar agora"

# Página Relatar problema (Wizard 3 passos)
REPORT_PAGE_TITLE = "Relatar problema"
REPORT_PAGE_SUBTITLE = (
    "Envie uma foto da calçada, confirme o local e receba o protocolo do seu relato."
)
REPORT_STEPS = ["Foto", "Local", "Resultado e envio"]
REPORT_SOURCE_UPLOAD = "Enviar arquivo"
REPORT_SOURCE_CAMERA = "Usar câmera"
REPORT_UPLOAD_LABEL = "Envie uma foto nítida da calçada (JPG, PNG ou WEBP)"
REPORT_CAMERA_LABEL = "Tire uma foto da calçada com a câmera"
REPORT_PHOTO_TIP = "Fotografe de dia, a cerca de 1,5 m do problema, sem filtro."
REPORT_EXIF_FOUND = "Localização encontrada na foto ✓"
REPORT_LOCATION_HELP = (
    "Busque a rua, use a localização do navegador ou clique no mapa para ajustar o ponto."
)
REPORT_REFERENCE_LABEL = "Ponto de referência (opcional)"
REPORT_REFERENCE_PLACEHOLDER = "Ex.: em frente ao nº 120, próximo à faixa de pedestres"
REPORT_ANALYZE_BTN = "Analisar foto"
REPORT_BACK_BTN = "Voltar"
REPORT_NEXT_BTN = "Continuar"
REPORT_SEND_BTN = "Enviar relato"
REPORT_HUMAN_REVIEW_NOTICE = (
    "Nossa equipe vai conferir esta foto antes de publicar no mapa."
)
REPORT_NO_PROBLEM_TITLE = "Não identificamos problemas nesta foto"
REPORT_NO_PROBLEM_BODY = (
    "Você pode tentar enviar outra foto mais próxima e bem iluminada, ou enviar este registro "
    "mesmo assim para que nossa equipe faça a conferência manual."
)
REPORT_TRY_ANOTHER_BTN = "Tentar outra foto"
REPORT_SEND_ANYWAY_BTN = "Enviar mesmo assim para revisão"
REPORT_SUCCESS_TITLE = "Relato enviado!"
REPORT_SUCCESS_SUBTITLE = (
    "Guarde o número de protocolo abaixo para acompanhar o andamento da sua solicitação."
)

# Página Mapa público
MAP_PAGE_TITLE = "Mapa de acessibilidade"
MAP_PAGE_SUBTITLE = "Explore os problemas registrados em calçadas de Porto Alegre."
MAP_EMPTY_TITLE = "Nenhum problema com esses filtros"
MAP_EMPTY_BODY = (
    "Tente ajustar as categorias ou situações selecionadas, ou registre um novo relato."
)

# Página Acompanhar protocolo
TRACK_PAGE_TITLE = "Acompanhar protocolo"
TRACK_PAGE_SUBTITLE = (
    "Informe o número do seu protocolo para consultar o andamento do relato."
)
TRACK_INPUT_LABEL = "Número do protocolo"
TRACK_INPUT_PLACEHOLDER = "Ex.: CA-2026-000001 ou 1"
TRACK_NOT_FOUND_TITLE = "Protocolo não encontrado"
TRACK_NOT_FOUND_BODY = (
    "Confira se o número foi digitado corretamente (por exemplo, CA-2026-000001 ou apenas 1) "
    "e tente novamente."
)

# Página Sobre
ABOUT_PAGE_TITLE = "Sobre o Calçada Acessível"
ABOUT_PAGE_SUBTITLE = (
    "Entenda como o projeto funciona, sua relação com o ODS 11 e nossos cuidados com privacidade e acessibilidade."
)
ABOUT_TECH_LAYMAN = (
    "Uma inteligência artificial treinada com fotos de calçadas identifica 3 tipos de problema "
    "(pavimento danificado, desnível e obstáculo). Quando ela não tem certeza, uma pessoa da equipe confere."
)


def public_status_label(review_status: str) -> str:
    """Traduz review_status interno para linguagem cidadã."""
    return PUBLIC_STATUS.get(review_status, "Em análise")


def public_status_variant(review_status: str) -> str:
    """Retorna a variante visual do badge para o status público."""
    return PUBLIC_STATUS_BADGE_VARIANT.get(review_status, "info")


def confidence_band(trust_score: float) -> tuple[str, str]:
    """Retorna (rótulo cidadão, variante) para a confiabilidade da análise."""
    if trust_score >= 0.65:
        return "Alta", "success"
    if trust_score >= 0.45:
        return "Média", "warning"
    return "Baixa", "danger"


def format_datetime_br(iso_str: str | None) -> str:
    """Formata timestamp ISO (UTC ou com offset) em dd/mm/aaaa HH:mm (America/Sao_Paulo)."""
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(BRT_TZ).strftime("%d/%m/%Y %H:%M")
    except ValueError:
        return str(iso_str)


def format_date_br(iso_str: str | None) -> str:
    """Formata timestamp ISO em dd/mm/aaaa (America/Sao_Paulo)."""
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(BRT_TZ).strftime("%d/%m/%Y")
    except ValueError:
        return str(iso_str)


def format_protocol(occurrence_id: int, created_at: str | None = None) -> str:
    """Gera o número de protocolo no formato CA-AAAA-NNNNNN."""
    year = datetime.now(BRT_TZ).year
    if created_at:
        try:
            dt = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            year = dt.astimezone(BRT_TZ).year
        except ValueError:
            pass
    return f"CA-{year}-{int(occurrence_id):06d}"


def parse_protocol_id(raw: str) -> int | None:
    """Extrai o ID numérico a partir de 'CA-2026-000042' ou '42'."""
    cleaned = (raw or "").strip().upper()
    if not cleaned:
        return None
    if cleaned.isdigit():
        val = int(cleaned)
        return val if val > 0 else None
    match = re.fullmatch(r"CA-\d{4}-(\d+)", cleaned)
    if match:
        val = int(match.group(1))
        return val if val > 0 else None
    return None


def build_fallback_protocol_156(
    *,
    protocol_code: str,
    categories: list[str],
    address_note: str,
    latitude: float | None,
    longitude: float | None,
) -> str:
    """Monta texto pronto para o 156 quando o parecer automático por IA não está ativo."""
    labels = [
        CATEGORIES[c].label if c in CATEGORIES else c
        for c in dict.fromkeys(categories)
        if c and c != "nenhum"
    ]
    problemas_txt = ", ".join(labels) if labels else "problema de acessibilidade na calçada"
    local_txt = address_note.strip() if address_note and address_note.strip() else "Porto Alegre, RS"
    coord_txt = (
        f" (coordenadas aproximadas: {latitude:.5f}, {longitude:.5f})"
        if latitude is not None and longitude is not None
        else ""
    )
    return (
        f"Solicitação de vistoria e manutenção de calçada — Protocolo de referência {protocol_code}.\n"
        f"Local: {local_txt}{coord_txt}.\n"
        f"Problema observado: {problemas_txt}, comprometendo a circulação segura de pedestres, "
        f"idosos e pessoas com deficiência ou mobilidade reduzida.\n"
        f"Solicita-se avaliação técnica e reparo do trecho pela Prefeitura de Porto Alegre."
    )


def problem_count_headline(count: int) -> str:
    """Retorna título amigável conforme a quantidade de problemas identificados."""
    if count <= 0:
        return REPORT_NO_PROBLEM_TITLE
    if count == 1:
        return "Identificamos 1 problema nesta calçada"
    return f"Identificamos {count} problemas nesta calçada"


def map_counter_text(count: int) -> str:
    """Retorna o contador amigável do mapa público."""
    if count == 0:
        return "Nenhum problema exibido"
    if count == 1:
        return "Mostrando 1 problema"
    return f"Mostrando {count} problemas"
