"""Utilitários geográficos: extração de GPS EXIF e formatação GeoJSON."""

from __future__ import annotations

from io import BytesIO
import json
from typing import Any
import urllib.parse
import urllib.request

from PIL import ExifTags, Image

NOMINATIM_USER_AGENT = "AcessibilidadeUrbanaPOA/1.0"
PORTO_ALEGRE_VIEWBOX = "-51.31,-29.93,-51.01,-30.27"


def _rational_to_float(value: Any) -> float:
    """Converte frações EXIF (IFDRational ou tupla) para float."""
    if isinstance(value, tuple) and len(value) == 2:
        num, den = value
        return float(num) / float(den) if den else 0.0
    return float(value)


def _dms_to_decimal(dms: tuple[Any, Any, Any], ref: str) -> float:
    """Converte graus, minutos e segundos (DMS) em graus decimais."""
    degrees = _rational_to_float(dms[0])
    minutes = _rational_to_float(dms[1])
    seconds = _rational_to_float(dms[2])
    decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
    if str(ref).upper() in {"S", "W"}:
        decimal = -decimal
    return round(decimal, 6)


def extract_gps_from_image_bytes(image_bytes: bytes) -> tuple[float, float] | None:
    """Extrai (latitude, longitude) dos metadados EXIF da imagem, se existirem."""
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return None

            gps_tag_id = next(
                (tag_id for tag_id, name in ExifTags.TAGS.items() if name == "GPSInfo"),
                None,
            )
            if gps_tag_id is None:
                return None

            # Pillow >= 8.2 recomenda get_ifd para sub-IFD GPS
            gps_ifd = exif.get_ifd(gps_tag_id) if hasattr(exif, "get_ifd") else exif.get(gps_tag_id)
            if not isinstance(gps_ifd, dict) or not gps_ifd:
                return None

            gps_data = {
                ExifTags.GPSTAGS.get(key, key): val
                for key, val in gps_ifd.items()
            }

            lat_dms = gps_data.get("GPSLatitude")
            lat_ref = gps_data.get("GPSLatitudeRef")
            lon_dms = gps_data.get("GPSLongitude")
            lon_ref = gps_data.get("GPSLongitudeRef")

            if not (lat_dms and lat_ref and lon_dms and lon_ref):
                return None

            lat = _dms_to_decimal(lat_dms, lat_ref)
            lon = _dms_to_decimal(lon_dms, lon_ref)
            if validate_coordinates(lat, lon):
                return (lat, lon)
            return None
    except Exception:
        return None


def validate_coordinates(latitude: float | None, longitude: float | None) -> bool:
    """Valida se latitude e longitude estão dentro dos limites geográficos."""
    if latitude is None or longitude is None:
        return False
    return -90.0 <= float(latitude) <= 90.0 and -180.0 <= float(longitude) <= 180.0


def _fetch_json(url: str, *, timeout: float = 5.0) -> Any:
    """Executa requisição HTTP GET retornando JSON decodificado."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": NOMINATIM_USER_AGENT,
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _format_nominatim_address(payload: dict[str, Any]) -> str:
    """Monta um endereço curto legível a partir da resposta do Nominatim."""
    addr = payload.get("address") or {}
    if not isinstance(addr, dict):
        return str(payload.get("display_name") or "").strip()

    road = addr.get("road") or addr.get("pedestrian") or addr.get("footway") or ""
    number = addr.get("house_number") or ""
    street_part = f"{road}, {number}".strip(", ") if road else ""
    place_name = (
        addr.get("amenity")
        or addr.get("park")
        or addr.get("leisure")
        or addr.get("attraction")
        or ""
    )
    suburb = addr.get("suburb") or addr.get("neighbourhood") or addr.get("quarter") or ""
    city = addr.get("city") or addr.get("town") or addr.get("municipality") or ""
    state = addr.get("state") or ""

    parts: list[str] = []
    if place_name and place_name not in street_part:
        parts.append(place_name)
    if street_part:
        parts.append(street_part)
    if suburb and suburb not in parts:
        parts.append(suburb)
    if city and city not in parts:
        parts.append(city)
    if state and state not in parts and len(parts) < 3:
        parts.append(state)

    if parts:
        return ", ".join(parts)
    return str(payload.get("display_name") or "").strip()


def search_addresses(
    query: str,
    *,
    default_city: str = "Porto Alegre, RS, Brasil",
    limit: int = 6,
    timeout: float = 5.0,
) -> list[dict[str, Any]]:
    """Busca múltiplos endereços ou pontos de interesse priorizando Porto Alegre."""
    cleaned = query.strip()
    if not cleaned:
        return []

    low = cleaned.lower()
    candidates = [cleaned]
    if "," not in cleaned and not any(tok in low for tok in ("porto alegre", "rs", "brasil")):
        candidates = [f"{cleaned}, {default_city}", cleaned]

    fetch_limit = max(limit * 2, 10)
    for candidate in candidates:
        params = urllib.parse.urlencode(
            {
                "q": candidate,
                "format": "json",
                "addressdetails": 1,
                "limit": fetch_limit,
                "countrycodes": "br",
                "viewbox": PORTO_ALEGRE_VIEWBOX,
                "accept-language": "pt-BR",
            }
        )
        try:
            raw_results = _fetch_json(
                f"https://nominatim.openstreetmap.org/search?{params}",
                timeout=timeout,
            )
        except Exception:
            return []

        if not isinstance(raw_results, list) or not raw_results:
            continue

        matches: list[dict[str, Any]] = []
        seen_labels: set[str] = set()
        for item in raw_results:
            try:
                lat = float(item["lat"])
                lon = float(item["lon"])
            except (KeyError, TypeError, ValueError):
                continue
            if not validate_coordinates(lat, lon):
                continue

            short_addr = _format_nominatim_address(item) or cleaned
            addr_dict = item.get("address") or {}
            postcode = addr_dict.get("postcode") if isinstance(addr_dict, dict) else ""
            dedup_key = short_addr.lower()
            if dedup_key in seen_labels and postcode and postcode not in short_addr:
                short_addr = f"{short_addr} ({postcode})"
                dedup_key = short_addr.lower()
            if dedup_key in seen_labels:
                continue

            seen_labels.add(dedup_key)
            matches.append(
                {
                    "latitude": round(lat, 6),
                    "longitude": round(lon, 6),
                    "display_name": str(item.get("display_name") or short_addr),
                    "short_address": short_addr,
                }
            )
            if len(matches) >= limit:
                break

        if matches:
            return matches

    return []


def geocode_address(
    query: str,
    *,
    default_city: str = "Porto Alegre, RS, Brasil",
    timeout: float = 5.0,
) -> dict[str, Any] | None:
    """Converte um endereço ou nome de local em coordenadas (Nominatim/OpenStreetMap)."""
    results = search_addresses(query, default_city=default_city, limit=1, timeout=timeout)
    return results[0] if results else None


def reverse_geocode(
    latitude: float,
    longitude: float,
    *,
    timeout: float = 5.0,
) -> str | None:
    """Obtém um endereço legível a partir de latitude e longitude (Nominatim)."""
    if not validate_coordinates(latitude, longitude):
        return None

    params = urllib.parse.urlencode(
        {
            "lat": f"{float(latitude):.6f}",
            "lon": f"{float(longitude):.6f}",
            "format": "json",
            "addressdetails": 1,
            "zoom": 18,
            "accept-language": "pt-BR",
        }
    )
    try:
        payload = _fetch_json(
            f"https://nominatim.openstreetmap.org/reverse?{params}",
            timeout=timeout,
        )
    except Exception:
        return None

    if not isinstance(payload, dict) or payload.get("error"):
        return None
    formatted = _format_nominatim_address(payload)
    return formatted or None


def occurrences_to_geojson(occurrences: list[dict[str, Any]]) -> dict[str, Any]:
    """Exporta ocorrências com geolocalização no formato GeoJSON (compatível com QGIS/Project Sidewalk)."""
    features: list[dict[str, Any]] = []
    for occ in occurrences:
        lat = occ.get("latitude")
        lon = occ.get("longitude")
        if not validate_coordinates(lat, lon):
            continue

        categories = sorted(
            {
                det.get("corrected_category") or det.get("category")
                for det in occ.get("detections", [])
                if det.get("corrected_category") != "nenhum"
            }
        )
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(lon), float(lat)],
                },
                "properties": {
                    "id": occ["id"],
                    "created_at": occ["created_at"],
                    "address_note": occ.get("address_note", ""),
                    "categories": categories,
                    "detection_count": len(occ.get("detections", [])),
                    "macvi_status": occ.get("macvi_status"),
                    "macvi_trust_score": occ.get("macvi_trust_score"),
                    "review_status": occ.get("review_status"),
                    "model_mode": occ.get("model_mode"),
                    "reviewer_notes": occ.get("reviewer_notes", ""),
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "features": features,
    }
