from __future__ import annotations

import asyncio
import base64
import binascii
import json
import math
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
import networkx as nx
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from huggingface_hub import InferenceClient
from pydantic import BaseModel, ConfigDict, Field, model_validator

BACKEND_DIR = Path(__file__).resolve().parent
EVALUATION_RESULTS_PATH = BACKEND_DIR / "evaluation" / "latest-results.json"

load_dotenv('.env')


app = FastAPI(title="RescuER-Gemma Command API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------------------
# Graph & Node Data Structures
# ------------------------------------------------------------------------------

NODES: dict[str, dict[str, Any]] = {
    "base": {"name": "Banepa Base Camp", "lat": 27.6298, "lng": 85.5214},
    "dhulikhel": {"name": "Dhulikhel Chowk", "lat": 27.6253, "lng": 85.5561},
    "punyamata": {"name": "Punyamata Bridge", "lat": 27.6189, "lng": 85.5412},
    "panchkhal": {"name": "Panchkhal", "lat": 27.6534, "lng": 85.6268},
    "dolalghat": {"name": "Dolalghat", "lat": 27.6391, "lng": 85.7126},
    "panauti": {"name": "Panauti", "lat": 27.5847, "lng": 85.5161},
    "kusadevi": {"name": "Kusadevi", "lat": 27.5562, "lng": 85.4741},
    "bhumidanda": {"name": "Bhumidanda", "lat": 27.5312, "lng": 85.5012},
    "tinpiple": {"name": "Tinpiple", "lat": 27.5812, "lng": 85.6512},
    "base2": {"name": "Manthali Base Camp", "lat": 27.3875, "lng": 86.0614},
    "kusheshwor": {"name": "Kusheshwor Dumja", "lat": 27.4214, "lng": 85.9124},
    "base3": {"name": "Melamchi Base Camp", "lat": 27.8301, "lng": 85.5812},
    "melmchi": {"name": "Melamchi", "lat": 27.8281, "lng": 85.5714},
}

EDGE_HAZARD_TARGET: dict[str, str] = {
    "base-dhulikhel": "dhulikhel",
    "dhulikhel-punyamata": "punyamata",
    "punyamata-panchkhal": "panchkhal",
    "panchkhal-dolalghat": "dolalghat",
    "base-panauti": "panauti",
    "panauti-kusadevi": "kusadevi",
    "kusadevi-bhumidanda": "bhumidanda",
    "bhumidanda-tinpiple": "tinpiple",
    "tinpiple-dolalghat": "dolalghat",
    "base2-kusheshwor": "kusheshwor",
    "kusheshwor-dolalghat": "dolalghat",
    "base3-melamchi": "melmchi",
    "melamchi-panchkhal": "panchkhal",
}

EDGE_TO_HAZARD_NODE: dict[str, str] = EDGE_HAZARD_TARGET

ROAD_PROPERTIES = {
    "Araniko Highway": {"base_speed_kmh": 40.0, "base_risk": 2},
    "BP Highway": {"base_speed_kmh": 45.0, "base_risk": 2},
    "Banepa-Panauti Road": {"base_speed_kmh": 35.0, "base_risk": 1},
    "Panauti-Kusadevi Road": {"base_speed_kmh": 30.0, "base_risk": 2},
    "Bhumidanda Road": {"base_speed_kmh": 20.0, "base_risk": 4},
    "Dolalghat Link Road": {"base_speed_kmh": 25.0, "base_risk": 3},
    "Melamchi Road": {"base_speed_kmh": 30.0, "base_risk": 3},
    "Helambu-Panchkhal Feeder": {"base_speed_kmh": 25.0, "base_risk": 4}
}

RAW_EDGES = [
    ("base", "dhulikhel", "Araniko Highway", "base-dhulikhel"),
    ("dhulikhel", "punyamata", "Araniko Highway", "dhulikhel-punyamata"),
    ("punyamata", "panchkhal", "Araniko Highway", "punyamata-panchkhal"),
    ("panchkhal", "dolalghat", "Araniko Highway", "panchkhal-dolalghat"),
    ("base", "panauti", "Banepa-Panauti Road", "base-panauti"),
    ("panauti", "kusadevi", "Panauti-Kusadevi Road", "panauti-kusadevi"),
    ("kusadevi", "bhumidanda", "Bhumidanda Road", "kusadevi-bhumidanda"),
    ("bhumidanda", "tinpiple", "Bhumidanda Road", "bhumidanda-tinpiple"),
    ("tinpiple", "dolalghat", "Dolalghat Link Road", "tinpiple-dolalghat"),
    ("base2", "kusheshwor", "BP Highway", "base2-kusheshwor"),
    ("kusheshwor", "dolalghat", "BP Highway", "kusheshwor-dolalghat"),
    ("base3", "melmchi", "Melamchi Road", "base3-melamchi"),
    ("melmchi", "panchkhal", "Helambu-Panchkhal Feeder", "melamchi-panchkhal"),
]

# ------------------------------------------------------------------------------
# Mathematical & GIS Utility Functions
# ------------------------------------------------------------------------------

def calculate_haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (math.sin(delta_phi / 2.0) ** 2 +
         math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    
    winding_factor = 1.35
    return round(R * c * winding_factor, 1)


def build_processed_edges(weather_data_by_node: dict | None = None) -> list[dict[str, Any]]:
    processed_edges = []
    
    for u, v, road_name, edge_id in RAW_EDGES:
        node_u = NODES[u]
        node_v = NODES[v]

        distance_km = calculate_haversine_distance(
            node_u["lat"], node_u["lng"],
            node_v["lat"], node_v["lng"]
        )

        road_meta = ROAD_PROPERTIES.get(
            road_name, 
            {"base_speed_kmh": 30.0, "base_risk": 2}
        )
        base_speed = road_meta["base_speed_kmh"]
        base_risk = road_meta["base_risk"]

        target_node = EDGE_HAZARD_TARGET.get(edge_id, v)
        node_weather = (weather_data_by_node or {}).get(target_node, {})
        rain_1h = node_weather.get("rain_1h", 0.0)

        if rain_1h > 30.0:
            speed_multiplier = 0.35
            risk_increase = 3
        elif rain_1h > 10.0:
            speed_multiplier = 0.60
            risk_increase = 2
        elif rain_1h > 2.5:
            speed_multiplier = 0.85
            risk_increase = 1
        else:
            speed_multiplier = 1.0
            risk_increase = 0

        effective_speed = max(5.0, base_speed * speed_multiplier)
        travel_time_min = round((distance_km / effective_speed) * 60.0, 1)
        dynamic_risk = min(5, base_risk + risk_increase)
        
        operational_cost = round(travel_time_min + (dynamic_risk * 4.0), 2)

        processed_edges.append({
            "u": u,
            "v": v,
            "from_name": node_u["name"],
            "to_name": node_v["name"],
            "from_lat": node_u["lat"],
            "from_lng": node_u["lng"],
            "to_lat": node_v["lat"],
            "to_lng": node_v["lng"],
            "edge_id": edge_id,
            "road_name": road_name,
            "distance_km": distance_km,
            "base_speed_kmh": base_speed,
            "effective_speed_kmh": round(effective_speed, 1),
            "base_risk": base_risk,
            "dynamic_risk": dynamic_risk,
            "travel_time_minutes": travel_time_min,
            "operational_cost": operational_cost,
        })

    return processed_edges

# ------------------------------------------------------------------------------
# Data Models
# ------------------------------------------------------------------------------

class SecondaryCrisis(BaseModel):
    has_secondary_risk: bool = True
    secondary_hazard_type: str = "FLASH_FLOOD"
    downstream_node: str = "Panchkhal"
    time_to_impact_hours: float = 2.0
    reasoning_en: str = Field(
        default="Landslide debris at Punyamata Bridge dams the river, creating an impending flash flood hazard downstream towards Panchkhal within 2 hours."
    )
    reasoning_ne: str = Field(
        default="पुण्यमाता खोलामा पहिरोको गेग्रानले नदी थुनिएकाले आगामी २ घण्टाभित्र पाँचखाल क्षेत्रमा आकस्मिक बाढीको उच्च जोखिम रहेको छ।"
    )


class MissionContext(BaseModel):
    people_at_risk: int = Field(default=8, ge=0, le=5000)
    critical_casualties: int = Field(default=0, ge=0, le=500)
    landing_zone_confirmed: bool = False
    aviation_weather: Literal["CLEAR", "LIMITED_WINDOW", "UNSAFE", "UNKNOWN"] = "UNKNOWN"
    daylight: bool = True
    team_name: str | None = Field(default=None, max_length=120)
    team_latitude: float | None = Field(default=None, ge=-90, le=90)
    team_longitude: float | None = Field(default=None, ge=-180, le=180)


class ReportSource(BaseModel):
    channel: Literal["APF_RADIO", "CITIZEN_APP", "CONTROL_ROOM", "SMS_GATEWAY"] = "APF_RADIO"
    reporter_role: Literal["APF_OFFICER", "CITIZEN", "DISPATCHER"] = "APF_OFFICER"
    location_method: Literal[
        "LANDMARK_TEXT", "DEVICE_GPS", "MAP_PIN", "PHOTO_EXIF", "REGISTERED_CCTV", "SMS_COMPRESSED"
    ] = "LANDMARK_TEXT"
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    reporter_verified: bool = False

    @model_validator(mode="after")
    def validate_coordinate_pair(self):
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("latitude and longitude must be provided together")
        return self


class AnalyzeRequest(BaseModel):
    report: str = Field(default="", max_length=3000)
    sms_payload: str | None = Field(default=None, max_length=160)
    photo_data_url: str | None = Field(default=None, max_length=8_000_000)
    audio_data_url: str | None = Field(default=None, max_length=16_000_000)
    audio_mime_type: str | None = Field(default=None, max_length=100)
    mission: MissionContext = Field(default_factory=MissionContext)
    source: ReportSource = Field(default_factory=ReportSource)

    @model_validator(mode="after")
    def require_evidence(self):
        if not self.report.strip() and not self.photo_data_url and not self.audio_data_url and not self.sms_payload:
            raise ValueError("report text, SMS payload, a photo, or a voice recording is required")
        return self


class HazardExtraction(BaseModel):
    hazard_type: Literal["LANDSLIDE", "FLASH_FLOOD", "DEBRIS_FLOW", "ROAD_DAMAGE", "UNKNOWN"]
    location_text: str
    district: str
    road_name: str | None = None
    obstruction: Literal["FULL", "PARTIAL", "UNKNOWN"]
    severity: int = Field(ge=1, le=5)
    confidence: float = Field(ge=0, le=1)
    matched_edge: str | None = None
    secondary_crisis: SecondaryCrisis = Field(default_factory=SecondaryCrisis)


class NewsItem(BaseModel):
    title: str
    source: str
    url: str
    published_at: str | None = None


class VerificationResult(BaseModel):
    status: Literal["CORROBORATED", "SINGLE_SOURCE", "UNVERIFIED", "TOOL_UNAVAILABLE"]
    independent_sources: int
    summary: str
    checked_at: str
    articles: list[NewsItem]


class AffectedArea(BaseModel):
    name: str
    district: str
    impact: str
    risk: Literal["CRITICAL", "HIGH", "MODERATE", "WATCH"]
    reason: str


class RescuePlan(BaseModel):
    recommended_mode: Literal["GROUND", "AIR", "GROUND_WITH_AIR_STANDBY", "HOLD_FOR_CLEARANCE"]
    headline: str
    rationale: list[str]
    ground_eta_minutes: int | None
    air_eta_minutes: int | None
    dispatch_authorized: bool = False
    required_clearances: list[str]


class ToolTrace(BaseModel):
    tool: str
    status: Literal["CALLED", "COMPLETED", "FALLBACK"]
    detail: str


class GemmaDecision(BaseModel):
    situation_summary: str
    evidence_assessment: str
    recommended_mode: Literal["GROUND", "AIR", "GROUND_WITH_AIR_STANDBY", "HOLD_FOR_CLEARANCE"]
    priority_actions: list[str] = Field(min_length=1, max_length=5)
    uncertainties: list[str] = Field(max_length=5)
    commander_message_en: str
    commander_message_ne: str
    decision_confidence: float = Field(ge=0, le=1)


class GemmaExecutionStep(BaseModel):
    order: int
    stage: Literal["HF_REQUEST", "HF_RESPONSE", "TOOL_EXECUTION", "HF_REPLAY", "FINAL_RESPONSE"]
    label: str
    model: str
    detail: str


class ResolvedLocation(BaseModel):
    status: Literal["RESOLVED", "NEEDS_CONFIRMATION"]
    display_name: str
    source: str
    confidence: float = Field(ge=0, le=1)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    note: str


class IncidentAnalysis(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    incident_id: str
    extraction: HazardExtraction
    verification: VerificationResult
    affected_areas: list[AffectedArea]
    rescue_plan: RescuePlan
    route: dict[str, Any]
    gemma_brief: str
    gemma_decision: GemmaDecision
    gemma_execution: list[GemmaExecutionStep]
    tool_trace: list[ToolTrace]
    model_name: str
    model_mode: Literal["hugging_face", "deterministic_fallback"]
    source: ReportSource
    audio_transcript: str | None = None
    sms_expanded: bool = False
    resolved_location: ResolvedLocation
    reported_at: str
    valid_for_minutes: int = 120

# ---------------------------------------------------------------------------

def gemma_client(model: str | None = None) -> InferenceClient:
    token = os.getenv("HF_TOKEN") or os.getenv("HF_TOKEN2") 
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is not configured")
    
    selected_model = model or os.getenv("HF_GEMMA_MODEL", "google/gemma-2-9b-it")
    provider = os.getenv("HF_PROVIDER", "hf-inference")
    return InferenceClient(
        model=selected_model,
        provider=provider,
        token=token,
    )


def decode_audio_data_url(data_url: str) -> bytes:
    try:
        header, encoded_audio = data_url.split(",", 1)
    except ValueError as exc:
        raise ValueError("voice recording must be a data URL") from exc

    if not header.startswith("data:audio/") or ";base64" not in header:
        raise ValueError("voice recording must contain base64 audio")

    try:
        audio_bytes = base64.b64decode(encoded_audio, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("voice recording contains invalid base64 data") from exc

    if not audio_bytes:
        raise ValueError("voice recording is empty")
    return audio_bytes


async def transcribe_voice_report(audio_data_url: str) -> str:
    audio_bytes = decode_audio_data_url(audio_data_url)
    model_name = os.getenv("HF_ASR_MODEL", "openai/whisper-large-v3")
    try:
        result = await asyncio.to_thread(
            gemma_client(model_name).automatic_speech_recognition,
            audio_bytes,
        )
    except Exception as exc:
        print(f"Voice transcription failed: {exc}")
        raise RuntimeError("Voice transcription is currently unavailable") from exc

    transcript = getattr(result, "text", None)
    if transcript is None and isinstance(result, dict):
        transcript = result.get("text")
    if not isinstance(transcript, str) or not transcript.strip():
        raise RuntimeError("Voice transcription returned no text")
    return transcript.strip()


INCIDENT_SCHEMA = {
    "type": "object",
    "properties": {
        "hazard_type": {
            "type": "string",
            "enum": ["LANDSLIDE", "FLASH_FLOOD", "DEBRIS_FLOW", "ROAD_DAMAGE", "UNKNOWN"],
        },
        "location_text": {"type": "string"},
        "district": {"type": "string"},
        "road_name": {"type": ["string", "null"]},
        "obstruction": {"type": "string", "enum": ["FULL", "PARTIAL", "UNKNOWN"]},
        "severity": {"type": "integer", "minimum": 1, "maximum": 5},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "secondary_crisis": {
            "type": "object",
            "properties": {
                "has_secondary_risk": {"type": "boolean"},
                "secondary_hazard_type": {"type": "string"},
                "downstream_node": {"type": "string"},
                "time_to_impact_hours": {"type": "number"},
                "reasoning_en": {"type": "string"},
                "reasoning_ne": {"type": "string"},
            },
            "required": [
                "has_secondary_risk",
                "secondary_hazard_type",
                "downstream_node",
                "time_to_impact_hours",
                "reasoning_en",
                "reasoning_ne",
            ],
            "additionalProperties": False,
        },
    },
    "required": [
        "hazard_type",
        "location_text",
        "district",
        "road_name",
        "obstruction",
        "severity",
        "confidence",
        "secondary_crisis",
    ],
    "additionalProperties": False,
}

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "situation_summary": {"type": "string"},
        "evidence_assessment": {"type": "string"},
        "recommended_mode": {
            "type": "string",
            "enum": ["GROUND", "AIR", "GROUND_WITH_AIR_STANDBY", "HOLD_FOR_CLEARANCE"],
        },
        "priority_actions": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 5,
        },
        "uncertainties": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 5,
        },
        "commander_message_en": {"type": "string"},
        "commander_message_ne": {"type": "string"},
        "decision_confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": [
        "situation_summary",
        "evidence_assessment",
        "recommended_mode",
        "priority_actions",
        "uncertainties",
        "commander_message_en",
        "commander_message_ne",
        "decision_confidence",
    ],
    "additionalProperties": False,
}

# ------------------------------------------------------------------------------
# Pipeline Functions with Live Token Streaming
# ------------------------------------------------------------------------------

def clean_json_text(text: str) -> str:
    if not text:
        return "{}"
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end+1]
    return text


async def extract_with_gemma_stream(request: AnalyzeRequest, sse_callback=None) -> tuple[HazardExtraction, bool, str]:
    try:
        report_text = request.report
        if request.sms_payload:
            report_text = f"[COMPRESSED SMS PAYLOAD]: {request.sms_payload}\n" + report_text

        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Extract the Nepal disaster field report and analyze cascading secondary risks (e.g. river damming leading to flash flood downstream).\n"
                    "Use only details supported by the report or image. Do not invent GPS coordinates.\n\nREPORT:\n" + report_text
                ),
            }
        ]
        if request.photo_data_url:
            content.append({"type": "image_url", "image_url": {"url": request.photo_data_url}})

        client = gemma_client()
        
        def run_stream():
            stream_iter = client.chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": "You are RescuER-Gemma. Extract structured disaster report data and secondary risks to JSON.",
                    },
                    {"role": "user", "content": content},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "incident_extraction", "schema": INCIDENT_SCHEMA, "strict": True},
                },
                temperature=0.3,
                max_tokens=650,
                stream=True,
            )
            full_response = ""
            for chunk in stream_iter:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    token = chunk.choices[0].delta.content
                    full_response += token
                    if sse_callback:
                        sse_callback(token)
            return full_response

        full_json_str = await asyncio.to_thread(run_stream)
        cleaned = clean_json_text(full_json_str)
        payload = json.loads(cleaned)
        edge, known_district = match_known_location(
            f"{payload.get('location_text', '')} {payload.get('district', '')}"
        )
        payload["matched_edge"] = edge
        if known_district != "Unknown":
            payload["district"] = known_district

        if not payload.get("secondary_crisis"):
            payload["secondary_crisis"] = SecondaryCrisis().model_dump()

        return HazardExtraction.model_validate(payload), True, cleaned
    except Exception as e:
        print(f"Gemma extraction streaming failed ({e}), using fallback.")
        fallback = fallback_extract(request.report)
        return fallback, False, json.dumps(fallback.model_dump())


async def search_hazard_news(location: str, district: str, hazard: str) -> VerificationResult:
    query_location = district if district != "Unknown" else location[:80]
    query = f'"{query_location}" ({hazard.lower()} OR landslide OR पहिरो)'
    try:
        async with httpx.AsyncClient(timeout=14, follow_redirects=True) as client:
            response = await client.get(
                "https://api.gdeltproject.org/api/v2/doc/doc",
                params={
                    "query": query,
                    "mode": "artlist",
                    "format": "json",
                    "maxrecords": 8,
                    "timespan": "7d",
                    "sort": "datedesc",
                },
            )
            response.raise_for_status()
            raw_articles = response.json().get("articles", [])

        articles: list[NewsItem] = []
        seen_sources: set[str] = set()
        for item in raw_articles:
            source = str(item.get("domain") or item.get("sourcecountry") or "Unknown source")
            if source in seen_sources:
                continue
            seen_sources.add(source)
            articles.append(
                NewsItem(
                    title=str(item.get("title") or "Untitled report"),
                    source=source,
                    url=str(item.get("url") or ""),
                    published_at=item.get("seendate"),
                )
            )
            if len(articles) == 4:
                break

        count = len(seen_sources)
        if count >= 2:
            status = "CORROBORATED"
            summary = f"{count} independent news sources mention a related recent event."
        elif count == 1:
            status = "SINGLE_SOURCE"
            summary = "One related source was found."
        else:
            status = "UNVERIFIED"
            summary = "No matching recent coverage was found."

        return VerificationResult(
            status=status,
            independent_sources=count,
            summary=summary,
            checked_at=now_iso(),
            articles=articles,
        )
    except Exception:
        return VerificationResult(
            status="TOOL_UNAVAILABLE",
            independent_sources=0,
            summary="Live news tool could not be reached.",
            checked_at=now_iso(),
            articles=[],
        )


def evaluate_rescue_mode(mission: MissionContext, route: dict[str, Any]) -> RescuePlan:
    ground_eta = route.get("eta_minutes")
    time_critical = mission.critical_casualties >= 2
    air_weather_ok = mission.aviation_weather in {"CLEAR", "LIMITED_WINDOW"}
    air_prerequisites = mission.landing_zone_confirmed and air_weather_ok and mission.daylight
    escalation_minutes = int(os.getenv("AIR_ESCALATION_GROUND_MINUTES", "75"))
    ground_slow = ground_eta is None or ground_eta > escalation_minutes

    if time_critical and ground_slow and air_prerequisites:
        return RescuePlan(
            recommended_mode="AIR",
            headline="Prioritize aviation dispatch with ground support",
            rationale=[
                f"{mission.critical_casualties} critical casualties make time-to-care the dominant objective.",
                f"Ground access exceeds threshold ({escalation_minutes} mins).",
                "Aviation weather and LZ gates satisfied.",
            ],
            ground_eta_minutes=ground_eta,
            air_eta_minutes=28,
            required_clearances=["Pilot-in-command approval", "Live weather recheck"],
        )
    if time_critical and (not air_prerequisites):
        return RescuePlan(
            recommended_mode="GROUND_WITH_AIR_STANDBY",
            headline="Dispatch ground team; hold aviation on standby",
            rationale=[
                "Critical casualties justify air escalation but gates are unverified.",
                "Executing ground diversion path.",
            ],
            ground_eta_minutes=ground_eta,
            air_eta_minutes=None,
            required_clearances=["LZ Verification"],
        )
    if route.get("available"):
        return RescuePlan(
            recommended_mode="GROUND",
            headline="Use verified ground route from nearest base camp",
            rationale=[
                f"Traversable route found from base camp: {route.get('origin_base_camp', {}).get('name')}.",
                f"ETA: {ground_eta} minutes.",
            ],
            ground_eta_minutes=ground_eta,
            air_eta_minutes=None,
            required_clearances=["Incident commander approval"],
        )
    return RescuePlan(
        recommended_mode="HOLD_FOR_CLEARANCE",
        headline="No route currently cleared",
        rationale=["No ground path accessible."],
        ground_eta_minutes=None,
        air_eta_minutes=None,
        required_clearances=["Aviation recheck", "Reconnaissance update"],
    )


async def synthesize_gemma_decision_stream(
    extraction: HazardExtraction,
    verification: VerificationResult,
    route: dict[str, Any],
    plan: RescuePlan,
    mission: MissionContext,
    sse_callback=None,
) -> GemmaDecision:
    prompt = f"""
SITUATION BRIEF:
- Hazard: {extraction.hazard_type} at {extraction.location_text} ({extraction.district})
- Secondary Crisis Risk: {extraction.secondary_crisis.secondary_hazard_type} at {extraction.secondary_crisis.downstream_node} ({extraction.secondary_crisis.reasoning_ne})
- Selected Base Camp: {route.get('origin_base_camp', {}).get('name')}
- Destination Node: {route.get('target_location', {}).get('name')}
- ETA: {route.get('eta_minutes')} mins
- Rescue Mode: {plan.recommended_mode}

Provide operational summary JSON matching schema. Include secondary risk advisory in commander_message_ne.
"""
    try:
        client = gemma_client()

        def run_decision_stream():
            stream_iter = client.chat_completion(
                messages=[
                    {"role": "system", "content": "You are RescuER-Gemma Assistant. Output JSON only."},
                    {"role": "user", "content": prompt},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "gemma_decision", "schema": DECISION_SCHEMA, "strict": True},
                },
                temperature=0.1,
                max_tokens=600,
                stream=True,
            )
            full_text = ""
            for chunk in stream_iter:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    token = chunk.choices[0].delta.content
                    full_text += token
                    if sse_callback:
                        sse_callback(token)
            return full_text

        full_json = await asyncio.to_thread(run_decision_stream)
        cleaned = clean_json_text(full_json)
        return GemmaDecision.model_validate(json.loads(cleaned))
    except Exception:
        return GemmaDecision(
            situation_summary=f"{extraction.hazard_type} at {extraction.location_text}.",
            evidence_assessment=verification.summary,
            recommended_mode=plan.recommended_mode,
            priority_actions=["Dispatch units from nearest base camp", "Verify road status"],
            uncertainties=["Monsoon weather impact"],
            commander_message_en=f"Dispatched from {route.get('origin_base_camp', {}).get('name')}.",
            commander_message_ne=f"निकटतम बेस क्याम्पबाट उद्धार टोली परिचालन गरिएको छ। {extraction.secondary_crisis.reasoning_ne}",
            decision_confidence=0.8,
        )

NEPAL_EXPOSURE = [
    {
        "name": "Panchkhal",
        "district": "Kavrepalanchok",
        "impact": "Eastbound access degraded",
        "risk": "HIGH",
        "reason": "The blocked Araniko corridor carries rescue and supply traffic toward Panchkhal.",
    },
    {
        "name": "Dolalghat",
        "district": "Kavrepalanchok",
        "impact": "Relief arrival delayed",
        "risk": "HIGH",
        "reason": "Destination access depends on either the blocked corridor or a longer southern diversion.",
    },
    {
        "name": "Panauti",
        "district": "Kavrepalanchok",
        "impact": "Diversion congestion",
        "risk": "MODERATE",
        "reason": "Emergency and civilian traffic is redirected through Panauti.",
    },
    {
        "name": "Barhabise",
        "district": "Sindhupalchok",
        "impact": "Corridor dependency watch",
        "risk": "WATCH",
        "reason": "Araniko Highway continuity affects onward logistics toward Sindhupalchok.",
    },
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def nearest_graph_node(latitude: float, longitude: float) -> str:
    candidate_nodes = {
        node_id: node
        for node_id, node in NODES.items()
        if not node_id.startswith("base")
    }
    return min(
        candidate_nodes,
        key=lambda node_id: (
            (candidate_nodes[node_id]["lat"] - latitude) ** 2
            + (candidate_nodes[node_id]["lng"] - longitude) ** 2
        ),
    )


def resolve_incident_location(
    extraction: HazardExtraction,
    source: ReportSource,
    target_node: str,
) -> ResolvedLocation:
    if source.latitude is not None and source.longitude is not None:
        confidence = 1.0 if source.reporter_verified else 0.85
        return ResolvedLocation(
            status="RESOLVED",
            display_name=extraction.location_text.strip() or "Reported coordinates",
            source=source.location_method,
            confidence=confidence,
            latitude=source.latitude,
            longitude=source.longitude,
            note="Coordinates came from reporter metadata and were not generated by the model.",
        )

    if extraction.matched_edge:
        node = NODES[target_node]
        return ResolvedLocation(
            status="RESOLVED",
            display_name=(
                f"{extraction.location_text}, {extraction.district}"
                if extraction.district != "Unknown"
                else extraction.location_text
            ),
            source="LANDMARK_TEXT",
            confidence=extraction.confidence,
            latitude=node["lat"],
            longitude=node["lng"],
            note="The reported landmark was matched to a configured road graph node.",
        )

    return ResolvedLocation(
        status="NEEDS_CONFIRMATION",
        display_name=extraction.location_text.strip() or "Location not provided",
        source=source.location_method,
        confidence=extraction.confidence,
        note="Provide trusted coordinates or a recognized landmark before using the map.",
    )


def match_node_from_text(text: str) -> str:
    normalized = text.lower()
    alias_map = {
        "punyamata": "punyamata",
        "पुण्यमाता": "punyamata",
        "dhulikhel": "dhulikhel",
        "धुलिखेल": "dhulikhel",
        "panchkhal": "panchkhal",
        "पाँचखाल": "panchkhal",
        "dolalghat": "dolalghat",
        "दोलालघाट": "dolalghat",
        "panauti": "panauti",
        "पनौती": "panauti",
        "kusadevi": "kusadevi",
        "कुशादेवी": "kusadevi",
        "bhumidanda": "bhumidanda",
        "भुमिडाँडा": "bhumidanda",
        "tinpiple": "tinpiple",
        "तीनपिप्ले": "tinpiple",
        "khopasi": "khopasi",
        "खोपासी": "khopasi",
        "kusheshwor": "kusheshwor",
        "कुशेश्वर": "kusheshwor",
        "manthali": "base2",
        "मन्थली": "base2",
        "melamchi": "melmchi",
        "मेलम्ची": "melmchi",
        "helambu": "melmchi",
        "हेलम्बु": "melmchi",
        "banepa": "base",
        "बनेपा": "base",
    }
    for keyword, node_key in alias_map.items():
        if keyword in normalized:
            return node_key

    for key, data in NODES.items():
        if key.lower() in normalized or data["name"].lower() in normalized:
            return key

    return "dolalghat"


def match_known_location(text: str) -> tuple[str | None, str]:
    normalized = text.lower()
    if any(term in normalized for term in ("punyamata", "पुण्यमाता", "dhulikhel", "धुलिखेल")):
        return "dhulikhel-punyamata", "Kavrepalanchok"
    if any(term in normalized for term in ("panchkhal", "पाँचखाल")):
        return "punyamata-panchkhal", "Kavrepalanchok"
    if any(term in normalized for term in ("barhabise", "तातोपानी", "tatopani")):
        return None, "Sindhupalchok"
    return None, "Unknown"


def get_snapped_road_geometry(path_nodes: list[str]) -> list[dict[str, Any]]:
    if not path_nodes or len(path_nodes) < 2:
        return [NODES[node] | {"id": node} for node in path_nodes if node in NODES]

    coord_string = ";".join(
        f"{NODES[node]['lng']},{NODES[node]['lat']}" for node in path_nodes if node in NODES
    )
    url = f"https://router.project-osrm.org/route/v1/driving/{coord_string}?overview=full&geometries=geojson"

    try:
        response = requests.get(url, timeout=3.5)
        if response.status_code == 200:
            data = response.json()
            if data.get("code") == "Ok":
                geojson_points = data["routes"][0]["geometry"]["coordinates"]
                return [{"lat": lat, "lng": lng} for lng, lat in geojson_points]
    except Exception as err:
        print(f"OSRM road snap failed, falling back to graph nodes: {err}")

    return [NODES[node] | {"id": node} for node in path_nodes if node in NODES]


def fallback_extract(report: str) -> HazardExtraction:
    normalized = report.lower()
    if any(term in normalized for term in ("landslide", "पहिरो")):
        hazard = "LANDSLIDE"
    elif any(term in normalized for term in ("flood", "बाढ", "बाढी")):
        hazard = "FLASH_FLOOD"
    elif any(term in normalized for term in ("debris", "गेग्रान")):
        hazard = "DEBRIS_FLOW"
    else:
        hazard = "UNKNOWN"

    full = any(
        term in normalized
        for term in ("blocked", "closed", "बन्द", "पुरै", "cannot pass", "impassable")
    )
    edge, district = match_known_location(report)
    return HazardExtraction(
        hazard_type=hazard,
        location_text=report.strip(),
        district=district,
        road_name="Araniko Highway" if edge else None,
        obstruction="FULL" if full else "PARTIAL",
        severity=4 if full else 3,
        confidence=0.91 if edge and hazard != "UNKNOWN" else 0.62,
        matched_edge=edge,
        secondary_crisis=SecondaryCrisis(),
    )

# ------------------------------------------------------------------------------
# Multi-Base Dijkstra Routing Engine
# ------------------------------------------------------------------------------

def calculate_optimal_route_from_nearest_base(
    blocked_edge: str | None, target_node: str, weather_data: dict | None = None
) -> dict[str, Any]:
    processed_edges = build_processed_edges(weather_data)

    graph = nx.Graph()
    unblocked_graph = nx.Graph()

    for node_id, data in NODES.items():
        graph.add_node(node_id, **data)
        unblocked_graph.add_node(node_id, **data)

    for e in processed_edges:
        edge_kwargs = {
            "travel_time": e["travel_time_minutes"],
            "distance_km": e["distance_km"],
            "risk": e["dynamic_risk"],
            "operational_cost": e["operational_cost"],
            "road": e["road_name"],
            "edge_id": e["edge_id"],
            "effective_speed": e["effective_speed_kmh"],
        }
        graph.add_edge(e["u"], e["v"], **edge_kwargs)
        unblocked_graph.add_edge(e["u"], e["v"], **edge_kwargs)

    blocked_road = None
    if blocked_edge:
        for e in processed_edges:
            if e["edge_id"] == blocked_edge and graph.has_edge(e["u"], e["v"]):
                graph.remove_edge(e["u"], e["v"])
                blocked_road = e["road_name"]
                break

    all_edges_export = []
    for e in processed_edges:
        all_edges_export.append({
            **e,
            "is_blocked": e["edge_id"] == blocked_edge,
        })

    all_nodes_export = [
        {"id": k, "name": v["name"], "lat": v["lat"], "lng": v["lng"], "is_base": "base" in k or "camp" in v["name"].lower()}
        for k, v in NODES.items()
    ]

    base_camps = [k for k, v in NODES.items() if "base" in k or "camp" in v["name"].lower()]

    best_base = None
    best_path = None
    best_eta = float("inf")
    best_distance = float("inf")
    best_baseline_eta = float("inf")
    best_baseline_distance = float("inf")
    best_baseline_path = None

    for base_id in base_camps:
        if nx.has_path(unblocked_graph, base_id, target_node):
            b_path = nx.shortest_path(unblocked_graph, base_id, target_node, weight="operational_cost")
            b_eta = int(nx.path_weight(unblocked_graph, b_path, weight="travel_time"))
            b_dist = round(nx.path_weight(unblocked_graph, b_path, weight="distance_km"), 1)
        else:
            b_path = [base_id, target_node]
            b_eta = 999
            b_dist = 0.0

        if nx.has_path(graph, base_id, target_node):
            path = nx.shortest_path(graph, base_id, target_node, weight="operational_cost")
            eta = int(nx.path_weight(graph, path, weight="travel_time"))
            dist = round(nx.path_weight(graph, path, weight="distance_km"), 1)

            if eta < best_eta:
                best_eta = eta
                best_distance = dist
                best_path = path
                best_base = base_id
                best_baseline_eta = b_eta
                best_baseline_distance = b_dist
                best_baseline_path = b_path

    if best_path and best_base:
        max_risk = max(graph[a][b]["risk"] for a, b in zip(best_path, best_path[1:]))
        snapped_route = get_snapped_road_geometry(best_path)
        snapped_baseline = get_snapped_road_geometry(best_baseline_path)

        legs = []
        for u, v in zip(best_path, best_path[1:]):
            edge_attr = graph[u][v]
            legs.append({
                "from": NODES[u]["name"],
                "to": NODES[v]["name"],
                "road": edge_attr["road"],
                "distance_km": edge_attr["distance_km"],
                "effective_speed_kmh": edge_attr["effective_speed"],
                "dynamic_risk": edge_attr["risk"],
                "travel_time_minutes": edge_attr["travel_time"],
                "operational_cost": edge_attr["operational_cost"],
            })

        primary_road = legs[0]["road"] if legs else "Araniko Highway Corridor"

        return {
            "available": True,
            "origin_base_camp": {
                "id": best_base,
                "name": NODES[best_base]["name"],
                "lat": NODES[best_base]["lat"],
                "lng": NODES[best_base]["lng"],
            },
            "target_location": {
                "id": target_node,
                "name": NODES[target_node]["name"],
                "lat": NODES[target_node]["lat"],
                "lng": NODES[target_node]["lng"],
            },
            "route": snapped_route,
            "waypoints": [NODES[node] | {"id": node} for node in best_path],
            "baseline_route": snapped_baseline,
            "eta_minutes": best_eta,
            "baseline_eta_minutes": best_baseline_eta,
            "delay_minutes": max(0, best_eta - best_baseline_eta),
            "distance_km": best_distance,
            "baseline_distance_km": best_baseline_distance,
            "distance_delta_km": round(best_distance - best_baseline_distance, 1),
            "maximum_edge_risk": max_risk,
            "blocked_edge": blocked_edge,
            "blocked_road": blocked_road,
            "corridor_name": f"{primary_road} Corridor",
            "destination_node": target_node,
            "legs": legs,
            "all_nodes": all_nodes_export,
            "all_edges": all_edges_export,
            "algorithm": "NetworkX Multi-Source Dijkstra Engine (Operational Cost = Time + 4.0 × Risk)",
            "objective": "shortest_path_with_dynamic_terrain_and_closure_avoidance",
        }
    else:
        default_base = "base"
        return {
            "available": False,
            "origin_base_camp": {
                "id": default_base,
                "name": NODES[default_base]["name"],
                "lat": NODES[default_base]["lat"],
                "lng": NODES[default_base]["lng"],
            },
            "target_location": {
                "id": target_node,
                "name": NODES[target_node]["name"],
                "lat": NODES[target_node]["lat"],
                "lng": NODES[target_node]["lng"],
            },
            "route": [],
            "waypoints": [],
            "baseline_route": get_snapped_road_geometry([default_base, target_node]),
            "eta_minutes": None,
            "baseline_eta_minutes": None,
            "delay_minutes": None,
            "distance_km": None,
            "baseline_distance_km": None,
            "distance_delta_km": None,
            "maximum_edge_risk": None,
            "blocked_edge": blocked_edge,
            "blocked_road": blocked_road,
            "corridor_name": "Blocked Corridor",
            "destination_node": target_node,
            "legs": [],
            "all_nodes": all_nodes_export,
            "all_edges": all_edges_export,
            "algorithm": "NetworkX Multi-Source Dijkstra Engine",
            "objective": "no traversable ground path from any base camp",
        }

# ------------------------------------------------------------------------------
# FastAPI Endpoints
# ------------------------------------------------------------------------------

@app.get("/api/health")
def health_check():
    token_configured = bool(os.getenv("HF_TOKEN") or os.getenv("HF_TOKEN2"))
    return {
        "status": "ready" if token_configured else "not_ready",
        "live_ready": token_configured,
        "version": "0.2.0",
        "model_name": os.getenv("HF_GEMMA_MODEL", "google/gemma-2-9b-it"),
        "asr_model_name": os.getenv("HF_ASR_MODEL", "openai/whisper-large-v3"),
        "timestamp": now_iso(),
    }


@app.get("/api/evaluation/latest")
def latest_evaluation():
    if not EVALUATION_RESULTS_PATH.exists():
        return {
            "status": "NOT_RUN",
            "run_valid": False,
            "requested_cases": 0,
            "completed_cases": 0,
        }
    try:
        return json.loads(EVALUATION_RESULTS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="Latest evaluation results are unreadable") from exc


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@app.post("/api/analyze/stream")
async def analyze_incident_stream(request: AnalyzeRequest):
    async def event_generator():
        incident_id = f"INC-{uuid.uuid4().hex[:8].upper()}"
        reported_at = now_iso()
        tool_trace: list[ToolTrace] = []
        gemma_execution: list[GemmaExecutionStep] = []
        model_name = os.getenv("HF_GEMMA_MODEL", "google/gemma-2-9b-it")
        audio_transcript = None
        sms_expanded = False
        effective_request = request

        queue: asyncio.Queue[tuple[str, dict]] = asyncio.Queue()

        def push_event(event: str, data: dict):
            queue.put_nowait((event, data))

        try:
            if request.sms_payload:
                sms_expanded = True
                yield sse("status", {"stage": "sms_processing", "message": f"Expanding low-bandwidth SMS payload: '{request.sms_payload}'..."})

            if request.audio_data_url:
                yield sse("status", {"stage": "transcribing", "message": "Transcribing voice report via OpenAI Whisper..."})
                audio_transcript = await transcribe_voice_report(request.audio_data_url)
                combined = "\n\n".join(p for p in (request.report.strip(), audio_transcript) if p)
                effective_request = request.model_copy(update={"report": combined})
                yield sse("status", {"stage": "transcribed", "message": "Voice report transcribed."})

            yield sse("status", {"stage": "extracting", "message": "Gemma 2 AI analyzing hazard & cascading secondary crisis risks..."})

            def on_extraction_token(token_text: str):
                push_event("token", {"stage": "extracting", "token": token_text})

            extract_task = asyncio.create_task(
                extract_with_gemma_stream(effective_request, sse_callback=on_extraction_token)
            )

            while not extract_task.done():
                while not queue.empty():
                    ev, dt = queue.get_nowait()
                    yield sse(ev, dt)
                await asyncio.sleep(0.02)

            while not queue.empty():
                ev, dt = queue.get_nowait()
                yield sse(ev, dt)

            extraction, gemma_success, full_extraction_str = extract_task.result()
            model_mode = "hugging_face" if gemma_success else "deterministic_fallback"

            yield sse("status", {
                "stage": "extracted",
                "message": f"Identified {extraction.hazard_type} near {extraction.location_text}",
                "data": extraction.model_dump(),
            })

            if request.source.latitude is not None and request.source.longitude is not None:
                target_node = nearest_graph_node(request.source.latitude, request.source.longitude)
            else:
                target_node = match_node_from_text(f"{extraction.location_text} {effective_request.report}")
                if extraction.matched_edge and EDGE_TO_HAZARD_NODE.get(extraction.matched_edge):
                    target_node = EDGE_TO_HAZARD_NODE[extraction.matched_edge]
            resolved_location = resolve_incident_location(extraction, request.source, target_node)
            yield sse("status", {"stage": "located", "message": f"Location resolved: {resolved_location.display_name}"})

            yield sse("status", {"stage": "verifying", "message": "Cross-checking GDELT live news sources..."})
            verification = await search_hazard_news(
                location=extraction.location_text, district=extraction.district, hazard=extraction.hazard_type,
            )
            yield sse("status", {"stage": "verified", "message": verification.summary})

            yield sse("status", {"stage": "routing", "message": "Running Dijkstra's shortest path algorithm across base camps..."})
            route_data = calculate_optimal_route_from_nearest_base(
                blocked_edge=extraction.matched_edge, target_node=target_node,
            )
            yield sse("status", {
                "stage": "routed",
                "message": f"Dijkstra route via {route_data.get('origin_base_camp', {}).get('name')}, ETA {route_data.get('eta_minutes')} min, Distance {route_data.get('distance_km')} km",
            })

            rescue_plan = evaluate_rescue_mode(mission=request.mission, route=route_data)
            affected_areas = [AffectedArea.model_validate(a) for a in NEPAL_EXPOSURE]

            yield sse("status", {"stage": "deciding", "message": "Gemma 2 AI streaming commander decision tokens..."})

            def on_decision_token(token_text: str):
                push_event("token", {"stage": "deciding", "token": token_text})

            decision_task = asyncio.create_task(
                synthesize_gemma_decision_stream(
                    extraction=extraction, verification=verification, route=route_data,
                    plan=rescue_plan, mission=request.mission, sse_callback=on_decision_token,
                )
            )

            while not decision_task.done():
                while not queue.empty():
                    ev, dt = queue.get_nowait()
                    yield sse(ev, dt)
                await asyncio.sleep(0.02)

            while not queue.empty():
                ev, dt = queue.get_nowait()
                yield sse(ev, dt)

            gemma_decision = decision_task.result()

            brief = (
                f"OPERATIONAL BRIEF [{incident_id}]: {gemma_decision.situation_summary} "
                f"Nearest Base: {route_data.get('origin_base_camp', {}).get('name')}. "
                f"Mode: {rescue_plan.recommended_mode}."
            )

            final = IncidentAnalysis(
                incident_id=incident_id, extraction=extraction, verification=verification,
                affected_areas=affected_areas, rescue_plan=rescue_plan, route=route_data,
                gemma_brief=brief, gemma_decision=gemma_decision, gemma_execution=gemma_execution,
                tool_trace=tool_trace, model_name=model_name, model_mode=model_mode,
                source=request.source, audio_transcript=audio_transcript, sms_expanded=sms_expanded,
                resolved_location=resolved_location, reported_at=reported_at, valid_for_minutes=120,
            )
            yield sse("final", json.loads(final.model_dump_json()))

        except (RuntimeError, ValueError) as exc:
            yield sse("error", {"message": str(exc)})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)