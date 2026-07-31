from __future__ import annotations

import asyncio
import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal

import httpx
import networkx as nx
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import InferenceClient
from pydantic import BaseModel, Field, ValidationError

app = FastAPI(title="RescuER-Gemma Command API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------------------
# Data Models
# ------------------------------------------------------------------------------

class MissionContext(BaseModel):
    people_at_risk: int = Field(default=8, ge=0, le=5000)
    critical_casualties: int = Field(default=0, ge=0, le=500)
    landing_zone_confirmed: bool = False
    aviation_weather: Literal["CLEAR", "LIMITED_WINDOW", "UNSAFE", "UNKNOWN"] = "UNKNOWN"
    daylight: bool = True


class AnalyzeRequest(BaseModel):
    report: str = Field(min_length=3, max_length=3000)
    photo_data_url: str | None = Field(default=None, max_length=8_000_000)
    mission: MissionContext = Field(default_factory=MissionContext)


class HazardExtraction(BaseModel):
    hazard_type: Literal["LANDSLIDE", "FLASH_FLOOD", "DEBRIS_FLOW", "ROAD_DAMAGE", "UNKNOWN"]
    location_text: str
    district: str
    road_name: str | None = None
    obstruction: Literal["FULL", "PARTIAL", "UNKNOWN"]
    severity: int = Field(ge=1, le=5)
    confidence: float = Field(ge=0, le=1)
    matched_edge: str | None = None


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


class IncidentAnalysis(BaseModel):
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
    reported_at: str
    valid_for_minutes: int = 120

# ------------------------------------------------------------------------------
# Graph Constants & Topology
# ------------------------------------------------------------------------------

NODES = {
    "base": {"name": "APF Base, Banepa", "lat": 27.6325, "lng": 85.5214},
    "dhulikhel": {"name": "Dhulikhel Chowk", "lat": 27.6223, "lng": 85.5426},
    "punyamata": {"name": "Punyamata Bridge", "lat": 27.6269, "lng": 85.5700},
    "panchkhal": {"name": "Panchkhal", "lat": 27.6488, "lng": 85.6160},
    "dolalghat": {"name": "Dolalghat Relief Point", "lat": 27.6388, "lng": 85.7020},
    "panauti": {"name": "Panauti Junction", "lat": 27.5849, "lng": 85.5148},
    "kusadevi": {"name": "Kusadevi", "lat": 27.5710, "lng": 85.5760},
    "bhumidanda": {"name": "Bhumidanda", "lat": 27.5900, "lng": 85.6310},
    "tinpiple": {"name": "Tin Piple", "lat": 27.6180, "lng": 85.6660},
    "khopasi": {"name": "Khopasi Bridge", "lat": 27.563023, "lng": 85.538698},
    "kusheshwor": {"name": "Kusheshwor", "lat": 27.442829, "lng": 85.825769},
    "base2": {"name": "APF Base Camp, Manthali", "lat": 27.419679, "lng": 85.849610},
    "melmchi": {"name": "Helambu", "lat": 27.796299, "lng": 85.571351},
    "base3": {"name": "Melamchi Relief Camp", "lat": 27.763786, "lng": 85.427265},
}

EDGES = [
    ("base", "dhulikhel", 8, 5.1, 1, "Araniko Highway", "base-dhulikhel"),
    ("dhulikhel", "punyamata", 7, 4.2, 2, "Araniko Highway", "dhulikhel-punyamata"),
    ("punyamata", "panchkhal", 10, 6.3, 2, "Araniko Highway", "punyamata-panchkhal"),
    ("panchkhal", "dolalghat", 24, 14.8, 2, "Araniko Highway", "panchkhal-dolalghat"),
    ("base", "panauti", 13, 8.1, 1, "Banepa-Panauti Road", "base-panauti"),
    ("panauti", "kusadevi", 15, 9.3, 2, "Panauti-Kusadevi Road", "panauti-kusadevi"),
    ("kusadevi", "bhumidanda", 18, 11.2, 2, "Bhumidanda Road", "kusadevi-bhumidanda"),
    ("bhumidanda", "tinpiple", 17, 10.5, 2, "Bhumidanda Road", "bhumidanda-tinpiple"),
    ("tinpiple", "dolalghat", 21, 13.0, 2, "Dolalghat Link Road", "tinpiple-dolalghat"),
    ("base2", "kusheshwor", 25, 18.5, 2, "BP Highway", "base2-kusheshwor"),
    ("kusheshwor", "dolalghat", 35, 22.0, 3, "BP Highway", "kusheshwor-dolalghat"),
    ("base3", "melmchi", 12, 7.5, 2, "Melamchi Road", "base3-melamchi"),
    ("melmchi", "panchkhal", 30, 21.0, 3, "Helambu-Panchkhal Feeder", "melamchi-panchkhal"),
]

EDGE_HAZARD_TARGET = {
    "base-dhulikhel": "dhulikhel",
    "dhulikhel-punyamata": "punyamata",
    "punyamata-panchkhal": "punyamata",
    "panchkhal-dolalghat": "panchkhal",
    "base-panauti": "panauti",
    "panauti-kusadevi": "kusadevi",
    "kusadevi-bhumidanda": "bhumidanda",
    "bhumidanda-tinpiple": "tinpiple",
    "tinpiple-dolalghat": "tinpiple",
}

EDGE_TO_HAZARD_NODE = {
    "base-dhulikhel": "dhulikhel",
    "dhulikhel-punyamata": "punyamata",
    "punyamata-panchkhal": "panchkhal",
    "panchkhal-dolalghat": "dolalghat",
    "base-panauti": "panauti",
    "panauti-kusadevi": "kusadevi",
    "kusadevi-bhumidanda": "bhumidanda",
    "bhumidanda-tinpiple": "tinpiple",
    "tinpiple-dolalghat": "dolalghat",
}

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

# ------------------------------------------------------------------------------
# Helper Functions & Automatic Parsing
# ------------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def match_node_from_text(text: str) -> str:
    """Parses user input text to match target graph nodes dynamically."""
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
    )

# ------------------------------------------------------------------------------
# Multi-Base Routing Engine
# ------------------------------------------------------------------------------

def calculate_optimal_route_from_nearest_base(
    blocked_edge: str | None, target_node: str
) -> dict[str, Any]:
    """Calculates route from the nearest base camp to parsed incident location."""
    graph = nx.Graph()
    for node_id, data in NODES.items():
        graph.add_node(node_id, **data)

    for start, end, minutes, distance, risk, road, edge_id in EDGES:
        graph.add_edge(
            start,
            end,
            travel_time=minutes,
            distance_km=distance,
            risk=risk,
            operational_cost=minutes + risk * 2,
            road=road,
            edge_id=edge_id,
        )

    blocked_road = None
    if blocked_edge:
        for start, end, _, _, _, road, edge_id in EDGES:
            if edge_id == blocked_edge and graph.has_edge(start, end):
                graph.remove_edge(start, end)
                blocked_road = road
                break

    base_camps = [k for k, v in NODES.items() if "base" in k or "camp" in v["name"].lower()]

    best_base = None
    best_path = None
    best_eta = float("inf")
    best_distance = float("inf")
    best_baseline_eta = float("inf")
    best_baseline_path = None

    for base_id in base_camps:
        unblocked_graph = nx.Graph()
        for node_id, data in NODES.items():
            unblocked_graph.add_node(node_id, **data)
        for start, end, minutes, distance, risk, road, edge_id in EDGES:
            unblocked_graph.add_edge(
                start, end, travel_time=minutes, distance_km=distance, risk=risk,
                operational_cost=minutes + risk * 2, road=road, edge_id=edge_id
            )

        if nx.has_path(unblocked_graph, base_id, target_node):
            b_path = nx.shortest_path(unblocked_graph, base_id, target_node, weight="operational_cost")
            b_eta = int(nx.path_weight(unblocked_graph, b_path, weight="travel_time"))
        else:
            b_path = [base_id, target_node]
            b_eta = 999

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
                best_baseline_path = b_path

    if best_path and best_base:
        max_risk = max(graph[a][b]["risk"] for a, b in zip(best_path, best_path[1:]))
        snapped_route = get_snapped_road_geometry(best_path)
        snapped_baseline = get_snapped_road_geometry(best_baseline_path)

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
            "maximum_edge_risk": max_risk,
            "blocked_edge": blocked_edge,
            "blocked_road": blocked_road,
            "destination_node": target_node,
            "algorithm": "NetworkX Multi-Source Dijkstra / Nearest Base Camp + OSRM Road Snap",
            "objective": "automatic_location_parsing_and_nearest_base_selection",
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
            "maximum_edge_risk": None,
            "blocked_edge": blocked_edge,
            "blocked_road": blocked_road,
            "destination_node": target_node,
            "algorithm": "NetworkX Multi-Source Dijkstra",
            "objective": "no traversable ground path from any base camp",
        }

# ------------------------------------------------------------------------------
# HF Client & Schemas
# ------------------------------------------------------------------------------

def gemma_client(model: str | None = None) -> InferenceClient:
    token = os.getenv("HF_TOKEN") or os.getenv("HF_TOKEnn")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is not configured")
    return InferenceClient(
        model=model or os.getenv("HF_GEMMA_MODEL", "google/gemma-3-27b-it"),
        provider=os.getenv("HF_PROVIDER", "auto"),
        token=token,
    )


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
    },
    "required": [
        "hazard_type",
        "location_text",
        "district",
        "road_name",
        "obstruction",
        "severity",
        "confidence",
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
# Pipeline Functions
# ------------------------------------------------------------------------------

async def extract_with_gemma(request: AnalyzeRequest) -> tuple[HazardExtraction, bool]:
    try:
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Extract the Nepal disaster field report. Use only details supported by the "
                    "report or image. Do not invent GPS coordinates.\n\nREPORT:\n" + request.report
                ),
            }
        ]
        if request.photo_data_url:
            content.append({"type": "image_url", "image_url": {"url": request.photo_data_url}})

        client = gemma_client()
        response = await asyncio.to_thread(
            client.chat_completion,
            messages=[
                {
                    "role": "system",
                    "content": "You are RescuER-Gemma. Extract structured disaster report data to JSON.",
                },
                {"role": "user", "content": content},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "incident_extraction", "schema": INCIDENT_SCHEMA, "strict": True},
            },
            temperature=0,
            max_tokens=500,
        )
        payload = json.loads(response.choices[0].message.content)
        edge, known_district = match_known_location(
            f"{payload.get('location_text', '')} {payload.get('district', '')}"
        )
        payload["matched_edge"] = edge
        if known_district != "Unknown":
            payload["district"] = known_district
        return HazardExtraction.model_validate(payload), True
    except Exception as e:
        print(f"Gemma extraction failed ({e}), using fallback.")
        return fallback_extract(request.report), False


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


async def synthesize_gemma_decision(
    extraction: HazardExtraction,
    verification: VerificationResult,
    route: dict[str, Any],
    plan: RescuePlan,
    mission: MissionContext,
) -> GemmaDecision:
    prompt = f"""
SITUATION BRIEF:
- Hazard: {extraction.hazard_type} at {extraction.location_text} ({extraction.district})
- Selected Base Camp: {route.get('origin_base_camp', {}).get('name')}
- Destination Node: {route.get('target_location', {}).get('name')}
- ETA: {route.get('eta_minutes')} mins
- Rescue Mode: {plan.recommended_mode}

Provide operational summary JSON matching schema.
"""
    try:
        client = gemma_client()
        response = await asyncio.to_thread(
            client.chat_completion,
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
        )
        return GemmaDecision.model_validate(json.loads(response.choices[0].message.content))
    except Exception:
        return GemmaDecision(
            situation_summary=f"{extraction.hazard_type} at {extraction.location_text}.",
            evidence_assessment=verification.summary,
            recommended_mode=plan.recommended_mode,
            priority_actions=["Dispatch units from nearest base camp", "Verify road status"],
            uncertainties=["Monsoon weather impact"],
            commander_message_en=f"Dispatched from {route.get('origin_base_camp', {}).get('name')}.",
            commander_message_ne=f"निकटतम बेस क्याम्पबाट उद्धार टोली परिचालन गरिएको छ।",
            decision_confidence=0.8,
        )

# ------------------------------------------------------------------------------
# API Endpoints
# ------------------------------------------------------------------------------

@app.get("/api/health")
def health_check():
    return {"status": "ok", "version": "0.2.0", "timestamp": now_iso()}


@app.post("/api/analyze", response_model=IncidentAnalysis)
async def analyze_incident(request: AnalyzeRequest):
    incident_id = f"INC-{uuid.uuid4().hex[:8].upper()}"
    reported_at = now_iso()
    tool_trace: list[ToolTrace] = []
    gemma_execution: list[GemmaExecutionStep] = []
    model_name = os.getenv("HF_GEMMA_MODEL", "google/gemma-3-27b-it")

    # Step 1: Extraction
    gemma_execution.append(
        GemmaExecutionStep(
            order=1,
            stage="HF_REQUEST",
            label="Hazard Extraction",
            model=model_name,
            detail="Submitting text report for extraction.",
        )
    )

    extraction, gemma_success = await extract_with_gemma(request)
    model_mode = "hugging_face" if gemma_success else "deterministic_fallback"

    # Step 2: Auto-parse Location & Target Graph Node
    target_node = match_node_from_text(f"{extraction.location_text} {request.report}")
    if extraction.matched_edge and EDGE_TO_HAZARD_NODE.get(extraction.matched_edge):
        target_node = EDGE_TO_HAZARD_NODE[extraction.matched_edge]

    # Step 3: News Verification
    verification = await search_hazard_news(
        location=extraction.location_text,
        district=extraction.district,
        hazard=extraction.hazard_type,
    )

    # Step 4: Route Calculation & Nearest Base Camp Selection
    tool_trace.append(
        ToolTrace(
            tool="calculate_optimal_route_from_nearest_base",
            status="COMPLETED",
            detail=f"Parsed target '{NODES[target_node]['name']}'. Selected optimal base camp.",
        )
    )
    route_data = calculate_optimal_route_from_nearest_base(
        blocked_edge=extraction.matched_edge, target_node=target_node
    )

    # Step 5: Plan & Decision
    rescue_plan = evaluate_rescue_mode(mission=request.mission, route=route_data)
    affected_areas = [AffectedArea.model_validate(area) for area in NEPAL_EXPOSURE]

    gemma_decision = await synthesize_gemma_decision(
        extraction=extraction,
        verification=verification,
        route=route_data,
        plan=rescue_plan,
        mission=request.mission,
    )

    brief = (
        f"OPERATIONAL BRIEF [{incident_id}]: {gemma_decision.situation_summary} "
        f"Nearest Base: {route_data.get('origin_base_camp', {}).get('name')}. "
        f"Target: {route_data.get('target_location', {}).get('name')}. "
        f"Mode: {rescue_plan.recommended_mode}."
    )

    return IncidentAnalysis(
        incident_id=incident_id,
        extraction=extraction,
        verification=verification,
        affected_areas=affected_areas,
        rescue_plan=rescue_plan,
        route=route_data,
        gemma_brief=brief,
        gemma_decision=gemma_decision,
        gemma_execution=gemma_execution,
        tool_trace=tool_trace,
        model_name=model_name,
        model_mode=model_mode,
        reported_at=reported_at,
        valid_for_minutes=120,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)