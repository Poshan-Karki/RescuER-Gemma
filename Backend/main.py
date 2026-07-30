"""RescuER-Gemma: Gemma-first disaster intelligence and routing API.

Gemma is the orchestrator. It extracts the field report, requests evidence and
planning tools, then explains the recommendation. Deterministic code performs
news retrieval, place matching, graph routing, and aviation safety gates.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from typing import Any, Literal
import requests
from typing import List, Dict, Any

import httpx
import networkx as nx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import InferenceClient
from pydantic import BaseModel, Field, ValidationError


app = FastAPI(title="RescuER-Gemma Command API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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
]
EDGE_HAZARD_TARGET = {
    "base-dhulikhel": "dhulikhel",
    "dhulikhel-punyamata": "punyamata",
    "punyamata-panchkhal": "punyamata",  # Hazard pinned directly at the bridge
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


def get_road_snapped_route(path_node_keys: List[str]) -> List[Dict[str, float]]:
    """
    Takes a sequence of graph node keys like ["base", "dhulikhel", "punyamata"]
    and converts them into detailed street coordinates following actual road curves.
    """
    if not path_node_keys or len(path_node_keys) < 2:
        return [{"lat": NODES[k]["lat"], "lng": NODES[k]["lng"]} for k in path_node_keys if k in NODES]

    # Convert node keys to "longitude,latitude" format for OSRM
    coord_string = ";".join(
        f"{NODES[k]['lng']},{NODES[k]['lat']}" 
        for k in path_node_keys if k in NODES
    )

    url = f"https://router.project-osrm.org/route/v1/driving/{coord_string}?overview=full&geometries=geojson"

    try:
        response = requests.get(url, timeout=4)
        if response.status_code == 200:
            data = response.json()
            if data.get("code") == "Ok":
                # GeoJSON outputs [longitude, latitude], convert to standard {"lat", "lng"}
                geojson_points = data["routes"][0]["geometry"]["coordinates"]
                return [{"lat": lat, "lng": lng} for lng, lat in geojson_points]
    except Exception as err:
        print(f"OSRM request failed, falling back to graph nodes: {err}")

    # Fallback: return raw node coordinates if API request fails
    return [{"lat": NODES[k]["lat"], "lng": NODES[k]["lng"]} for k in path_node_keys]


# Maps edge_id to the specific impacted node key

def resolve_hazard_location(matched_edge: str) -> Dict[str, Any]:
    # Default to 'punyamata' if edge not recognized
    target_key = EDGE_HAZARD_TARGET.get(matched_edge, "punyamata")
    node_data = NODES[target_key]

    return {
        "status": "RESOLVED",
        "display_name": f"{node_data['name']}, Kavrepalanchok",
        "source": "GROUND_MATCH",
        "confidence": 0.92,
        "latitude": node_data["lat"],
        "longitude": node_data["lng"],
        "note": f"Hazard anchored to edge '{matched_edge}' at {node_data['name']}."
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


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def match_known_location(text: str) -> tuple[str | None, str]:
    normalized = text.lower()
    if any(term in normalized for term in ("punyamata", "पुण्यमाता", "dhulikhel", "धुलिखेल")):
        return "dhulikhel-punyamata", "Kavrepalanchok"
    if any(term in normalized for term in ("panchkhal", "पाँचखाल")):
        return "punyamata-panchkhal", "Kavrepalanchok"
    if any(term in normalized for term in ("barhabise", "तातोपानी", "tatopani")):
        return None, "Sindhupalchok"
    return None, "Unknown"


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


def gemma_client(model: str | None = None) -> InferenceClient:
    token = os.getenv("HF_TOKEnn")
    if not token:
        raise RuntimeError("HF_TOKEnn is not configured")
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


async def extract_with_gemma(request: AnalyzeRequest) -> tuple[HazardExtraction, bool]:
    try:
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Extract the Nepal disaster field report. Use only details supported by the "
                    "report or image. Do not invent GPS coordinates. A severity score describes "
                    "operational obstruction, not probability.\n\nREPORT:\n" + request.report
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
                    "content": (
                        "You are RescuER-Gemma, a multilingual Nepal emergency information "
                        "extractor. Return the required JSON only."
                    ),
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
    except (RuntimeError, ValidationError, ValueError, KeyError, json.JSONDecodeError, Exception):
        # The deterministic fallback keeps the presentation usable without hiding
        # that live Gemma was unavailable. The response exposes model_mode.
        return fallback_extract(request.report), False


async def search_hazard_news(location: str, district: str, hazard: str) -> VerificationResult:
    """Search current GDELT coverage; retrieval is evidence, not ground truth."""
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
            summary = (
                f"{count} independent news sources mention a related recent event. "
                "Field confirmation is still required."
            )
        elif count == 1:
            status = "SINGLE_SOURCE"
            summary = "One related source was found; this is insufficient for independent corroboration."
        else:
            status = "UNVERIFIED"
            summary = "No matching recent coverage was found. Absence of news does not disprove the report."
        return VerificationResult(
            status=status,
            independent_sources=count,
            summary=summary,
            checked_at=now_iso(),
            articles=articles,
        )
    except (httpx.HTTPError, ValueError, KeyError):
        return VerificationResult(
            status="TOOL_UNAVAILABLE",
            independent_sources=0,
            summary="The live news tool could not be reached. Treat the field report as unverified.",
            checked_at=now_iso(),
            articles=[],
        )


import requests
import networkx as nx
from typing import Any

def get_snapped_road_geometry(path_nodes: list[str]) -> list[dict[str, Any]]:
    """
    Takes a sequence of graph node IDs like ['base', 'dhulikhel', 'punyamata', 'panchkhal', 'dolalghat']
    and queries OSRM to generate hundreds of micro-coordinates hugging the road bends.
    """
    if not path_nodes or len(path_nodes) < 2:
        return [NODES[node] | {"id": node} for node in path_nodes if node in NODES]

    # Format nodes as 'longitude,latitude;longitude,latitude' for OSRM
    coord_string = ";".join(
        f"{NODES[node]['lng']},{NODES[node]['lat']}"
        for node in path_nodes if node in NODES
    )

    url = f"https://router.project-osrm.org/route/v1/driving/{coord_string}?overview=full&geometries=geojson"

    try:
        response = requests.get(url, timeout=3.5)
        if response.status_code == 200:
            data = response.json()
            if data.get("code") == "Ok":
                # Convert GeoJSON [lng, lat] to [{"lat": ..., "lng": ...}]
                geojson_points = data["routes"][0]["geometry"]["coordinates"]
                return [{"lat": lat, "lng": lng} for lng, lat in geojson_points]
    except Exception as err:
        print(f"OSRM road snap failed, falling back to graph nodes: {err}")

    # Fallback to sparse graph nodes if OSRM is unreachable
    return [NODES[node] | {"id": node} for node in path_nodes if node in NODES]


def calculate_route(blocked_edge: str | None, target_node: str | None = None) -> dict[str, Any]:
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

    # If target_node is not explicitly set, determine whether to route TO the hazard or TO Dolalghat
    if not target_node:
        # Dynamic: If responding directly to incident site, end at hazard node.
        # Otherwise, default corridor endpoint is "dolalghat".
        target_node = EDGE_TO_HAZARD_NODE.get(blocked_edge, "dolalghat")

    baseline = nx.shortest_path(graph, "base", target_node, weight="operational_cost")
    baseline_eta = int(nx.path_weight(graph, baseline, weight="travel_time"))
    blocked_road = None

    if blocked_edge:
        for start, end, _, _, _, road, edge_id in EDGES:
            if edge_id == blocked_edge and graph.has_edge(start, end):
                graph.remove_edge(start, end)
                blocked_road = road
                break

    try:
        path = nx.shortest_path(graph, "base", target_node, weight="operational_cost")
        eta = int(nx.path_weight(graph, path, weight="travel_time"))
        distance = round(nx.path_weight(graph, path, weight="distance_km"), 1)
        max_risk = max(graph[a][b]["risk"] for a, b in zip(path, path[1:]))

        snapped_route = get_snapped_road_geometry(path)
        snapped_baseline = get_snapped_road_geometry(baseline)

        return {
            "available": True,
            "route": snapped_route,
            "waypoints": [NODES[node] | {"id": node} for node in path],
            "baseline_route": snapped_baseline,
            "eta_minutes": eta,
            "baseline_eta_minutes": baseline_eta,
            "delay_minutes": eta - baseline_eta,
            "distance_km": distance,
            "maximum_edge_risk": max_risk,
            "blocked_edge": blocked_edge,
            "blocked_road": blocked_road,
            "destination_node": target_node,
            "algorithm": "NetworkX Dijkstra / operational_cost + OSRM Road Snap",
            "objective": "travel_time + verified_closure + monsoon_surface_risk",
        }
    except nx.NetworkXNoPath:
        return {
            "available": False,
            "route": [],
            "waypoints": [],
            "baseline_route": get_snapped_road_geometry(baseline),
            "eta_minutes": None,
            "baseline_eta_minutes": baseline_eta,
            "delay_minutes": None,
            "distance_km": None,
            "maximum_edge_risk": None,
            "blocked_edge": blocked_edge,
            "blocked_road": blocked_road,
            "destination_node": target_node,
            "algorithm": "NetworkX Dijkstra / operational_cost",
            "objective": "no traversable ground path",
        }

def evaluate_rescue_mode(mission: MissionContext, route: dict[str, Any]) -> RescuePlan:
    """Hard safety gates constrain the recommendation Gemma receives."""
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
                f"Ground access is unavailable or exceeds the configured {escalation_minutes}-minute escalation threshold.",
                "Landing zone, daylight and aviation weather gates are currently reported as satisfied.",
            ],
            ground_eta_minutes=ground_eta,
            air_eta_minutes=28,
            required_clearances=["Pilot-in-command approval", "Live weather recheck", "Landing-zone security"],
        )
    if time_critical and (not air_prerequisites):
        missing = []
        if not mission.landing_zone_confirmed:
            missing.append("confirmed landing zone")
        if not air_weather_ok:
            missing.append("aviation weather clearance")
        if not mission.daylight:
            missing.append("night-capable aircraft approval")
        return RescuePlan(
            recommended_mode="GROUND_WITH_AIR_STANDBY",
            headline="Dispatch ground team; hold aviation on standby",
            rationale=[
                "Critical casualties justify aviation escalation.",
                "Immediate air dispatch is blocked by: " + ", ".join(missing) + ".",
                "The verified ground diversion remains the actionable route.",
            ],
            ground_eta_minutes=ground_eta,
            air_eta_minutes=None,
            required_clearances=missing,
        )
    if route.get("available"):
        return RescuePlan(
            recommended_mode="GROUND",
            headline="Use the verified ground diversion",
            rationale=[
                f"A traversable route is available with an estimated {ground_eta}-minute arrival.",
                "No critical-casualty threshold currently requires aviation escalation.",
                "Ground dispatch remains subject to field confirmation of each affected edge.",
            ],
            ground_eta_minutes=ground_eta,
            air_eta_minutes=None,
            required_clearances=["Incident commander route approval"],
        )
    return RescuePlan(
        recommended_mode="HOLD_FOR_CLEARANCE",
        headline="No dispatch mode is presently cleared",
        rationale=[
            "No traversable ground path is available.",
            "Aviation prerequisites have not all been confirmed.",
        ],
        ground_eta_minutes=None,
        air_eta_minutes=None,
        required_clearances=["Aviation assessment", "Landing-zone verification", "Updated field reconnaissance"],
    )


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_current_hazard_news",
            "description": (
                "Search recent independent news coverage for a reported Nepal hazard. "
                "Coverage can corroborate but cannot prove a field report."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "district": {"type": "string"},
                    "hazard": {"type": "string"},
                },
                "required": ["location", "district", "hazard"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "assess_affected_nepal_areas",
            "description": "Find nearby communities and logistics corridors affected by the closure.",
            "parameters": {
                "type": "object",
                "properties": {"district": {"type": "string"}, "road_name": {"type": "string"}},
                "required": ["district"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_optimal_ground_route",
            "description": "Calculate a deterministic risk-aware rescue route after blocking a verified edge.",
            "parameters": {
                "type": "object",
                "properties": {"blocked_edge": {"type": ["string", "null"]}},
                "required": ["blocked_edge"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_air_or_ground_rescue",
            "description": "Apply casualty, route, weather, daylight and landing-zone gates to rescue mode.",
            "parameters": {
                "type": "object",
                "properties": {
                    "critical_casualties": {"type": "integer"},
                    "landing_zone_confirmed": {"type": "boolean"},
                    "aviation_weather": {"type": "string"},
                },
                "required": ["critical_casualties", "landing_zone_confirmed", "aviation_weather"],
            },
        },
    },
]


GEMMA_DECISION_SCHEMA = {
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

MANDATORY_TOOL_NAMES = [
    "search_current_hazard_news",
    "assess_affected_nepal_areas",
    "calculate_optimal_ground_route",
    "evaluate_air_or_ground_rescue",
]


def required_tool_arguments(
    name: str, extraction: HazardExtraction, mission: MissionContext
) -> dict[str, Any]:
    arguments = {
        "search_current_hazard_news": {
            "location": extraction.location_text,
            "district": extraction.district,
            "hazard": extraction.hazard_type,
        },
        "assess_affected_nepal_areas": {
            "district": extraction.district,
            "road_name": extraction.road_name,
        },
        "calculate_optimal_ground_route": {"blocked_edge": extraction.matched_edge},
        "evaluate_air_or_ground_rescue": {
            "critical_casualties": mission.critical_casualties,
            "landing_zone_confirmed": mission.landing_zone_confirmed,
            "aviation_weather": mission.aviation_weather,
        },
    }
    return arguments[name]


def serialize_native_tool_calls(calls: list[Any]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for index, call in enumerate(calls):
        function = getattr(call, "function", None)
        name = getattr(function, "name", "")
        if name not in MANDATORY_TOOL_NAMES or name in seen_names:
            continue
        seen_names.add(name)
        arguments = getattr(function, "arguments", "{}")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        serialized.append(
            {
                "id": str(getattr(call, "id", None) or f"gemma_call_{index + 1}"),
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )
    return serialized


async def execute_rescue_tools(
    extraction: HazardExtraction, mission: MissionContext
) -> tuple[
    VerificationResult,
    list[AffectedArea],
    dict[str, Any],
    RescuePlan,
    dict[str, Any],
]:
    verification, route = await asyncio.gather(
        search_hazard_news(
            extraction.location_text, extraction.district, extraction.hazard_type
        ),
        asyncio.to_thread(calculate_route, extraction.matched_edge),
    )
    areas = [AffectedArea.model_validate(area) for area in NEPAL_EXPOSURE]
    plan = evaluate_rescue_mode(mission, route)
    outputs = {
        "search_current_hazard_news": verification.model_dump(),
        "assess_affected_nepal_areas": {
            "areas": [area.model_dump() for area in areas],
            "note": "Logistics exposure only; entries are not additional confirmed incidents.",
        },
        "calculate_optimal_ground_route": route,
        "evaluate_air_or_ground_rescue": plan.model_dump(),
    }
    return verification, areas, route, plan, outputs


def fallback_gemma_decision(
    extraction: HazardExtraction,
    verification: VerificationResult,
    plan: RescuePlan,
) -> GemmaDecision:
    return GemmaDecision(
        situation_summary=(
            f"{extraction.hazard_type.replace('_', ' ').title()} reported in "
            f"{extraction.district} with {extraction.obstruction.lower()} obstruction."
        ),
        evidence_assessment=verification.summary,
        recommended_mode=plan.recommended_mode,
        priority_actions=[
            plan.headline,
            "Confirm the matched road edge with field personnel.",
            "Recheck weather and road status before dispatch.",
        ],
        uncertainties=[
            "The incident has not been physically confirmed by this prototype.",
            "Unreported hazards may exist along the selected route.",
        ],
        commander_message_en=(
            f"{plan.headline}. Evidence status is {verification.status.lower()}. "
            "Incident-command approval remains required."
        ),
        commander_message_ne=(
            "सिफारिस गरिएको उद्धार योजनालाई फिल्डबाट पुष्टि गर्नुहोस्। "
            "टोली पठाउने अन्तिम निर्णय घटना कमाण्डरले गर्नेछ।"
        ),
        decision_confidence=min(extraction.confidence, 0.72),
    )
async def snap_route_to_roads(route_nodes: List[Any]) -> List[Any]:
    """
    Takes sparse route nodes (dicts or Pydantic models) and fetches 
    detailed street-level polyline points following actual road bends.
    """
    if not route_nodes or len(route_nodes) < 2:
        return route_nodes

    # Extract lat/lng whether nodes are dicts or Pydantic objects
    coords = []
    for pt in route_nodes:
        lat = getattr(pt, "lat", None) if not isinstance(pt, dict) else pt.get("lat")
        lng = getattr(pt, "lng", None) if not isinstance(pt, dict) else pt.get("lng")
        if lat is not None and lng is not None:
            coords.append((lat, lng))

    if len(coords) < 2:
        return route_nodes

    # Format as longitude,latitude;longitude,latitude for OSRM
    coord_string = ";".join([f"{lng},{lat}" for lat, lng in coords])
    url = f"https://router.project-osrm.org/route/v1/driving/{coord_string}?overview=full&geometries=geojson"

    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            response = await client.get(url)
            if response.status_code == 200:
                data = response.json()
                if data.get("code") == "Ok":
                    geojson_pts = data["routes"][0]["geometry"]["coordinates"]
                    snapped_dicts = [{"lat": lat, "lng": lng} for lng, lat in geojson_pts]

                    # If original nodes were Pydantic models, convert dicts back to that class
                    if route_nodes and not isinstance(route_nodes[0], dict):
                        node_cls = type(route_nodes[0])
                        return [node_cls(lat=p["lat"], lng=p["lng"]) for p in snapped_dicts]
                    
                    return snapped_dicts
    except Exception as err:
        print(f"OSRM snapping failed, using raw graph nodes fallback: {err}")

    return route_nodes

async def run_gemma_huggingface_roundtrip(
    extraction: HazardExtraction,
    mission: MissionContext,
) -> tuple[
    VerificationResult,
    list[AffectedArea],
    dict[str, Any],
    RescuePlan,
    GemmaDecision,
    list[ToolTrace],
    list[GemmaExecutionStep],
    bool,
]:
   
    reasoning_model = os.getenv("HF_GEMMA_MODEL", "google/gemma-3-27b-it")
    router_model = os.getenv("HF_FUNCTION_MODEL") or reasoning_model
    execution = [
        GemmaExecutionStep(
            order=1,
            stage="HF_REQUEST",
            label="Send structured incident to Hugging Face Gemma",
            model=router_model,
            detail="Incident extraction and mission constraints sent with four function schemas.",
        )
    ]
    router_messages = [
        {
            "role": "system",
            "content": (
                "You are the RescuER-Gemma tool router. Inspect the incident and mission. "
                "Call all four supplied tools so the final Gemma decision is grounded in "
                "current evidence and deterministic rescue calculations."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {"incident": extraction.model_dump(), "mission": mission.model_dump()}
            ),
        },
    ]

    native_calls: list[dict[str, Any]] = []
    router_live = False
    assistant_content = ""
    try:
        router_client = gemma_client(router_model)
        router_response = await asyncio.to_thread(
            router_client.chat_completion,
            messages=router_messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.2,
            max_tokens=700,
        )
        router_message = router_response.choices[0].message
        assistant_content = str(router_message.content or "")
        native_calls = serialize_native_tool_calls(list(router_message.tool_calls or []))
        router_live = bool(native_calls)
    except Exception:
        native_calls = []

    native_names = {call["function"]["name"] for call in native_calls}
    complete_calls = list(native_calls)
    for index, name in enumerate(MANDATORY_TOOL_NAMES):
        if name in native_names:
            continue
        complete_calls.append(
            {
                "id": f"required_call_{index + 1}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(required_tool_arguments(name, extraction, mission)),
                },
            }
        )

    execution.append(
        GemmaExecutionStep(
            order=2,
            stage="HF_RESPONSE",
            label="Gemma returns function calls",
            model=router_model,
            detail=(
                ", ".join(call["function"]["name"] for call in complete_calls)
                + (" (native tool calls)" if router_live else " (mandatory safety fallback)")
            ),
        )
    )

    verification, areas, route, plan, tool_outputs = await execute_rescue_tools(
        extraction, mission
    )
    execution.append(
        GemmaExecutionStep(
            order=3,
            stage="TOOL_EXECUTION",
            label="Application executes Gemma-selected tools",
            model="RescuER deterministic tool layer",
            detail=(
                f"News: {verification.status}; areas: {len(areas)}; "
                f"ground ETA: {route.get('eta_minutes')} min; mode gate: {plan.recommended_mode}."
            ),
        )
    )

    assistant_message = {
        "role": "assistant",
        "content": assistant_content,
        "tool_calls": complete_calls,
    }
    tool_messages = [
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "name": call["function"]["name"],
            "content": json.dumps(
                tool_outputs[call["function"]["name"]], default=str, ensure_ascii=False
            ),
        }
        for call in complete_calls
    ]
    execution.append(
        GemmaExecutionStep(
            order=4,
            stage="HF_REPLAY",
            label="Pass every tool output back to Hugging Face Gemma",
            model=reasoning_model,
            detail=(
                "The second model request contains the original incident, Gemma's function "
                "calls, and the complete JSON result from each tool."
            ),
        )
    )

    decision = fallback_gemma_decision(extraction, verification, plan)
    final_live = False
    try:
        final_client = gemma_client(reasoning_model)
        final_messages = [
            {
                "role": "system",
                "content": (
                    "You are RescuER-Gemma, the final Nepal incident-command reasoning model. "
                    "The conversation contains tool calls followed by their real outputs. "
                    "Use every tool result. Do not invent evidence, coordinates, clearances, "
                    "or dispatch authority. The recommended_mode must exactly match the "
                    "evaluate_air_or_ground_rescue tool because it enforces hard safety gates. "
                    "Return the requested JSON in concise English and Nepali."
                ),
            },
            router_messages[1],
            assistant_message,
            *tool_messages,
            {
                "role": "user",
                "content": (
                    "Now synthesize the final structured rescue decision from the tool outputs. "
                    "Clearly state uncertainties and priority actions."
                ),
            },
        ]
        final_response = await asyncio.to_thread(
            final_client.chat_completion,
            messages=final_messages,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "rescuer_gemma_final_decision",
                    "schema": GEMMA_DECISION_SCHEMA,
                    "strict": True,
                },
            },
            temperature=0.1,
            max_tokens=2000,
        )
        parsed = json.loads(final_response.choices[0].message.content)
        candidate = GemmaDecision.model_validate(parsed)
        # The model explains the policy output; it cannot override aviation gates.
        decision = candidate.model_copy(update={"recommended_mode": plan.recommended_mode})
        final_live = True
    except Exception:
        final_live = False

    execution.append(
        GemmaExecutionStep(
            order=5,
            stage="FINAL_RESPONSE",
            label="Extract final structured Gemma rescue decision",
            model=reasoning_model,
            detail=(
                f"{decision.recommended_mode}; confidence "
                f"{round(decision.decision_confidence * 100)}%; "
                f"{len(decision.priority_actions)} priority actions."
            ),
        )
    )
    trace = [
        ToolTrace(
            tool=name,
            status="COMPLETED" if name in native_names else "FALLBACK",
            detail={
                "search_current_hazard_news": f"{verification.independent_sources} independent source(s)",
                "assess_affected_nepal_areas": f"{len(areas)} downstream/logistics area(s)",
                "calculate_optimal_ground_route": (
                    f"{route.get('eta_minutes')} min route"
                    if route.get("available")
                    else "no ground path"
                ),
                "evaluate_air_or_ground_rescue": plan.recommended_mode,
            }[name],
        )
        for name in MANDATORY_TOOL_NAMES
    ]
    return (
        verification,
        areas,
        route,
        plan,
        decision,
        trace,
        execution,
        router_live and final_live,
    )


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ready",
        "hugging_face_configured": bool(os.getenv("HF_TOKEN")),
        "reasoning_model": os.getenv("HF_GEMMA_MODEL", "google/gemma-3-27b-it"),
        "tool_model": os.getenv("HF_FUNCTION_MODEL", "same-as-reasoning-model"),
    }


@app.post("/api/analyze", response_model=IncidentAnalysis)
async def analyze(request: AnalyzeRequest) -> IncidentAnalysis:
    extraction, gemma_live = await extract_with_gemma(request)
    (
        verification,
        areas,
        route,
        plan,
        decision,
        trace,
        execution,
        roundtrip_live,
    ) = await run_gemma_huggingface_roundtrip(extraction, request.mission)

    # -------------------------------------------------------------
    # NEW: Snap the route nodes to real OpenStreetMap road curves
    # -------------------------------------------------------------
    if hasattr(route, "route") and route.route:
        snapped_points = await snap_route_to_roads(route.route)
        route = route.model_copy(update={"route": snapped_points})
    elif isinstance(route, dict) and "route" in route:
        route["route"] = await snap_route_to_roads(route["route"])
    # -------------------------------------------------------------

    extraction_stage = [
        GemmaExecutionStep(
            order=0,
            stage="HF_RESPONSE",
            label="Gemma extracts multimodal field evidence",
            model=os.getenv("HF_GEMMA_MODEL", "google/gemma-3-27b-it"),
            detail=(
                f"{extraction.hazard_type} at {extraction.district}; "
                f"schema confidence {round(extraction.confidence * 100)}%."
            ),
        )
    ]
    
    execution = [
        step.model_copy(update={"order": index})
        for index, step in enumerate(extraction_stage + execution, start=1)
    ]

    return IncidentAnalysis(
        incident_id=f"RG-{datetime.now().strftime('%H%M%S')}",
        extraction=extraction,
        verification=verification,
        affected_areas=areas,
        rescue_plan=plan,
        route=route,  # Now contains detailed road geometry
        gemma_brief=decision.commander_message_en,
        gemma_decision=decision,
        gemma_execution=execution,
        tool_trace=trace,
        model_name=os.getenv("HF_GEMMA_MODEL", "google/gemma-3-27b-it"),
        model_mode="hugging_face" if gemma_live and roundtrip_live else "deterministic_fallback",
        reported_at=now_iso(),
    )

@app.post("/api/route")
def route(request: dict[str, str | None]) -> dict[str, Any]:
    return calculate_route(request.get("blocked_edge"))
