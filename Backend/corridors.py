"""Live OpenStreetMap corridor routing for the RescuER-Gemma prototype.

The language model never creates coordinates or calculates a route. It supplies
structured incident facts; this module uses trusted source/geocoder coordinates
and an OpenStreetMap road graph to calculate both the original and closure-aware
route with the same travel-time objective.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Corridor:
    corridor_id: str
    name: str
    districts: tuple[str, ...]
    road_names: tuple[str, ...]
    watch_areas: tuple[dict[str, str], ...]


CORRIDORS = (
    Corridor(
        corridor_id="arniko",
        name="Arniko Highway corridor",
        districts=("Kavrepalanchok", "Sindhupalchok", "Bhaktapur"),
        road_names=("Araniko Highway", "Arniko Highway"),
        watch_areas=(
            {
                "name": "Panchkhal",
                "district": "Kavrepalanchok",
                "impact": "Eastbound emergency access may be delayed",
                "risk": "HIGH",
                "reason": "The settlement depends on the Arniko corridor for major road access.",
            },
            {
                "name": "Dolalghat",
                "district": "Kavrepalanchok",
                "impact": "Relief logistics require diversion review",
                "risk": "HIGH",
                "reason": "A corridor closure can interrupt the principal approach to Dolalghat.",
            },
            {
                "name": "Barhabise",
                "district": "Sindhupalchok",
                "impact": "Onward corridor dependency watch",
                "risk": "WATCH",
                "reason": "Arniko continuity affects onward logistics toward Barhabise.",
            },
        ),
    ),
    Corridor(
        corridor_id="prithvi",
        name="Prithvi Highway corridor",
        districts=("Kathmandu", "Dhading", "Chitwan", "Tanahun", "Gorkha"),
        road_names=("Prithvi Highway",),
        watch_areas=(
            {
                "name": "Naubise",
                "district": "Dhading",
                "impact": "Kathmandu gateway congestion risk",
                "risk": "HIGH",
                "reason": "Prithvi Highway disruption can concentrate traffic at the valley gateway.",
            },
            {
                "name": "Malekhu",
                "district": "Dhading",
                "impact": "Ambulance and supply access may be delayed",
                "risk": "HIGH",
                "reason": "The market town is strongly dependent on the highway corridor.",
            },
            {
                "name": "Mugling",
                "district": "Chitwan",
                "impact": "National junction dependency watch",
                "risk": "WATCH",
                "reason": "Disruption can affect onward movement at the Mugling junction.",
            },
        ),
    ),
    Corridor(
        corridor_id="siddhartha",
        name="Siddhartha Highway corridor",
        districts=("Rupandehi", "Palpa", "Syangja", "Kaski"),
        road_names=("Siddhartha Highway",),
        watch_areas=(
            {
                "name": "Butwal",
                "district": "Rupandehi",
                "impact": "Hill-corridor dispatch may be delayed",
                "risk": "HIGH",
                "reason": "Butwal is a principal staging gateway to the Siddhartha hill corridor.",
            },
            {
                "name": "Tansen",
                "district": "Palpa",
                "impact": "Hospital and municipal access dependency",
                "risk": "HIGH",
                "reason": "Alternative approaches to Tansen can be substantially longer.",
            },
            {
                "name": "Waling",
                "district": "Syangja",
                "impact": "Onward logistics dependency watch",
                "risk": "WATCH",
                "reason": "Siddhartha corridor continuity affects onward traffic toward Waling.",
            },
        ),
    ),
)


def corridor_for(district: str, road_name: str | None) -> Corridor | None:
    district_key = district.casefold().strip()
    road_key = (road_name or "").casefold().strip()
    for corridor in CORRIDORS:
        if district_key in {item.casefold() for item in corridor.districts}:
            return corridor
        if road_key and any(name.casefold() in road_key for name in corridor.road_names):
            return corridor
    return None


def haversine_km(a_lat: float, a_lng: float, b_lat: float, b_lng: float) -> float:
    radius_km = 6371.0088
    lat1, lat2 = math.radians(a_lat), math.radians(b_lat)
    dlat = lat2 - lat1
    dlng = math.radians(b_lng - a_lng)
    value = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    )
    return 2 * radius_km * math.asin(math.sqrt(value))


def unavailable_route(
    reason: str,
    corridor: Corridor | None = None,
    blocked_road: str | None = None,
) -> dict[str, Any]:
    return {
        "available": False,
        "failure_reason": reason,
        "corridor_id": corridor.corridor_id if corridor else None,
        "corridor_name": corridor.name if corridor else None,
        "route": [],
        "baseline_route": [],
        "eta_minutes": None,
        "baseline_eta_minutes": None,
        "time_difference_minutes": None,
        "time_savings_minutes": None,
        "delay_minutes": None,
        "distance_km": None,
        "baseline_distance_km": None,
        "blocked_edge": None,
        "blocked_road": blocked_road,
        "algorithm": "OSMnx + NetworkX Dijkstra (travel_time)",
        "objective": "fastest traversable drive route after removing the nearest reported hazard edge",
    }


def _route_points(graph: Any, nodes: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": str(node),
            "name": str(graph.nodes[node].get("street_count", "Road node")),
            "lat": float(graph.nodes[node]["y"]),
            "lng": float(graph.nodes[node]["x"]),
        }
        for node in nodes
    ]


def _path_metric(graph: Any, nodes: list[Any], key: str) -> float:
    value = 0.0
    for start, end in zip(nodes, nodes[1:]):
        edges = graph.get_edge_data(start, end)
        if not edges:
            continue
        values = [
            float(data.get(key, 0) or 0)
            for data in edges.values()
            if data.get(key) is not None
        ]
        if values:
            value += min(values)
    return value


def calculate_live_route(
    corridor: Corridor | None,
    origin_latitude: float | None,
    origin_longitude: float | None,
    incident_latitude: float | None,
    incident_longitude: float | None,
    blocked_road: str | None,
) -> dict[str, Any]:
    """Download a bounded drive graph and compare before/after closure routes."""
    if corridor is None:
        return unavailable_route(
            "The resolved incident is outside the three configured demo corridors.",
            blocked_road=blocked_road,
        )
    if None in (
        origin_latitude,
        origin_longitude,
        incident_latitude,
        incident_longitude,
    ):
        return unavailable_route(
            "A trusted incident coordinate and responding-team origin are required.",
            corridor,
            blocked_road,
        )

    assert origin_latitude is not None
    assert origin_longitude is not None
    assert incident_latitude is not None
    assert incident_longitude is not None
    direct_distance = haversine_km(
        origin_latitude,
        origin_longitude,
        incident_latitude,
        incident_longitude,
    )
    if direct_distance > 45:
        return unavailable_route(
            "Origin and incident are over 45 km apart; choose a nearer staging origin for this bounded live demo.",
            corridor,
            blocked_road,
        )

    try:
        import networkx as nx
        import osmnx as ox

        midpoint = (
            (origin_latitude + incident_latitude) / 2,
            (origin_longitude + incident_longitude) / 2,
        )
        graph_radius_m = max(6000, min(48000, int(direct_distance * 650 + 5000)))
        graph = ox.graph_from_point(
            midpoint,
            dist=graph_radius_m,
            network_type="drive",
            simplify=True,
            retain_all=False,
        )
        fallback_speed_kph = float(
            os.getenv("ROUTING_FALLBACK_SPEED_KPH", "35")
        )
        graph = ox.routing.add_edge_speeds(
            graph,
            fallback=fallback_speed_kph,
        )
        graph = ox.routing.add_edge_travel_times(graph)
        origin_node = ox.distance.nearest_nodes(
            graph, X=origin_longitude, Y=origin_latitude
        )
        incident_node = ox.distance.nearest_nodes(
            graph, X=incident_longitude, Y=incident_latitude
        )
        baseline = nx.shortest_path(
            graph, origin_node, incident_node, weight="travel_time"
        )
        baseline_seconds = _path_metric(graph, baseline, "travel_time")
        baseline_distance_m = _path_metric(graph, baseline, "length")

        edge_u, edge_v = min(
            zip(baseline, baseline[1:]),
            key=lambda pair: haversine_km(
                (float(graph.nodes[pair[0]]["y"]) + float(graph.nodes[pair[1]]["y"])) / 2,
                (float(graph.nodes[pair[0]]["x"]) + float(graph.nodes[pair[1]]["x"])) / 2,
                incident_latitude,
                incident_longitude,
            ),
        )
        forward_edges = list((graph.get_edge_data(edge_u, edge_v) or {}).keys())
        edge_key = forward_edges[0] if forward_edges else 0
        for forward_key in forward_edges:
            graph.remove_edge(edge_u, edge_v, forward_key)
        reverse_edges = list((graph.get_edge_data(edge_v, edge_u) or {}).keys())
        for reverse_key in reverse_edges:
            graph.remove_edge(edge_v, edge_u, reverse_key)

        approach_only = False
        try:
            updated = nx.shortest_path(
                graph, origin_node, incident_node, weight="travel_time"
            )
        except nx.NetworkXNoPath:
            candidates = []
            for approach_node in (edge_u, edge_v):
                try:
                    candidate = nx.shortest_path(
                        graph, origin_node, approach_node, weight="travel_time"
                    )
                    candidates.append(candidate)
                except nx.NetworkXNoPath:
                    continue
            if not candidates:
                raise
            updated = min(
                candidates,
                key=lambda nodes: _path_metric(graph, nodes, "travel_time"),
            )
            approach_only = True
        updated_seconds = _path_metric(graph, updated, "travel_time")
        updated_distance_m = _path_metric(graph, updated, "length")
        baseline_minutes = round(baseline_seconds / 60, 1)
        updated_minutes = round(updated_seconds / 60, 1)
        difference = round(updated_minutes - baseline_minutes, 1)

        return {
            "available": True,
            "failure_reason": None,
            "corridor_id": corridor.corridor_id,
            "corridor_name": corridor.name,
            "route": _route_points(graph, updated),
            "baseline_route": _route_points(graph, baseline),
            "eta_minutes": updated_minutes,
            "baseline_eta_minutes": baseline_minutes,
            "time_difference_minutes": difference,
            "time_savings_minutes": round(baseline_minutes - updated_minutes, 1),
            "delay_minutes": max(0, difference),
            "distance_km": round(updated_distance_m / 1000, 2),
            "baseline_distance_km": round(baseline_distance_m / 1000, 2),
            "blocked_edge": f"{edge_u}-{edge_v}-{edge_key}",
            "blocked_road": blocked_road,
            "algorithm": "OSMnx + NetworkX Dijkstra (travel_time)",
            "objective": "fastest traversable drive route after removing the nearest reported hazard edge",
            "graph_radius_km": round(graph_radius_m / 1000, 1),
            "untagged_edge_fallback_speed_kph": fallback_speed_kph,
            "calculation_note": (
                (
                    "The closure disconnects the exact incident node, so the updated route "
                    "ends at the nearest reachable side of the blocked edge. Its ETA is not "
                    "a same-destination time saving."
                    if approach_only
                    else
                    "A negative time_savings_minutes value is an honest diversion penalty, "
                    "not a fabricated benefit. Avoided blocked-road waiting time is unknown."
                )
            ),
            "approach_only": approach_only,
        }
    except Exception as exc:
        detail = str(exc).strip().replace("\n", " ")[:180]
        return unavailable_route(
            f"Live OSM graph routing failed: {type(exc).__name__}"
            + (f" ({detail})." if detail else "."),
            corridor,
            blocked_road,
        )
