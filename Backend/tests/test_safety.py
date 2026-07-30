import asyncio
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from corridors import corridor_for, unavailable_route
from main import (
    HazardExtraction,
    MissionContext,
    ReportSource,
    app,
    evaluate_rescue_mode,
    match_known_location,
    resolve_incident_location,
)
from fastapi.testclient import TestClient


class SafetyTests(unittest.TestCase):
    def test_three_corridors_are_addressable(self):
        self.assertEqual(
            corridor_for("Kavrepalanchok", None).corridor_id, "arniko"
        )
        self.assertEqual(corridor_for("Dhading", None).corridor_id, "prithvi")
        self.assertEqual(corridor_for("Palpa", None).corridor_id, "siddhartha")

    def test_controlled_gazetteer_covers_all_three_corridors(self):
        self.assertEqual(match_known_location("नौबिसे नजिक")[1], "Dhading")
        self.assertEqual(match_known_location("Siddhababa rockslide")[1], "Palpa")
        self.assertEqual(
            match_known_location("Punyamata near Dhulikhel")[1],
            "Kavrepalanchok",
        )
        self.assertEqual(match_known_location("somewhere in the hills"), (None, "Unknown"))

    def test_untrusted_photo_location_is_refused(self):
        extraction = HazardExtraction(
            hazard_type="UNKNOWN",
            location_text="Unknown",
            district="Unknown",
            road_name=None,
            obstruction="UNKNOWN",
            severity=1,
            confidence=0,
            matched_edge=None,
        )
        resolved = asyncio.run(
            resolve_incident_location(extraction, ReportSource())
        )
        self.assertEqual(resolved.status, "NEEDS_CONFIRMATION")
        self.assertIsNone(resolved.latitude)
        self.assertIsNone(resolved.longitude)

    def test_route_requires_configured_corridor(self):
        result = unavailable_route("outside scope")
        self.assertFalse(result["available"])
        self.assertEqual(result["route"], [])

    def test_fractional_route_eta_is_preserved_in_rescue_plan(self):
        plan = evaluate_rescue_mode(
            MissionContext(critical_casualties=2),
            {"available": True, "eta_minutes": 14.3},
        )
        self.assertEqual(plan.ground_eta_minutes, 14.3)
        self.assertEqual(plan.recommended_mode, "GROUND_WITH_AIR_STANDBY")

    def test_api_fails_closed_without_hugging_face_token(self):
        with patch.dict(os.environ, {"HF_TOKEN": ""}):
            response = TestClient(app).post(
                "/api/incidents/report",
                json={"report": "A landslide completely blocked the road near Dhulikhel."},
            )
        self.assertEqual(response.status_code, 503)
        self.assertIn("generated no analysis", response.json()["detail"])

    def test_controlled_dataset_has_40_cases(self):
        payload = json.loads(
            (BACKEND / "evaluation" / "incidents.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(payload["dataset_type"], "synthetic_controlled")
        self.assertEqual(len(payload["cases"]), 40)


if __name__ == "__main__":
    unittest.main()
