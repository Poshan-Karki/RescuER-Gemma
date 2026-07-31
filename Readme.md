# RescuER-Gemma

Live-only hackathon prototype that turns Nepali/English monsoon field evidence
into grounded incident intelligence and closure-aware rescue routes.

## What the pipeline does

1. A citizen or responder sends text, a phone photograph, or a browser-recorded
   voice clip to `POST /api/analyze`.
2. Hugging Face speech recognition transcribes voice evidence before hazard
   extraction.
3. The configured Gemma model returns a schema-validated hazard, location clue,
   obstruction level, severity, and confidence.
4. Reporter GPS, photo EXIF coordinates, or an operator map pin take precedence
   over a model-extracted landmark.
5. A live GDELT query checks for related recent coverage. A lack of matching
   coverage does not invalidate a field report.
6. NetworkX calculates a route across the configured demonstration graph. OSRM
   is used only to snap the route display to roads and falls back to graph
   geometry when unavailable.
7. Gemma produces the final schema-constrained English and Nepali command brief.

If live Gemma extraction is unavailable, the normal analysis endpoint labels
its deterministic fallback result. The controlled evaluation endpoint rejects
fallback output so benchmark results cannot be imputed.

Gemma never generates latitude/longitude, calculates graph paths, authorizes
dispatch, or bypasses aviation safety gates.

## Fast incident intake

The browser supports:

- take/upload photo, with EXIF GPS read before model inference;
- record voice, transcribed live on Hugging Face and passed to Gemma 4;
- explicit device GPS;
- operator map pin;
- landmark inside typed or spoken Nepali/English;
- APF radio, citizen app, or control-room source metadata.

Location trust order is reporter GPS or photo EXIF, operator pin, a configured
landmark match, then `NEEDS_CONFIRMATION`. A generic photograph without GPS,
text, or a recognizable landmark does not create a map point.

## Nepal routing coverage

`Backend/main.py` contains a bounded demonstration graph around Banepa,
Dhulikhel, Panchkhal, Dolalghat, Panauti, Manthali, and Melamchi. These are demo
nodes and base camps, not an official APF deployment map.

Routes use weighted Dijkstra across the configured graph. A reported blocked
edge is removed before recalculation. The output includes baseline and updated
geometry, ETA, distance, and the selected configured base camp.

## Controlled evaluation

`Backend/evaluation/incidents.json` contains eight synthetic, controlled cases
with Nepali and English reports plus explicit location-refusal cases. They are
test prompts, not reports of real events.

Start the live API, then run:

```powershell
npm run evaluate:live
```

The runner calls only live Gemma, measures exact-match hazard, district,
obstruction, location-decision, and refusal accuracy, and writes the actual run
to `Backend/evaluation/latest-results.json`. Failed live requests make the run
invalid; scores are never imputed.

For a quick connectivity test only:

```powershell
$env:EVAL_LIMIT="2"
npm run evaluate:live
Remove-Item Env:EVAL_LIMIT
```

## Run

Python 3.11+ is required.

```powershell
cd Backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `Backend/.env`, provide a real Hugging Face token, and accept the relevant
Google Gemma model license on Hugging Face. Then:

```powershell
uvicorn main:app --reload --port 8000
```

In another terminal:

```powershell
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. The readiness banner must say
`Live-only pipeline ready` before judging.

## Evidence and claims

- News coverage can corroborate a report; it cannot prove that the incident is
  true. No news does not disprove a local field report.
- Affected-area cards describe corridor/logistics exposure, not additional
  confirmed incidents.
- Air rescue is constrained by critical casualties, ground ETA, landing-zone
  confirmation, daylight, and reported aviation weather. The configured
  threshold is a demo policy, not an APF or medical SOP.
- `docs/responder-feedback-form.md` must be completed by a real APF member,
  disaster responder, or municipal official before claiming external
  validation.
- This is decision support, not certified navigation, aviation, or dispatch
  software.
