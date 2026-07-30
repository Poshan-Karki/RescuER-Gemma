# RescuER-Gemma

Live-only hackathon prototype that turns Nepali/English monsoon field evidence
into grounded incident intelligence and closure-aware rescue routes.

## What is genuinely live

1. A citizen or responder sends text, a phone photograph, or a browser-recorded
   voice clip to `POST /api/incidents/report`. A routed Hugging Face ASR tool
   converts voice to a grounded transcript because the served Gemma 4 26B
   checkpoint does not contain the audio encoder available in smaller variants.
2. Hugging Face serves `google/gemma-4-26B-A4B-it` and returns a
   schema-validated hazard,
   location clue, obstruction level, severity, and confidence.
3. A second Gemma tool-routing request must natively call all four tools:
   current-news retrieval, affected-area assessment, live road routing, and
   air-versus-ground safety assessment.
4. The application executes those tools. OSMnx downloads a bounded
   OpenStreetMap drive graph, calculates the original route, removes the nearest
   reported hazard edge, and calculates the updated route.
5. Every tool result is returned to Hugging Face with its tool-call ID. Gemma
   produces the final schema-constrained English/Nepali command brief.

There is no offline/demo analysis response. If extraction, native tool calling,
or final Gemma reasoning fails, the API returns HTTP 503 and the interface says
that no analysis was generated.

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

Location trust order is source GPS/registered CCTV, operator pin, geocoded
Gemma landmark, then `NEEDS_CONFIRMATION`. A generic photograph without GPS,
text, or a recognizable landmark must not create a map point or route.

## Nepal routing coverage

`Backend/corridors.py` configures three bounded demonstration corridors:

- Arniko Highway: Bhaktapur, Kavrepalanchok, Sindhupalchok;
- Prithvi Highway: Kathmandu, Dhading, Chitwan, Tanahun, Gorkha;
- Siddhartha Highway: Rupandehi, Palpa, Syangja, Kaski.

The operator chooses a clearly labeled *demo staging origin*. It is not
presented as an official APF base. Routes are calculated from live OSM data
using travel-time Dijkstra. The output reports original ETA, updated ETA,
distances, and signed time difference. A longer safe diversion is reported as
a penalty; the prototype does not invent avoided waiting time. Edges with
missing OSM speed metadata use a visible 35 km/h demo fallback, while tagged
speeds remain authoritative.

## Controlled evaluation

`Backend/evaluation/incidents.json` contains 40 synthetic, controlled cases:
Nepali/English reports across all three corridors plus explicit refusal cases.
They are test prompts, not reports of real events.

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
