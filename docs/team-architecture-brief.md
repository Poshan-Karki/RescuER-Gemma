# Team architecture briefing

Every team member should be able to draw and explain this from memory:

```text
photo / text     voice -> live HF speech-to-text
        |
        v
live Hugging Face Gemma 4 image/text extraction
        |
        v
trusted GPS or geocoded landmark (never model coordinates)
        |
        v
Gemma native calls: news | exposure | OSM route | rescue-mode gate
        |
        v
tool JSON returned to Hugging Face Gemma
        |
        v
bilingual decision + uncertainty + human approval
```

## 90-second explanation

RescuER-Gemma is a hazard translator, not a chatbot with a map. A responder
uploads the fastest available evidence: photo, voice, or text. Voice is
transcribed by a routed Hugging Face speech-to-text tool because the hosted
Gemma 4 26B model has no audio encoder. Live Gemma 4 extracts structured hazard
facts in Nepali or English. Coordinates can only
come from GPS, a registered source, an operator pin, or a geocoder applied to a
landmark; Gemma cannot invent them.

Gemma must then natively call four tools. News checks independent reporting,
the exposure tool marks corridor dependencies, OSMnx calculates the original
and closure-aware routes, and hard code checks whether air rescue is even
eligible. The tool results go back to Hugging Face Gemma for the final
bilingual brief. If any required Gemma pass fails, the system returns no result.

## Questions every member must answer

- Why not ask Gemma for GPS? It can hallucinate; coordinates are grounded
  outside the model.
- Does news prove the report? No. It only adds independent corroboration.
- Why show both routes? To expose the exact ETA and distance consequence of
  removing the hazard edge.
- How is air rescue chosen? Gemma explains it, but code enforces casualties,
  ground ETA, landing zone, daylight, and weather gates.
- What happens to an unlocated photo? `NEEDS_CONFIRMATION`; no graph change.
- What is real today? Live Gemma calls, live news retrieval, live OSM graph
  routing, and measured synthetic evaluation.
- What is not yet proven? Field effectiveness and external responder approval.

Rehearsal pass: randomly assign each member any two questions. A pass requires
an answer without notes and without claiming operational certification.
