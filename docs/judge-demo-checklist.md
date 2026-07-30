# Live-only judge demo checklist

## Before the room

- [ ] Google Gemma licenses accepted for every configured Hugging Face model.
- [ ] Valid `HF_TOKEN` stored only in `Backend/.env`.
- [ ] `GET /api/health` returns `live_ready: true`.
- [ ] Browser banner says `Live-only pipeline ready`.
- [ ] Full 40-case benchmark completed; result file date is current.
- [ ] One real responder review is signed or explicitly shown as pending.
- [ ] Arniko, Prithvi, and Siddhartha staging choices are visible.
- [ ] Internet access permits Hugging Face, GDELT, Nominatim, and OSM.
- [ ] Voice microphone and photo upload permissions tested.
- [ ] Each team member passes the no-notes architecture rehearsal.

## Six-minute sequence

1. Submit a Nepali voice or geotagged photo.
2. Point to the live readiness badge and input receipt.
3. Show grounded location and the news evidence state.
4. Confirm graph modification and compare original/updated ETA exactly.
5. Switch to the critical scenario and explain aviation gates.
6. Upload a generic non-geotagged photo and show `NEEDS_CONFIRMATION`.
7. Show the live benchmark metrics and one actual failed case.
8. State the limitation: this is not certified dispatch/navigation software.

## Stop conditions

Do not continue the judged run if:

- readiness is blocked;
- the UI displays a live-analysis error;
- the benchmark has failed requests;
- a result appears without a Hugging Face input receipt;
- a photo without a trusted location creates a route.

Never substitute screenshots or invented metrics while describing them as live.
