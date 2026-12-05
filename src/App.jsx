import { useEffect, useRef, useState } from "react";
import * as exifr from "exifr";
import {
  AlertTriangle,
  Ambulance,
  ArrowRight,
  Camera,
  Check,
  ChevronDown,
  CircleDot,
  Clock3,
  CloudRain,
  Headphones,
  Languages,
  LocateFixed,
  MapPin,
  Mic,
  Mountain,
  Navigation,
  Newspaper,
  Plane,
  Radio,
  Route,
  ScanSearch,
  ShieldCheck,
  Sparkles,
  Square,
  Upload,
  X,
} from "lucide-react";
import { CircleMarker, MapContainer, Polyline, Popup, TileLayer, Tooltip, useMap } from "react-leaflet";

const ANALYZE_ENDPOINT = "/api/analyze";

const SAMPLE_REPORT =
  "Dhulikhel Chowk कटेपछि पुण्यमाता खोला नजिक ठूलो पहिरो गएको छ। अरनिको राजमार्ग पुरै बन्द छ, गाडी पास हुन सक्दैन।";

const STAGING_ORIGINS = {
 arniko: {
    label: "Arniko · Banepa staging",
    team_name: "Banepa demo staging team",
    latitude: 27.6325,
    longitude: 85.5214,
  },
  prithvi: {
    label: "Prithvi · Mugling staging",
    team_name: "Mugling demo staging team",
    latitude: 27.8568,
    longitude: 84.5653,
  },
  siddhartha: {
    label: "Siddhartha · Butwal staging",
    team_name: "Butwal demo staging team",
    latitude: 27.7006,
    longitude: 83.4484,
  },
};

// Known hazard coordinate lookup based on backend EDGES
// Exact coordinates for highway nodes along the corridor
const NETWORK_NODES = {
  "base": { lat: 27.6223, lng: 85.5426, name: "APF Base, Banepa" },
  "dhulikhel": { lat: 27.6250, lng: 85.5560, name: "Dhulikhel Chowk" },
  "punyamata": { lat: 27.6269, lng: 85.5700, name: "Punyamata Bridge" },
  "panchkhal": { lat: 27.6488, lng: 85.6160, name: "Panchkhal" },
  "dolalghat": { lat: 27.6372, lng: 85.7011, name: "Dolalghat" }
};

// Edge-to-specific-hazard mapping
const EDGE_HAZARD_MAP = {
  "base-dhulikhel": NETWORK_NODES["dhulikhel"],
  "dhulikhel-punyamata": NETWORK_NODES["punyamata"],
  "punyamata-panchkhal": NETWORK_NODES["punyamata"], // Keeps hazard pinned to Punyamata, not Panchkhal
  "panchkhal-dolalghat": NETWORK_NODES["panchkhal"],  // Keeps hazard at Panchkhal, not terminal Dolalghat
};

function normalizeAnalysis(data, { photo, audio, report }) {
  const extraction = data?.extraction || {};
  const routeData = data?.route || {};
  const rescuePlan = data?.rescue_plan || {};
  const source = data?.source || {};
  const resolvedLocation = data?.resolved_location || {};

  // Backend now provides pre-snapped road coordinates in routeData.route
  const routePoints = Array.isArray(routeData.route) ? routeData.route : [];

  // Identify origin (first point) vs hazard point
  const originLat = routePoints[0]?.lat ?? 27.6325;
  const originLng = routePoints[0]?.lng ?? 85.5214;

  const hazardLat = resolvedLocation.latitude ?? routeData.target_location?.lat ?? null;
  const hazardLng = resolvedLocation.longitude ?? routeData.target_location?.lng ?? null;

  return {
    ...data,
    ...extraction,

    // Safely structure evidence tags
    evidence: [
      ...(report?.trim() ? ["text_report"] : []),
      ...(audio ? ["voice_report"] : []),
      ...(photo ? ["photo"] : []),
    ],

    confidence: extraction.confidence ?? 0,

    // Directly pass the snapped road polyline points from backend
    route: {
      ...routeData,
      route: routePoints,
      corridor_name: routeData.corridor_name || "Arniko Highway Corridor",
      safety_advisory: routeData.safety_advisory || "",
    },

    // Ensure all rescue plan arrays exist for the UI lists
    rescue_plan: {
      ...rescuePlan,
      recommended_mode: rescuePlan.recommended_mode || "GROUND",
      actions: Array.isArray(rescuePlan.actions) ? rescuePlan.actions : [],
      teams: Array.isArray(rescuePlan.teams) ? rescuePlan.teams : [],
      safety_checks: Array.isArray(rescuePlan.safety_checks) ? rescuePlan.safety_checks : [],
    },

    // Use the backend location decision for map markers and header status
    resolved_location: {
      status: resolvedLocation.status || "NEEDS_CONFIRMATION",
      display_name: resolvedLocation.display_name || extraction.location_text || "Location not provided",
      source: resolvedLocation.source || source.location_method || "LANDMARK_TEXT",
      confidence: resolvedLocation.confidence ?? extraction.confidence ?? 0,
      latitude: hazardLat,
      longitude: hazardLng,
      origin_latitude: originLat,
      origin_longitude: originLng,
      note: resolvedLocation.note || "Location confirmation is required before routing.",
    },

    // Receipt details for the sidebar panel
    input_receipt: {
      receipt_id: data?.incident_id || "RG-000000",
      channel: source.channel || "APF_RADIO",
      location_method: source.location_method || "LANDMARK_TEXT",
      message_characters: report?.length || 0,
      photo_attached: Boolean(photo),
      voice_attached: Boolean(audio),
      api_endpoint: ANALYZE_ENDPOINT,
    },
  };
}

function formatEta(minutes) {
  if (!minutes) return "—";
  if (minutes < 60) return String(minutes);
  return `${Math.floor(minutes / 60)}h ${minutes % 60}`;
}

function MapFocus({ route }) {
  const map = useMap();
  useEffect(() => {
    const timer = window.setTimeout(() => {
      if (route.length === 0) {
        map.setView([28.2, 84.0], 7);
      } else if (route.length === 1) {
        map.setView([route[0].lat, route[0].lng], 13);
      } else {
        map.fitBounds(
          route.map((point) => [point.lat, point.lng]),
          { padding: [42, 42] },
        );
      }
    }, 80);
    return () => window.clearTimeout(timer);
  }, [map, route]);
  return null;
}

function LiveRouteMap({ rerouted, resolvedLocation, routeData }) {
  const isUnresolved = Boolean(resolvedLocation && resolvedLocation.status !== "RESOLVED");
  const hasResolvedPoint = resolvedLocation?.status === "RESOLVED"
    && Number.isFinite(resolvedLocation.latitude)
    && Number.isFinite(resolvedLocation.longitude);
  const incidentPoint = hasResolvedPoint
    ? {
        id: "resolved-incident",
        name: resolvedLocation.display_name,
        lat: resolvedLocation.latitude,
        lng: resolvedLocation.longitude,
      }
    : null;
  const baseline = routeData?.baseline_route || [];
  const updated = routeData?.route || [];
  const activeRoute = routeData?.available
    ? (rerouted ? updated : baseline)
    : incidentPoint ? [incidentPoint] : [];
  const focusRoute = rerouted && routeData?.available
    ? [...baseline, ...updated]
    : activeRoute;
  const routePositions = (route) => route.map((point) => [point.lat, point.lng]);

  return (
    <MapContainer
      center={incidentPoint ? [incidentPoint.lat, incidentPoint.lng] : [28.2, 84.0]}
      zoom={routeData?.available ? 11 : 7}
      zoomControl={false}
      scrollWheelZoom
      className="route-map"
    >
      <TileLayer
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
      />
      {rerouted && routeData?.available && (
        <Polyline
          positions={routePositions(baseline)}
          pathOptions={{ color: "#e4573d", weight: 4, opacity: 0.58, dashArray: "4 8" }}
        />
      )}
      {routeData?.available && activeRoute.length > 1 && (
        <Polyline
          positions={routePositions(activeRoute)}
          pathOptions={{ color: rerouted ? "#13a186" : "#137f76", weight: 6, opacity: 0.95 }}
        />
      )}
      {incidentPoint && (
        <CircleMarker
          center={[incidentPoint.lat, incidentPoint.lng]}
          radius={10}
          pathOptions={{ color: "#fff", weight: 3, fillColor: "#e4573d", fillOpacity: 1 }}
        >
          <Tooltip permanent direction="top" offset={[0, -11]} className="hazard-tooltip">
            REPORTED HAZARD
          </Tooltip>
          <Popup>{resolvedLocation.display_name}</Popup>
        </CircleMarker>
      )}
      {activeRoute.map((point, index) => (
        <CircleMarker
          key={`${point.id}-${index}`}
          center={[point.lat, point.lng]}
          radius={index === 0 || index === activeRoute.length - 1 ? 6 : 3}
          pathOptions={{
            color: "#fff",
            weight: 2,
            fillColor: index === activeRoute.length - 1 ? "#e8a63a" : "#0e5b57",
            fillOpacity: 1,
          }}
        >
          <Popup>{index === 0 ? "Responding-team origin" : point.name}</Popup>
        </CircleMarker>
      ))}
      <MapFocus route={isUnresolved ? [] : focusRoute} />
    </MapContainer>
  );
}

function ConfidenceRing({ value }) {
  const pct = Math.round(value * 100);
  return (
    <div className="confidence-ring" style={{ "--confidence": `${pct * 3.6}deg` }}>
      <div>
        <strong>{pct}%</strong>
        <span>confidence</span>
      </div>
    </div>
  );
}

function StatusPill({ children, tone = "neutral" }) {
  return <span className={`status-pill ${tone}`}>{children}</span>;
}

export default function App() {
  const [report, setReport] = useState(SAMPLE_REPORT);
  const [photo, setPhoto] = useState(null);
  const [audio, setAudio] = useState(null);
  const [recording, setRecording] = useState(false);
  const [scenario, setScenario] = useState("ground");
  const [sourceChannel, setSourceChannel] = useState("APF_RADIO");
  const [locationMethod, setLocationMethod] = useState("LANDMARK_TEXT");
  const [mapPoint, setMapPoint] = useState({ latitude: "", longitude: "" });
  const [phase, setPhase] = useState("input");
  const [result, setResult] = useState(null);
  const [rerouted, setRerouted] = useState(false);
  const [backendMode, setBackendMode] = useState("Live Gemma required");
  const [analysisError, setAnalysisError] = useState("");
  const [readiness, setReadiness] = useState(null);
  const [evaluation, setEvaluation] = useState({ status: "NOT_RUN" });
  const [stagingOrigin, setStagingOrigin] = useState("arniko");
  const fileRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const isRemoteIncident = Boolean(
    result?.resolved_location?.status === "RESOLVED" && !result?.route?.available,
  );
  const locationNeedsConfirmation = result?.resolved_location?.status === "NEEDS_CONFIRMATION";

  useEffect(() => {
    fetch("/api/health")
      .then((response) => response.ok ? response.json() : Promise.reject())
      .then(setReadiness)
      .catch(() => setReadiness({ live_ready: false, status: "not_ready" }));

    fetch("/api/evaluation/latest")
      .then((response) => response.ok ? response.json() : Promise.reject())
      .then(setEvaluation)
      .catch(() => setEvaluation({ status: "NOT_RUN", run_valid: false }));
  }, []);

  async function extractReport() {
    if (!report.trim() && !photo && !audio) return;
    setPhase("extracting");
    setRerouted(false);
    setResult(null);
    setAnalysisError("");
    const origin = STAGING_ORIGINS[stagingOrigin];

    try {
      const response = await fetch(ANALYZE_ENDPOINT, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          report,
          photo_data_url: photo?.dataUrl || null,
          audio_data_url: audio?.dataUrl || null,
          audio_mime_type: audio?.mimeType || null,
          mission: scenario === "critical"
            ? {
                people_at_risk: 14,
                critical_casualties: 3,
                landing_zone_confirmed: true,
                aviation_weather: "LIMITED_WINDOW",
                daylight: true,
                team_name: origin.team_name,
                team_latitude: origin.latitude,
                team_longitude: origin.longitude,
              }
            : {
                people_at_risk: 8,
                critical_casualties: 0,
                landing_zone_confirmed: false,
                aviation_weather: "UNSAFE",
                daylight: true,
                team_name: origin.team_name,
                team_latitude: origin.latitude,
                team_longitude: origin.longitude,
              },
          source: {
            channel: sourceChannel,
            reporter_role: sourceChannel === "CITIZEN_APP"
              ? "CITIZEN"
              : sourceChannel === "CONTROL_ROOM"
                ? "DISPATCHER"
                : "APF_OFFICER",
            location_method: locationMethod,
            latitude: mapPoint.latitude ? Number(mapPoint.latitude) : null,
            longitude: mapPoint.longitude ? Number(mapPoint.longitude) : null,
            reporter_verified: sourceChannel !== "CITIZEN_APP",
          },
        }),
      });
      if (!response.ok) {
        const failure = await response.json().catch(() => ({}));
        throw new Error(failure.detail || `Live analysis failed (${response.status})`);
      }
      const data = await response.json();
      setResult(normalizeAnalysis(data, { photo, audio, report }));
      setBackendMode(
        data.model_mode === "hugging_face"
          ? "Live Gemma on Hugging Face"
          : "Deterministic fallback",
      );
      setPhase("review");
    } catch (error) {
      setAnalysisError(error.message);
      setPhase("input");
    }
  }

  async function confirmAndReroute() {
    setPhase("routing");
    await new Promise((resolve) => window.setTimeout(resolve, 720));
    setRerouted(true);
    setPhase("complete");
  }

  function resetDemo() {
    setResult(null);
    setRerouted(false);
    setPhase("input");
    setPhoto(null);
    setAudio(null);
    setAnalysisError("");
  }

  async function handleFile(file) {
    if (!file) return;
    setReport((current) => current === SAMPLE_REPORT ? "" : current);
    setSourceChannel("CITIZEN_APP");
    const reader = new FileReader();
    reader.onload = () => {
      setPhoto({
        name: file.name,
        url: URL.createObjectURL(file),
        dataUrl: String(reader.result),
      });
    };
    reader.readAsDataURL(file);
    try {
      const gps = await exifr.gps(file);
      if (gps?.latitude && gps?.longitude) {
        setMapPoint({
          latitude: String(gps.latitude),
          longitude: String(gps.longitude),
        });
        setLocationMethod("PHOTO_EXIF");
      } else {
        setLocationMethod("LANDMARK_TEXT");
      }
    } catch {
      setLocationMethod("LANDMARK_TEXT");
    }
  }

  async function startVoiceReport() {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      audioChunksRef.current = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) audioChunksRef.current.push(event.data);
      };
      recorder.onstop = () => {
        const blob = new Blob(audioChunksRef.current, { type: recorder.mimeType || "audio/webm" });
        const reader = new FileReader();
        reader.onload = () => {
          setAudio({
            dataUrl: String(reader.result),
            mimeType: blob.type || "audio/webm",
            seconds: Math.max(1, Math.round(blob.size / 16000)),
          });
        };
        reader.readAsDataURL(blob);
        stream.getTracks().forEach((track) => track.stop());
      };
      mediaRecorderRef.current = recorder;
      recorder.start();
      setRecording(true);
      setReport((current) => current === SAMPLE_REPORT ? "" : current);
    } catch {
      setRecording(false);
    }
  }

  function stopVoiceReport() {
    if (mediaRecorderRef.current?.state === "recording") {
      mediaRecorderRef.current.stop();
    }
    setRecording(false);
  }

  function selectLocationMethod(method) {
    setLocationMethod(method);
    if (method === "DEVICE_GPS" && navigator.geolocation) {
      navigator.geolocation.getCurrentPosition(
        (position) => {
          setMapPoint({
            latitude: String(position.coords.latitude),
            longitude: String(position.coords.longitude),
          });
        },
        () => setLocationMethod("LANDMARK_TEXT"),
        { enableHighAccuracy: true, timeout: 8000, maximumAge: 30000 },
      );
    }
  }

  function chooseScenario(nextScenario) {
    setScenario(nextScenario);
    setResult(null);
    setRerouted(false);
    setPhase("input");
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark"><Navigation size={19} strokeWidth={2.6} /></div>
          <div>
            <span>RescuER</span><b>Gemma</b>
          </div>
          <StatusPill tone="live"><Radio size={11} /> MONSOON OPS</StatusPill>
        </div>
        <div className="topbar-right">
          <div className="weather"><CloudRain size={16} /><span>Kavrepalanchok</span><b>{scenario === "critical" ? "22-min flight window" : "Heavy rain"}</b></div>
          <span className="divider" />
          <div className={`system-state ${readiness?.live_ready ? "" : "blocked"}`}><span /> {readiness?.live_ready ? "LIVE PIPELINE READY" : "LIVE PIPELINE BLOCKED"}</div>
          <button className="report-incident-btn" onClick={() => document.getElementById("incident-intake")?.scrollIntoView({ behavior: "smooth" })}>
            <AlertTriangle size={13} /> Report incident
          </button>
          <button className="avatar" aria-label="APF operator profile">AP</button>
        </div>
      </header>

      <main>
        <section className="hero-row">
          <div>
            <div className="eyebrow"><ShieldCheck size={14} /> APF FIELD INTELLIGENCE · BAGMATI PROVINCE</div>
            <h1>Turn field reports into <em>routes that respond.</em></h1>
            <p>Gemma translates fragmented Nepali reports. Deterministic GIS logic keeps routing grounded.</p>
          </div>
          <div className="mission">
            <span>ACTIVE MISSION</span>
            <strong>Banepa → Dolalghat</strong>
            <small>Relief convoy · Unit APF-07</small>
          </div>
        </section>

        <section className="workspace">
          <article className="report-panel" id="incident-intake">
            <div className="panel-heading">
              <div>
                <span className="step-no">01</span>
                <div><h2>Incoming field report</h2><p>Voice transcript, local alert or citizen photo</p></div>
              </div>
              <StatusPill><Languages size={12} /> NE + EN</StatusPill>
            </div>

            <div className={`live-readiness ${readiness?.live_ready ? "ready" : "blocked"}`}>
              <ShieldCheck size={15} />
              <div>
                <strong>{readiness?.live_ready ? "Live pipeline configured" : "Live pipeline needs configuration"}</strong>
                <span>{readiness?.live_ready ? readiness.model_name : "Add HF_TOKEN to Backend/.env and restart the API."}</span>
              </div>
            </div>

            {analysisError && (
              <div className="analysis-error" role="alert">
                <AlertTriangle size={17} />
                <div><strong>Live analysis stopped safely</strong><span>{analysisError}</span></div>
              </div>
            )}

            <div className="fast-intake">
              <div>
                <span>FASTEST REPORT</span>
                <strong>No typing required</strong>
              </div>
              <button className="photo-first" onClick={() => fileRef.current?.click()}>
                <Camera size={18} /><span>Take / upload photo<small>GPS + Gemma vision</small></span>
              </button>
              <button
                className={`voice-first ${recording ? "recording" : ""}`}
                onClick={recording ? stopVoiceReport : startVoiceReport}
              >
                {recording ? <Square size={16} /> : <Mic size={18} />}
                <span>{recording ? "Stop recording" : "Record voice"}<small>{recording ? "Listening now…" : "Live HF voice → Gemma 4"}</small></span>
              </button>
            </div>

            <div className="intake-source">
              <div className="intake-label">
                <span>WHO IS REPORTING?</span>
                <small>This metadata travels with the message</small>
              </div>
              <div className="source-buttons">
                <button className={sourceChannel === "APF_RADIO" ? "active" : ""} onClick={() => setSourceChannel("APF_RADIO")}>
                  <Radio size={14} /><span>APF radio<small>Verified unit</small></span>
                </button>
                <button className={sourceChannel === "CITIZEN_APP" ? "active" : ""} onClick={() => setSourceChannel("CITIZEN_APP")}>
                  <MapPin size={14} /><span>Citizen app<small>Public report</small></span>
                </button>
                <button className={sourceChannel === "CONTROL_ROOM" ? "active" : ""} onClick={() => setSourceChannel("CONTROL_ROOM")}>
                  <Headphones size={14} /><span>Control room<small>Dispatcher</small></span>
                </button>
              </div>
            </div>

            <div className="channel-tabs">
              <button className={audio ? "active" : ""}><Headphones size={15} /> {audio ? "Voice attached" : "Voice transcript"}</button>
              <button className={!audio ? "active" : ""}><Radio size={15} /> Text dispatch</button>
            </div>

            <div className="mission-presets">
              <span>MISSION CONDITION</span>
              <div>
                <button
                  className={scenario === "ground" ? "active" : ""}
                  onClick={() => chooseScenario("ground")}
                >
                  <Ambulance size={14} /> Road-block response
                </button>
                <button
                  className={scenario === "critical" ? "active critical" : ""}
                  onClick={() => chooseScenario("critical")}
                >
                  <Plane size={14} /> Critical airlift
                </button>
              </div>
              <small>
                {scenario === "critical"
                  ? "3 critical · Landing zone confirmed · Limited flight window"
                  : "8 people at risk · No critical casualties · Aviation weather unsafe"}
              </small>
            </div>

            <div className="staging-origin">
              <div>
                <span>RESPONDING-TEAM ORIGIN</span>
                <small>Demo staging point, not a claimed APF base</small>
              </div>
              <select value={stagingOrigin} onChange={(event) => setStagingOrigin(event.target.value)}>
                {Object.entries(STAGING_ORIGINS).map(([id, origin]) => (
                  <option key={id} value={id}>{origin.label}</option>
                ))}
              </select>
            </div>

            <label className="report-label" htmlFor="report">TRANSCRIBED DISPATCH</label>
            <div className="textarea-wrap">
              <textarea
                id="report"
                value={report}
                onChange={(event) => setReport(event.target.value)}
                disabled={phase === "extracting" || phase === "routing"}
                placeholder="Paste a Nepali or English incident report…"
              />
              <div className="audio-wave" aria-hidden="true">
                {[8, 14, 21, 12, 26, 18, 10, 24, 15, 8].map((height, i) => <i key={i} style={{ height }} />)}
              </div>
            </div>

            {audio && (
              <div className="audio-preview">
                <span><Mic size={14} /></span>
                <div><strong>Voice incident attached</strong><small>Hugging Face transcribes it; Gemma 4 extracts and validates the incident</small></div>
                <button aria-label="Remove voice recording" onClick={() => setAudio(null)}><X size={15} /></button>
              </div>
            )}

            <div className="location-input">
              <div>
                <label htmlFor="location-method">HOW IS LOCATION PROVIDED?</label>
                <select
                  id="location-method"
                  value={locationMethod}
                  onChange={(event) => selectLocationMethod(event.target.value)}
                >
                  <option value="LANDMARK_TEXT">Landmark in message</option>
                  <option value="MAP_PIN">Map pin coordinates</option>
                  <option value="DEVICE_GPS">Reporter device GPS</option>
                  <option value="PHOTO_EXIF">Photo GPS metadata</option>
                  <option value="REGISTERED_CCTV">Registered CCTV location</option>
                </select>
              </div>
              {locationMethod === "MAP_PIN" ? (
                <div className="coordinate-inputs">
                  <input aria-label="Latitude" placeholder="Latitude" value={mapPoint.latitude} onChange={(event) => setMapPoint({ ...mapPoint, latitude: event.target.value })} />
                  <input aria-label="Longitude" placeholder="Longitude" value={mapPoint.longitude} onChange={(event) => setMapPoint({ ...mapPoint, longitude: event.target.value })} />
                </div>
              ) : (
                <div className="location-hint"><LocateFixed size={14} /><span>{
                  locationMethod === "LANDMARK_TEXT"
                    ? "Gemma extracts the spoken or visible landmark; GIS resolves it."
                    : mapPoint.latitude && mapPoint.longitude
                      ? `Captured ${Number(mapPoint.latitude).toFixed(4)}, ${Number(mapPoint.longitude).toFixed(4)}`
                      : "Waiting for trusted source coordinates."
                }</span></div>
              )}
            </div>

            {photo ? (
              <div className="photo-preview">
                <img src={photo.url} alt="Uploaded hazard evidence" />
                <div><Camera size={15} /><span>{photo.name}</span><small>Visual evidence attached</small></div>
                <button aria-label="Remove photo" onClick={() => setPhoto(null)}><X size={16} /></button>
              </div>
            ) : (
              <button className="upload-zone" onClick={() => fileRef.current?.click()}>
                <span><Upload size={19} /></span>
                <div><strong>Attach field photo</strong><small>Optional · JPG or PNG</small></div>
                <Camera size={17} />
              </button>
            )}
            <input
              ref={fileRef}
              type="file"
              accept="image/png,image/jpeg"
              hidden
              onChange={(event) => handleFile(event.target.files?.[0])}
            />

            <div className="report-actions">
              <div className="submission-path">
                <ShieldCheck size={14} />
                <div><span>MESSAGE SUBMITS TO</span><code>POST {ANALYZE_ENDPOINT}</code></div>
              </div>
              <button
                className="primary-btn"
                onClick={extractReport}
                disabled={(!report.trim() && !photo && !audio) || phase === "extracting" || phase === "routing"}
              >
                {phase === "extracting" ? (
                  <><span className="spinner" /> Gemma is translating…</>
                ) : (
                  <><Sparkles size={16} /> Send evidence to Gemma <ArrowRight size={16} /></>
                )}
              </button>
            </div>
          </article>

          <article className={`intelligence-panel ${result ? "has-result" : ""}`}>
            <div className="panel-heading">
              <div>
                <span className="step-no">02</span>
                <div><h2>Validated intelligence</h2><p>Review before modifying the road graph</p></div>
              </div>
              {result && <StatusPill tone="ai"><Sparkles size={11} /> {backendMode}</StatusPill>}
            </div>

            {!result ? (
              <div className="empty-intelligence">
                <div className="scan-box">
                  <LocateFixed size={30} />
                  <i /><i /><i />
                </div>
                <strong>Awaiting incident report</strong>
                <p>Structured hazard fields will appear here for operator verification.</p>
                <div className="pipeline">
                  <span>REPORT</span><ArrowRight size={13} /><span>GEMMA</span><ArrowRight size={13} /><span>GIS</span>
                </div>
              </div>
            ) : (
              <div className="result-content">
                <div className="hazard-summary">
                  <div className="hazard-icon"><AlertTriangle size={21} /></div>
                  <div>
                    <span>HAZARD CLASSIFIED</span>
                    <h3>{result.hazard_type.replace("_", " ")}</h3>
                    <p>Severity {result.severity}/5 · Full road obstruction</p>
                  </div>
                  <ConfidenceRing value={result.confidence} />
                </div>

                <div className="field-grid">
                  <div className="field wide">
                    <span><MapPin size={13} /> {result.resolved_location.status === "RESOLVED" ? "RESOLVED LOCATION" : "LOCATION NEEDS CONFIRMATION"}</span>
                    <strong>{result.resolved_location.display_name}</strong>
                    <small>{result.resolved_location.source.replaceAll("_", " ")} · {Math.round(result.resolved_location.confidence * 100)}% location confidence</small>
                  </div>
                  <div className="field">
                    <span>ROAD</span><strong>{result.road_name || "Needs review"}</strong>
                  </div>
                  <div className="field">
                    <span>OBSTRUCTION</span><strong className="danger">{result.obstruction}</strong>
                  </div>
                  <div className="field">
                    <span>VALID FOR</span><strong>{result.valid_for_minutes} min</strong>
                  </div>
                  <div className="field">
                    <span>EVIDENCE</span><strong>{result.evidence.length} source{result.evidence.length !== 1 ? "s" : ""}</strong>
                  </div>
                </div>

                <div className="guardrail">
                  <ShieldCheck size={17} />
                  <div>
                    <strong>{result.resolved_location.status === "RESOLVED" ? "Location grounded outside the model" : "Location confirmation required"}</strong>
                    <span>{result.resolved_location.note}</span>
                  </div>
                  {result.resolved_location.status === "RESOLVED" ? <Check size={16} /> : <AlertTriangle size={16} />}
                </div>

                <div className="human-check">
                  <div>
                    <span>OPERATOR CHECK</span>
                    <p>{result.route?.available ? `Apply the reported closure to the ${result.route.corridor_name}?` : result.route?.failure_reason}</p>
                  </div>
                  <button
                    className="confirm-btn"
                    onClick={confirmAndReroute}
                    disabled={!result.route?.available || phase === "routing" || phase === "complete"}
                  >
                    {!result.route?.available ? <><MapPin size={16} /> Route unavailable</> :
                      phase === "routing" ? <><span className="spinner dark" /> Recalculating…</> :
                      phase === "complete" ? <><Check size={16} /> Edge blocked</> :
                        <><Check size={16} /> Confirm & reroute</>}
                  </button>
                </div>
              </div>
            )}
          </article>
        </section>

        {result && (
          <section className="gemma-command-panel">
            <div className="command-heading">
              <div>
                <span className="step-no">03</span>
                <div>
                  <span className="command-kicker"><ShieldCheck size={13} /> INCIDENT COMMAND SUPPORT</span>
                  <h2>Evidence, exposure and rescue-mode decision</h2>
                </div>
              </div>
              <StatusPill tone="verified">LIVE GEMMA ANALYSIS</StatusPill>
            </div>

            <div className="input-receipt">
              <div><Check size={14} /><span>INPUT RECEIVED</span><b>{result.input_receipt.receipt_id}</b></div>
              <dl>
                <div><dt>Reporter channel</dt><dd>{result.input_receipt.channel.replaceAll("_", " ")}</dd></div>
                <div><dt>Location source</dt><dd>{result.input_receipt.location_method.replaceAll("_", " ")}</dd></div>
                <div><dt>Payload</dt><dd>{result.input_receipt.message_characters} chars · {result.input_receipt.photo_attached ? "photo" : ""}{result.input_receipt.photo_attached && result.input_receipt.voice_attached ? " + " : ""}{result.input_receipt.voice_attached ? "voice" : !result.input_receipt.photo_attached ? "text only" : ""}</dd></div>
                <div><dt>API destination</dt><dd>{result.input_receipt.api_endpoint}</dd></div>
              </dl>
              <ArrowRight size={15} />
              <div className="receipt-next"><Sparkles size={13} /><span>Forwarded to Hugging Face Gemma</span></div>
            </div>

            <div className="command-grid">
              <article className="verification-card">
                <div className="card-title">
                  <span><ScanSearch size={17} /></span>
                  <div><small>LIVE NEWS VERIFICATION TOOL</small><h3>Incident corroboration</h3></div>
                  <StatusPill tone={result.verification.status === "CORROBORATED" ? "verified" : "warning"}>
                    {result.verification.status}
                  </StatusPill>
                </div>
                <div className="source-score">
                  <strong>{result.verification.independent_sources}</strong>
                  <div><span>independent sources</span><p>{result.verification.summary}</p></div>
                </div>
                {result.verification.articles.length > 0 ? (
                  <div className="news-list">
                    {result.verification.articles.slice(0, 3).map((article) => (
                      <a href={article.url} target="_blank" rel="noreferrer" key={article.url}>
                        <span>{article.source}</span><p>{article.title}</p><ArrowRight size={12} />
                      </a>
                    ))}
                  </div>
                ) : (
                  <div className="no-news"><Newspaper size={15} /> No live articles returned. The field report is not disproved.</div>
                )}
              </article>

              <article className={`rescue-decision ${result.rescue_plan.recommended_mode === "AIR" ? "air" : ""}`}>
                <div className="card-title">
                  <span>{result.rescue_plan.recommended_mode === "AIR" ? <Plane size={18} /> : <Ambulance size={18} />}</span>
                  <div><small>GEMMA + SAFETY GATES</small><h3>Rescue mode</h3></div>
                  <StatusPill tone="decision">{result.rescue_plan.recommended_mode.replaceAll("_", " ")}</StatusPill>
                </div>
                <h4>{result.rescue_plan.headline}</h4>
                <div className="mode-times">
                  <div className={result.rescue_plan.recommended_mode === "GROUND" ? "selected" : ""}>
                    <Ambulance size={17} /><span>GROUND ETA</span><strong>{formatEta(result.rescue_plan.ground_eta_minutes)} min</strong>
                  </div>
                  <div className={result.rescue_plan.recommended_mode === "AIR" ? "selected air-selected" : ""}>
                    <Plane size={17} /><span>AIR ETA</span><strong>{result.rescue_plan.air_eta_minutes ? `${result.rescue_plan.air_eta_minutes} min` : "Not cleared"}</strong>
                  </div>
                </div>
                <ul>
                  {result.rescue_plan.rationale.map((reason) => <li key={reason}>{reason}</li>)}
                </ul>
                <div className="clearance-note"><ShieldCheck size={14} /> Recommendation only · Incident commander and pilot authorize dispatch</div>
              </article>
            </div>

            <div className="affected-strip">
              <div className="affected-intro">
                <Mountain size={18} />
                <div><small>SECONDARY IMPACT TOOL</small><strong>Affected-area watch</strong><p>Logistics exposure, not confirmed incidents</p></div>
              </div>
              {result.affected_areas.map((area) => (
                <div className="area-item" key={`${area.district}-${area.name}`}>
                  <span className={`risk-dot ${area.risk.toLowerCase()}`} />
                  <div><strong>{area.name}</strong><small>{area.district}</small><p>{area.impact}</p></div>
                  <b>{area.risk}</b>
                </div>
              ))}
            </div>

            <div className="gemma-brief">
              <Sparkles size={16} />
              <div>
                <span>FINAL HUGGING FACE GEMMA OUTPUT · ENGLISH</span>
                <p>{result.gemma_brief}</p>
                <span className="nepali-label">NEPALI COMMAND MESSAGE</span>
                <p className="nepali-brief">{result.gemma_decision.commander_message_ne}</p>
              </div>
              <b>{Math.round(result.gemma_decision.decision_confidence * 100)}%<small>decision confidence</small></b>
            </div>
          </section>
        )}

        <section className="validation-panel">
          <div className="validation-heading">
            <div>
              <span className="step-no">E</span>
              <div><small>JUDGE EVIDENCE</small><h2>Measured, reproducible, and honest</h2></div>
            </div>
            <StatusPill tone={evaluation.run_valid ? "verified" : "warning"}>
              {evaluation.run_valid ? "LIVE RUN COMPLETE" : "NO SCORE YET"}
            </StatusPill>
          </div>
          <div className="validation-grid">
            <article>
              <span>CONTROLLED BENCHMARK</span>
              <strong>{evaluation.run_valid
                ? `${evaluation.completed_cases}/${evaluation.requested_cases}`
                : evaluation.requested_cases
                  ? `${evaluation.requested_cases} cases ready`
                  : "Evaluation not run"}</strong>
              <p>Balanced Nepali/English prompts across Arniko, Prithvi and Siddhartha. Synthetic cases are clearly labeled.</p>
              {evaluation.run_valid ? (
                <dl>
                  <div><dt>Hazard</dt><dd>{Math.round(evaluation.metrics.hazard_accuracy * 100)}%</dd></div>
                  <div><dt>District</dt><dd>{Math.round(evaluation.metrics.district_accuracy * 100)}%</dd></div>
                  <div><dt>Obstruction</dt><dd>{Math.round(evaluation.metrics.obstruction_accuracy * 100)}%</dd></div>
                  <div><dt>Refusal</dt><dd>{Math.round(evaluation.metrics.refusal_recall * 100)}%</dd></div>
                </dl>
              ) : <code>npm run evaluate:live</code>}
            </article>
            <article className="failure-case">
              <span>OPEN FAILURE CASE</span>
              <strong>Generic photo, no GPS, no landmark</strong>
              <p>Expected behavior: Gemma may recognize a slope, but RescuER refuses to place it, blocks routing, and asks for GPS or one landmark.</p>
              <b><ShieldCheck size={14} /> NEEDS_CONFIRMATION · NO MAP GUESS</b>
            </article>
            <article className="external-review">
              <span>RESPONDER VALIDATION</span>
              <strong>Pending real reviewer</strong>
              <p>No endorsement has been invented. Use the supplied interview form with one APF, municipal, or disaster-response professional.</p>
              <b>Required before final pitch claim</b>
            </article>
          </div>
        </section>

        <section className={`route-panel ${rerouted ? "route-complete" : ""}`}>
          <div className="map-wrap">
            <LiveRouteMap
              rerouted={rerouted}
              resolvedLocation={result?.resolved_location}
              routeData={result?.route}
            />
            <div className="map-label"><span className="step-no">{result ? "04" : "03"}</span><div><h2>{locationNeedsConfirmation ? "Nepal overview · location needed" : isRemoteIncident ? "Route could not be calculated" : "Optimal rescue route"}</h2><p>{locationNeedsConfirmation ? "No safe coordinate available yet" : isRemoteIncident ? "Location is grounded, but the live graph gate failed" : "Live OSM graph · baseline versus blocked-edge route"}</p></div></div>
            <div className="map-legend">
              <span><i className={`route-line ${isRemoteIncident || locationNeedsConfirmation ? "blocked" : "safe"}`} /> {locationNeedsConfirmation ? "Awaiting location" : isRemoteIncident ? "Resolved incident" : "Active route"}</span>
              {rerouted && !isRemoteIncident && <span><i className="route-line blocked" /> Blocked segment</span>}
            </div>
          </div>

          <aside className="route-card">
            <div className="route-state">
              <span className={rerouted ? "safe-dot" : "ready-dot"}><Navigation size={17} /></span>
              <div>
                <small>{!result ? "AWAITING INCIDENT" : locationNeedsConfirmation ? "LOCATION REQUIRED" : isRemoteIncident ? "NEW INCIDENT LOCATION" : rerouted ? "SAFE ROUTE READY" : "CURRENT ROUTE"}</small>
                <h2>{!result ? "No corridor selected" : locationNeedsConfirmation ? "Awaiting one location clue" : isRemoteIncident ? result.resolved_location.display_name.split(",")[0] : rerouted ? "Diversion confirmed" : result.route.corridor_name}</h2>
              </div>
            </div>

            {!result ? (
              <div className="remote-location-state">
                <div className="remote-pin"><Navigation size={22} /></div>
                <span>AWAITING LIVE INCIDENT</span>
                <strong>No route calculated yet</strong>
                <p>Submit text, a photograph, or a voice report. A route appears only after Gemma and the location safeguards complete.</p>
              </div>
            ) : isRemoteIncident || locationNeedsConfirmation ? (
              <div className="remote-location-state">
                <div className="remote-pin"><MapPin size={22} /></div>
                <span>{locationNeedsConfirmation ? "LOCATION REFUSAL ACTIVE" : `MAP RECENTERED FROM ${result.resolved_location.source.replaceAll("_", " ")}`}</span>
                <strong>{result.resolved_location.display_name}</strong>
                <p>{result.resolved_location.note}</p>
                {!locationNeedsConfirmation && <div><LocateFixed size={14} /> {result.resolved_location.latitude.toFixed(5)}, {result.resolved_location.longitude.toFixed(5)}</div>}
                <aside>
                  <AlertTriangle size={15} />
                  <p><b>Route not fabricated.</b> {locationNeedsConfirmation ? "Say one nearby landmark, enable device location, or use a geotagged photo." : result.route?.failure_reason}</p>
                </aside>
              </div>
            ) : (
              <>
                <div className="eta-block">
                  <div><strong>{formatEta(rerouted ? result?.route?.eta_minutes : result?.route?.baseline_eta_minutes)}</strong><span>min</span><small>{rerouted ? "UPDATED ETA" : "ORIGINAL ETA"}</small></div>
                  <div><strong>{rerouted ? result?.route?.distance_km : result?.route?.baseline_distance_km}</strong><span>km</span><small>ROUTE DISTANCE</small></div>
                </div>

                {rerouted ? (
                  <div className="route-change">
                    <div><Clock3 size={15} /><span><b>{result?.route?.time_difference_minutes >= 0 ? "+" : ""}{result?.route?.time_difference_minutes} min</b> {result?.route?.approach_only ? "to reachable hazard-side approach (not the same endpoint)" : "versus original route"}</span></div>
                    <div><ShieldCheck size={15} /><span>Blocked edge removed from the <b>live OSM graph</b></span></div>
                  </div>
                ) : (
                  <div className="route-change muted">
                    <div><CircleDot size={15} /><span>Baseline from <b>the same live OSM graph</b></span></div>
                    <div><Route size={15} /><span>Confirm to compare closure-aware route</span></div>
                  </div>
                )}

                <div className="waypoints">
                  {(rerouted ? result.route.route : result.route.baseline_route)
                    .filter((_, index, list) => index === 0 || index === list.length - 1 || index % Math.max(1, Math.floor(list.length / 3)) === 0)
                    .map((point, index, list) => (
                    <div key={`${point.id}-${index}`} className="waypoint">
                      <span className={index === list.length - 1 ? "destination" : ""}>{index === 0 ? <Navigation size={11} /> : index + 1}</span>
                      <p>{index === 0 ? STAGING_ORIGINS[stagingOrigin].team_name : index === list.length - 1 ? result.resolved_location.display_name : "OSM route node"}</p>
                      {index < list.length - 1 && <i />}
                    </div>
                  ))}
                </div>

                <div className="algorithm-note">
                  <div><Route size={15} /><span>ROUTING ENGINE</span></div>
                  <strong>{result.route.algorithm}</strong>
                  <small>{result.route.objective}</small>
                </div>
              </>
            )}

            {rerouted && <button className="secondary-btn" onClick={resetDemo}>Reset demonstration</button>}
          </aside>
        </section>
      </main>

      <footer>
        <span>RescuER-Gemma · Decision support prototype</span>
        <span><ShieldCheck size={13} /> Human confirmation required before dispatch</span>
        <span>Map data © OpenStreetMap contributors</span>
      </footer>
    </div>
  );
}
