import React from "react";
import { MapContainer, TileLayer, Marker, Popup, Polyline } from "react-leaflet";

export function LiveRouteMap({ routePoints = [], resolvedLocation }) {
  // Convert backend route dicts [{lat, lng}, ...] into Leaflet [[lat, lng], ...] format
  const polylinePositions = routePoints.map((pt) => [pt.lat, pt.lng]);

  // Origin point: First coordinate of the route (APF Base)
  const originPosition = polylinePositions.length > 0
    ? polylinePositions[0]
    : [27.6325, 85.5214];

  // Hazard point: Explicit coordinates for reported incident (e.g. Punyamata Bridge)
  const hazardPosition = resolvedLocation?.latitude && resolvedLocation?.longitude
    ? [resolvedLocation.latitude, resolvedLocation.longitude]
    : [27.6269, 85.5700];

  return (
    <MapContainer center={originPosition} zoom={12} style={{ height: "100%", width: "100%" }}>
      <TileLayer
        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
      />

      {/* Renders the road polyline hugging every curve of the highway */}
      {polylinePositions.length > 0 && (
        <Polyline
          positions={polylinePositions}
          pathOptions={{ color: "#2563eb", weight: 5, opacity: 0.85 }}
        />
      )}

      {/* Responding Unit Origin Pin */}
      <Marker position={originPosition}>
        <Popup>
          <strong>Responding Team Origin</strong><br />
          APF Base, Banepa
        </Popup>
      </Marker>

      {/* Reported Hazard Pin */}
      <Marker position={hazardPosition}>
        <Popup>
          <strong>Reported Hazard</strong><br />
          {resolvedLocation?.display_name || "Hazard Location"}
        </Popup>
      </Marker>
    </MapContainer>
  );
}