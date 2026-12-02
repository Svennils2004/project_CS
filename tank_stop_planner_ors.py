"""Streamlit planner for petrol stops in Germany.

AI assistance: OpenAI ChatGPT helped write the route search, cost comparison,
THE_MODEL integration, and interactive map.
"""
import json
from datetime import datetime
from math import asin, cos, isfinite, radians, sin, sqrt
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

import joblib
import requests
import streamlit as st

try:
    from Vehicle_setup import require_vehicle
except ModuleNotFoundError as error:
    if error.name != "Vehicle_setup":
        raise
    from vehicle_setup import require_vehicle


FUEL_NAMES = {"e5": "Super E5", "e10": "Super E10", "diesel": "Diesel"}
ROUTES_URL = "https://api.heigit.org/openrouteservice/v2/directions/driving-car/geojson"
PRICES_URL = "https://creativecommons.tankerkoenig.de/json/list.php"
GEOCODING_URL = "https://api.heigit.org/pelias/v1/search"
MODEL_FILE = Path(__file__).with_name("THE_MODEL.joblib")


class SearchError(Exception):
    """An error that can be displayed without exposing API keys."""


def request_json(session, provider, method, url, **kwargs):
    # Keep secrets out of error messages, including request URLs.
    try:
        response = session.request(method, url, timeout=20, **kwargs)
        if not response.ok:
            raise SearchError(f"{provider} returned HTTP {response.status_code}.")
        return response.json()
    except (requests.RequestException, ValueError):
        raise SearchError(f"{provider} did not return a usable response.") from None


def geocode(session, address, key):
    # Accept a typed address or city and show the location the provider found.
    result = request_json(
        session, "openrouteservice geocoding", "GET", GEOCODING_URL,
        headers={"Authorization": key}, params={"text": address, "size": 1},
    )
    matches = result.get("features", [])
    if not matches:
        raise SearchError(f"Couldn't find “{address}”. Try a postcode or a fuller address.")

    match = matches[0]
    lng, lat = match["geometry"]["coordinates"][:2]
    return (lat, lng), match.get("properties", {}).get("label", address)


def route(session, start, end, key, stop=None):
    # ORS expects longitude before latitude and returns metres and seconds.
    points = [start, stop, end] if stop is not None else [start, end]
    body = {"coordinates": [[lng, lat] for lat, lng in points]}
    if stop is None:
        body["instructions"] = False

    response = request_json(
        session, "openrouteservice directions", "POST", ROUTES_URL,
        json=body, headers={"Authorization": key},
    )
    features = response.get("features", [])
    if not features:
        return None

    feature = features[0]
    props = feature["properties"]
    segments = props.get("segments", [])
    return {
        "km": props["summary"]["distance"] / 1000,
        "segments": segments,
        "line": [(position[1], position[0])
                 for position in feature.get("geometry", {}).get("coordinates", [])],
    }


def air_km(first, second):
    # Measure straight-line distance for laying out station search circles.
    lat1, lng1 = map(radians, first)
    lat2, lng2 = map(radians, second)
    haversine = sin((lat2 - lat1) / 2) ** 2 + (
        cos(lat1) * cos(lat2) * sin((lng2 - lng1) / 2) ** 2
    )
    return 12742 * asin(sqrt(min(1.0, haversine)))


def route_search_points(line, spacing_km):
    # Sample along the route by distance, including start and end.
    yield line[0]
    until_next = spacing_km
    for start, end in zip(line, line[1:]):
        length = air_km(start, end)
        while length > 0 and until_next <= length:
            fraction = until_next / length
            yield tuple(a + (b - a) * fraction for a, b in zip(start, end))
            until_next += spacing_km
        until_next -= length

    if until_next < spacing_km - 1e-6:
        yield line[-1]


def find_stations(session, centres, radius, fuel, key):
    # Ask for one fuel and deduplicate overlapping search results by station ID.
    stations = {}
    failed = 0
    first_error = None
    for lat, lng in centres:
        try:
            data = request_json(
                session, "Tankerkönig", "GET", PRICES_URL,
                params={
                    "lat": lat, "lng": lng, "rad": radius, "type": fuel,
                    "sort": "dist", "apikey": key,
                },
            )
            if not data.get("ok"):
                raise SearchError("Tankerkönig rejected the search. Check the live API key.")
        except SearchError as error:
            first_error = first_error or error
            failed += 1
            continue

        for station in data.get("stations", []):
            price = station.get("price")
            if isinstance(price, (int, float)) and isfinite(price) and price > 0:
                stations[station["id"]] = station

    if failed == len(centres):
        raise first_error
    return list(stations.values()), failed


@st.cache_resource
def load_the_model():
    # The export is a dictionary keyed by (fuel, 15-minute ETA).
    return joblib.load(MODEL_FILE)


def forecast_price(fuel, live_price, eta_minutes, departure, models):
    # Use the exact ETA for eligibility and round down only for tree selection.
    if 45 <= eta_minutes <= 1440:
        model_eta = int(eta_minutes // 15) * 15
        tree = models.get((fuel, model_eta))
        if tree is not None:
            german_time = departure.astimezone(ZoneInfo("Europe/Berlin"))
            minute = german_time.hour * 60 + german_time.minute
            estimate = live_price + float(tree.predict([[minute, live_price]])[0])
            if isfinite(estimate) and estimate > 0:
                return estimate
    return None


def compare_stop(session, station, start, end, direct, key, fuel, departure,
                 models, litres, consumption, reference_price):
    point = station["lat"], station["lng"]
    stop_route = route(session, start, end, key, stop=point)
    if stop_route is None or len(stop_route["segments"]) < 2:
        return None

    first_leg = stop_route["segments"][0]
    eta = first_leg["duration"] / 60
    total_km = stop_route["km"]
    if direct is None:
        # Nearby search prices a dedicated round trip from the entered location.
        distance = first_leg["distance"] / 1000
        charge_km = total_km
    else:
        # Planned-route search prices only the extra driving caused by the stop.
        distance = max(0.0, total_km - direct["km"])
        charge_km = distance

    live_price = station["price"]
    estimate = forecast_price(fuel, live_price, eta, departure, models)
    fuel_price = live_price if estimate is None else estimate
    driving_cost = charge_km * consumption / 100 * reference_price

    return {
        "id": station["id"], "name": station["name"], "point": point,
        "address": " ".join(str(station[field]) for field in ("street", "houseNumber")
                            if station.get(field)),
        "live": live_price, "estimate": estimate, "eta": eta, "distance": distance,
        "charge_km": charge_km, "driving_cost": driving_cost,
        "total": litres * fuel_price + driving_cost,
    }


MAP_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
  integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin="anonymous">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
  integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin="anonymous"></script>
<style>
body { margin: 0; font: 15px system-ui, sans-serif; }
#map { height: 500px; border-radius: 12px; background: #eef2f4; }
#status { padding: 12px; }
.rank-pin {
  display: grid; place-items: center; color: #fff; background: #1459a6;
  border: 2px solid #fff; border-radius: 50%; font-weight: 700;
  box-shadow: 0 1px 5px #0006;
}
.rank-pin.first { background: #00785f; }
.popup { color: #17212a; line-height: 1.5; }
</style>
</head>
<body>
<div id="map" aria-label="Interactive map of petrol stops">
  <div id="status" role="status">Loading map…</div>
</div>
<script>
const data = __MAP_DATA__;

function initMap() {
  const status = document.getElementById("status");
  if (!window.L) {
    status.textContent = "The map library could not load. The comparison table is below.";
    return;
  }
  status.remove();

  const point = (position) => [position.lat, position.lng];
  const map = L.map("map", {scrollWheelZoom: false}).setView(point(data.start), 12);
  const bounds = L.latLngBounds([point(data.start)]);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; <a href='https://www.openstreetmap.org/copyright' target='_blank' rel='noopener'>OpenStreetMap</a> contributors"
  }).addTo(map);

  function anchor(position, label) {
    L.circleMarker(point(position), {
      radius: 6, color: "#fff", fillColor: "#242d38", fillOpacity: 1, weight: 2
    }).addTo(map).bindTooltip(label);
    bounds.extend(point(position));
  }

  anchor(data.start, "Start");
  if (data.end) anchor(data.end, "Destination");
  if (data.line.length > 1) {
    const line = L.polyline(data.line.map(point), {color: "#1459a6", weight: 5}).addTo(map);
    bounds.extend(line.getBounds());
  }

  data.stops.forEach((stop, index) => {
    const rank = index + 1;
    const icon = L.divIcon({
      className: rank === 1 ? "rank-pin first" : "rank-pin",
      html: String(rank), iconSize: [26, 26], iconAnchor: [13, 13]
    });
    const popup = document.createElement("div");
    popup.className = "popup";
    const title = document.createElement("strong");
    title.textContent = rank + ". " + stop.name;
    popup.append(title);

    [
      stop.address,
      "Live price: €" + stop.live.toFixed(3) + "/L",
      stop.estimate === null ? "" : "Estimated at arrival: €" + stop.estimate.toFixed(3) + "/L",
      "Drive to station: " + Math.round(stop.eta) + " min",
      data.distance_label + ": " + stop.distance.toFixed(1) + " km",
      "Total: €" + stop.total.toFixed(2)
    ].filter(Boolean).forEach(content => {
      const line = document.createElement("div");
      line.textContent = content;
      popup.append(line);
    });
    L.marker(point(stop.point), {
      icon, title: stop.name, alt: "Rank " + rank + ": " + stop.name
    }).addTo(map).bindPopup(popup);
    bounds.extend(point(stop.point));
  });
  if (data.end || data.stops.length) map.fitBounds(bounds, {padding: [35, 35], maxZoom: 15});
}
initMap();
</script>
</body>
</html>"""


def draw_map(start, end, line, stops, distance_label):
    def map_point(point):
        return {"lat": point[0], "lng": point[1]}

    payload = {
        "start": map_point(start), "end": map_point(end) if end else None,
        "line": [map_point(point) for point in line], "distance_label": distance_label,
        "stops": [dict(stop, point=map_point(stop["point"])) for stop in stops],
    }
    # Encode the data as JSON, never as executable markup.
    safe_data = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    html = MAP_HTML.replace("__MAP_DATA__", safe_data)
    if hasattr(st, "iframe"):
        st.iframe(html, height=510)
    else:
        from streamlit.components.v1 import html as iframe_html

        iframe_html(html, height=510)


def main():
    st.set_page_config(page_title="Tank stop planner", layout="wide")
    vehicle = require_vehicle()
    st.title("Tank stop planner")
    consumption = float(vehicle["consumption_l_per_100_km"])
    st.caption(f"{vehicle['make_model']} · {vehicle['model_year']} · {consumption:g} L/100 km")
    if st.button("Change vehicle"):
        st.session_state.pop("vehicle", None)
        st.rerun()

    fuel_code = vehicle["fuel_code"]
    fuels = {"D": ["diesel"], "X": ["e5", "e10"], "Z": ["e5", "e10"]}.get(fuel_code, [])
    if not fuels:
        st.info("Live prices are available for Super E5, Super E10 and diesel. Select a supported vehicle.")
        st.stop()

    planned = st.radio("Search type", ["Near a location", "Along a route"], horizontal=True) == "Along a route"
    with st.form("station_search"):
        first, second = st.columns(2)
        address = first.text_input("Start address or city" if planned else "Address or city")
        destination = second.text_input("Destination address or city") if planned else ""
        fuel = first.selectbox(
            "Fuel", fuels, format_func=FUEL_NAMES.__getitem__,
            help="Choose a fuel grade approved for your vehicle.",
        )
        litres = second.number_input("Litres to buy", min_value=1.0, value=40.0, step=1.0)
        radius = first.number_input(
            "Search radius around route points (km)" if planned else "Search radius (km)",
            min_value=2, max_value=25, value=8,
        )
        limit = second.selectbox(
            "Stations to check", [25, 15, 35, "All found stations"],
            help="Lower live prices are checked first with a limit. Checking all may hit the free routing quota.",
        )
        submitted = st.form_submit_button("Find the five cheapest stops", type="primary")

    if not submitted:
        return
    if not address.strip() or (planned and not destination.strip()):
        st.warning("Enter a start and destination." if planned else "Enter an address or city.")
        return

    try:
        routes_key = st.secrets["ORS_API_KEY"]
        tanker_key = st.secrets["TANKERKOENIG_API_KEY"]
    except (KeyError, FileNotFoundError):
        st.error("Add ORS_API_KEY and TANKERKOENIG_API_KEY to Streamlit Secrets.")
        return

    try:
        models = load_the_model()
    except Exception as error:
        st.error(f"Could not load THE_MODEL.joblib ({type(error).__name__}). Check the file and model dependencies.")
        return

    # Only query the APIs after an explicit search submission.
    with requests.Session() as session:
        try:
            with st.spinner("Finding stations and calculating routes…"):
                start, start_label = geocode(session, address.strip(), routes_key)
                end, end_label, direct, line = start, None, None, []
                if planned:
                    end, end_label = geocode(session, destination.strip(), routes_key)
                    direct = route(session, start, end, routes_key)
                    if direct is None:
                        raise SearchError("No driving route was found between these locations.")
                    line = direct["line"]
                    if len(line) < 2:
                        raise SearchError("The routing service returned no route line for the station search.")

                centres = list(route_search_points(line, radius * 1.5)) if planned else [start]
                stations, failed_searches = find_stations(session, centres, radius, fuel, tanker_key)
                if not stations:
                    st.info("No stations with a reported price were found. Try a wider search radius.")
                    return

                # Use one live reference price for driving cost across all candidates.
                reference_price = median(station["price"] for station in stations)
                stations.sort(key=lambda station: (station["price"], station["id"]))
                candidates = stations[:limit] if isinstance(limit, int) else stations
                departure = datetime.now(ZoneInfo("Europe/Berlin"))
                stops, failed_routes, first_route_error = [], 0, None
                progress = st.progress(0, text=f"Checking 0 of {len(candidates)} stations")

                for index, station in enumerate(candidates, 1):
                    try:
                        stop = compare_stop(
                            session, station, start, end, direct, routes_key, fuel,
                            departure, models, litres, consumption, reference_price,
                        )
                        if stop is not None:
                            stops.append(stop)
                        else:
                            failed_routes += 1
                    except SearchError as error:
                        failed_routes += 1
                        first_route_error = first_route_error or error
                        if "HTTP 401" in str(error) or "HTTP 403" in str(error):
                            raise
                        if "HTTP 429" in str(error):
                            failed_routes += len(candidates) - index
                            break
                    progress.progress(index / len(candidates),
                                      text=f"Checking {index} of {len(candidates)} stations")

                progress.empty()
                if not stops and first_route_error:
                    raise first_route_error
        except SearchError as error:
            st.error(str(error))
            return

    if not stops:
        st.info("No driving route could be calculated through these stations.")
        return

    stops = sorted(stops, key=lambda stop: (stop["total"], stop["distance"], stop["id"]))[:5]
    distance_label = "Extra driving distance" if planned else "Driving distance to station"
    st.subheader(f"Cheapest {len(stops)} stops checked")
    st.caption(f"{start_label} → {end_label}" if planned else start_label)
    st.caption(
        f"{len(candidates) - failed_routes} of {len(stations)} stations with a reported {FUEL_NAMES[fuel]} price checked. "
        f"Driving fuel cost uses a shared reference price of €{reference_price:.3f}/L."
    )
    if failed_searches or failed_routes:
        st.warning(
            f"Results are partial. {failed_searches} price search areas and "
            f"{failed_routes} station routes could not be included."
        )

    # Use the same ordered results for the clickable map pins and the table.
    draw_map(start, end if planned else None, line, stops, distance_label)
    table = []
    for rank, stop in enumerate(stops, 1):
        estimate = stop["estimate"]
        row = {
            "Rank": rank, "Station": stop["name"], "Street": stop["address"],
            "Live €/L": f"{stop['live']:.3f}",
            "Estimated at arrival €/L": "—" if estimate is None else f"{estimate:.3f}",
            "Drive to station": f"{stop['eta']:.0f} min",
            distance_label: f"{stop['distance']:.1f} km",
        }
        if not planned:
            row["Round trip"] = f"{stop['charge_km']:.1f} km"
        row["Driving fuel cost"] = f"€{stop['driving_cost']:.2f}"
        row["Total"] = f"€{stop['total']:.2f}"
        table.append(row)

    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(
        "Totals include the fuel you buy and estimated fuel for the detour or round trip. "
        "The ranking uses the arrival estimate when available. Driving times exclude live traffic."
    )
    st.markdown("[Price data: Tankerkönig](https://www.tankerkoenig.de/) · Routes: [openrouteservice](https://openrouteservice.org/)")


if __name__ == "__main__":
    main()
