"""Compare the total cost of refuelling stops in Germany.

The planner uses either a database rating or a manually entered consumption
in L/100 km. Live searches find stations and prices through Tankerkönig.
Demo searches spread fictional stops within the chosen radius of the start
or sampled route points and assign sample prices. Both modes use
openrouteservice for driving distances.

For arrivals from 45 minutes through 24 hours, THE_MODEL estimates the price
change from the starting price. It selects a tree for the chosen fuel and
rounds the ETA down to a 15-minute interval for that lookup. The starting
price is used when an arrival estimate is unavailable.

The total combines the cost of the requested fuel with the estimated fuel
used on the round trip or detour. The map and table rank checked stops by
that total.

Data and software sources:
- Natural Resources Canada, Fuel Consumption Ratings:
  https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64
- Tankerkönig, live and historical fuel prices: https://www.tankerkoenig.de/
- openrouteservice and Pelias, routing and geocoding:
  https://openrouteservice.org/ and https://pelias.io/
- Leaflet and OpenStreetMap contributors, map rendering and basemap:
  https://leafletjs.com/ and https://www.openstreetmap.org/copyright

AI attribution: ChatGPT (OpenAI, ChatGPT Plus) supported several stages of this project, 
including clarifying technical concepts, programming and language editing. We used OpenAI ChatGPT 
to generate and revise parts of the application’s code and combine them into app.py. Every AI-Inclussion
was always in accordance with the HSG AI-guidelines. All AI -generated content was critically
reviewed by us before adapting it ourselves. 
"""

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from math import asin, atan2, cos, degrees, isfinite, radians, sin, sqrt
from pathlib import Path
from statistics import median
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import joblib
import requests
import streamlit as st


# Requirement 4 — Vehicle and fuel selection.
# Load consumption ratings and let the driver confirm one fuel grade.
DATA_FILES = (
    "my1995-2014-fuel-consumption-ratings-5-cycle.csv",
    "my2015-2024-fuel-consumption-ratings.csv",
)
FUEL_TYPES = {
    "X": "Regular petrol",
    "Z": "Premium petrol",
    "D": "Diesel",
}
PUMP_FUELS = {
    "e5": ("Super E5", {"X", "Z"}),
    "e10": ("Super E10", {"X", "Z"}),
    "diesel": ("Diesel", {"D"}),
}
NOT_FOUND = "We couldn't find this vehicle. Check the model, model year or fuel type"


@dataclass(frozen=True)
class Vehicle:
    make_model: str
    model_year: int
    fuel_code: str
    engine_l: str
    transmission: str
    consumption_l_per_100_km: float

    @property
    def variant_label(self) -> str:
        return (
            f"{self.engine_l} L engine · {self.transmission} transmission · "
            f"{self.consumption_l_per_100_km:g} L/100 km"
        )


def load_vehicles(data_dir: Path) -> list[Vehicle]:
    """Read the published combined rating and collapse identical variants."""
    vehicles = set()
    for filename in DATA_FILES:
        with (data_dir / filename).open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                vehicles.add(Vehicle(
                    make_model=f"{row['Make']} {row['Model']}".strip(),
                    model_year=int(row["Model year"]),
                    fuel_code=row["Fuel type"],
                    engine_l=row["Engine size (L)"],
                    transmission=row["Transmission"],
                    consumption_l_per_100_km=float(row["Combined (L/100 km)"]),
                ))
    return sorted(vehicles, key=lambda car: (
        car.make_model.casefold(), car.model_year, car.fuel_code,
        car.variant_label,
    ))


def require_vehicle() -> dict:
    """Show setup until confirmed, then return the vehicle for the next screen."""
    confirmed = st.session_state.get("vehicle")
    if confirmed and confirmed.get("pump_fuel") in PUMP_FUELS:
        return confirmed

    st.subheader("Your vehicle")
    consumption_source = st.radio(
        "Fuel consumption", ["Look up my vehicle", "Enter consumption manually"], horizontal=True,
    )
    if consumption_source == "Enter consumption manually":
        consumption = st.number_input(
            "Fuel consumption (L/100 km)", min_value=0.01, value=6.5, step=0.1, format="%.2f",
        )
        pump_fuel = st.radio(
            "Fuel type", list(PUMP_FUELS), index=None, horizontal=True,
            format_func=lambda fuel: PUMP_FUELS[fuel][0], key="manual_fuel",
        )
        if st.button("Continue", type="primary", disabled=pump_fuel is None):
            st.session_state["vehicle"] = {
                "consumption_l_per_100_km": consumption,
                "pump_fuel": pump_fuel,
            }
            st.rerun()
        st.stop()

    st.write("Choose your vehicle to look up its combined fuel consumption.")
    try:
        vehicles = load_vehicles(Path(__file__).resolve().parent)
    except FileNotFoundError as error:
        st.error(f"Missing vehicle data file: {Path(error.filename).name}")
        st.stop()

    models = {car.make_model.casefold(): car.make_model for car in vehicles}
    make_model = st.selectbox(
        "Make and model", sorted(models.values(), key=str.casefold), index=None,
        placeholder="Search, e.g. Audi A3", accept_new_options=True,
    )
    if make_model is None:
        st.stop()

    # Resolve the entered name before limiting years and grades to matching records.
    requested_model = make_model.strip().casefold()
    cars = [car for car in vehicles if car.make_model.casefold() == requested_model]
    if not cars:
        st.warning(NOT_FOUND)
        st.stop()

    model_year = st.selectbox(
        "Model year", sorted({car.model_year for car in cars}, reverse=True),
        index=None, placeholder="Select a model year", key=f"vehicle_year:{requested_model}",
    )
    if model_year is None:
        st.stop()

    cars = [car for car in cars if car.model_year == model_year]
    rated_fuels = {car.fuel_code for car in cars}
    fuel_options = [fuel for fuel, (_, codes) in PUMP_FUELS.items() if codes & rated_fuels]
    if not fuel_options:
        st.info("This vehicle has no fuel match in the planner. Live prices cover Super E5, Super E10 and diesel.")
        st.stop()

    # Match rating categories to the available pump grades. X and Z describe
    # Canadian petrol categories and cannot establish German grade compatibility.
    pump_fuel = st.radio(
        "Fuel type", fuel_options, index=None, horizontal=True,
        format_func=lambda fuel: PUMP_FUELS[fuel][0],
        key=f"vehicle_fuel:{requested_model}:{model_year}",
        help="Check your owner’s manual for the required octane and E10 compatibility. The ratings CSV cannot confirm either.",
    )
    if pump_fuel is None:
        st.stop()

    matches = [car for car in cars if car.fuel_code in PUMP_FUELS[pump_fuel][1]]
    show_rating = len({car.fuel_code for car in matches}) > 1

    selected = matches[0]
    if len(matches) > 1:
        selected = st.selectbox(
            "Engine and transmission", matches,
            format_func=lambda car: (
                f"{car.variant_label} · {FUEL_TYPES[car.fuel_code]} rating"
                if show_rating else car.variant_label
            ), index=None,
            placeholder="Select your vehicle variant",
            key=f"vehicle_variant:{requested_model}:{model_year}:{pump_fuel}",
        )
        if selected is None:
            st.stop()

    st.write(f"Combined fuel consumption: **{selected.consumption_l_per_100_km:g} L/100 km**")
    if st.button("Continue", type="primary"):
        st.session_state["vehicle"] = dict(asdict(selected), pump_fuel=pump_fuel)
        st.rerun()
    st.stop()


# Requirement 2 — Geocoding, driving directions and live station prices.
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


def demo_stations(start, line, radius, fuel):
    """Place 12 fictional stops at varying bearings and distances within the radius."""
    if line:
        length = sum(air_km(a, b) for a, b in zip(line, line[1:]))
        if length <= 0:
            return []
        # Place two stops around each of six points along the driving route.
        route_points = list(route_search_points(line, length / 7))[1:7]
        centres = [point for point in route_points for _ in range(2)]
    else:
        centres = [start] * 12

    base_price = {"e5": 1.70, "e10": 1.64, "diesel": 1.58}[fuel]
    price_offsets = (0.019, 0.059, 0.009, 0.039, 0.029, 0.049,
                     0.069, 0.014, 0.079, 0.034, 0.024, 0.054)
    radius_fractions = (0.22, 0.68, 0.40, 0.88, 0.56, 0.76)
    stations = []
    for index, (latitude, longitude) in enumerate(centres):
        lat = radians(latitude)
        bearing = radians(index * 137.5)
        # Convert the chosen distance and bearing to a point on the globe.
        angular_distance = radius * radius_fractions[index % len(radius_fractions)] / 6371
        new_lat = asin(
            sin(lat) * cos(angular_distance) + cos(lat) * sin(angular_distance) * cos(bearing)
        )
        longitude_delta = atan2(
            sin(bearing) * sin(angular_distance) * cos(lat),
            cos(angular_distance) - sin(lat) * sin(new_lat),
        )
        stations.append({
            "id": f"demo-{index + 1}", "name": f"Demo stop {index + 1}",
            "lat": degrees(new_lat), "lng": (longitude + degrees(longitude_delta) + 180) % 360 - 180,
            "price": round(base_price + price_offsets[index], 3),
        })
    return stations


# Requirement 5 — Estimate station prices at arrival using THE_MODEL.
# The seven-month export has a separate price-change tree for each fuel and ETA.
@st.cache_resource
def load_the_model():
    # Cache the fitted trees so subsequent searches reuse the same model.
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


# Cost comparison — Use actual route distances and the vehicle's consumption.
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
    # km × L/100 km ÷ 100 gives driving litres, then €/L gives the driving cost.
    driving_cost = charge_km * consumption / 100 * reference_price

    return {
        "id": station["id"], "name": station["name"], "point": point,
        "address": " ".join(str(station[field]) for field in ("street", "houseNumber")
                            if station.get(field)),
        "live": live_price, "estimate": estimate, "eta": eta, "distance": distance,
        "charge_km": charge_km, "driving_cost": driving_cost,
        "total": litres * fuel_price + driving_cost,
    }


# Requirement 3 — Visualize ranked stations and route geometry.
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
      data.price_label + ": €" + stop.live.toFixed(3) + "/L",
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


def draw_map(start, end, line, stops, distance_label, price_label):
    def map_point(point):
        return {"lat": point[0], "lng": point[1]}

    payload = {
        "start": map_point(start), "end": map_point(end) if end else None,
        "line": [map_point(point) for point in line], "distance_label": distance_label,
        "price_label": price_label,
        "stops": [dict(stop, point=map_point(stop["point"])) for stop in stops],
    }
    # Escape less-than signs before embedding JSON in the script element.
    safe_data = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    html = MAP_HTML.replace("__MAP_DATA__", safe_data)
    if hasattr(st, "iframe"):
        st.iframe(html, height=510)
    else:
        from streamlit.components.v1 import html as iframe_html

        iframe_html(html, height=510)


# Requirements 1 and 4 — Present the refuelling comparison and accept search inputs.
def main():
    st.set_page_config(page_title="Tank stop planner", layout="wide")
    st.title("Tank stop planner")
    st.write(
        "Find the lowest total refuelling cost near a German address or along a route, "
        "including the fuel you spend driving to the station."
    )
    demo = st.radio("Price mode", ["Live", "Demo"], horizontal=True) == "Demo"
    price_label = "Demo price" if demo else "Live price"
    if demo:
        st.info("Demo mode uses fictional stops and prices. Driving distances and times come from openrouteservice.")
    vehicle = require_vehicle()
    consumption = float(vehicle["consumption_l_per_100_km"])
    fuel = vehicle["pump_fuel"]
    fuel_label = PUMP_FUELS[fuel][0]
    vehicle_label = f"{vehicle['make_model']} · {vehicle['model_year']}" if "make_model" in vehicle else "Manual entry"
    st.caption(f"{vehicle_label} · {consumption:g} L/100 km · {fuel_label}")
    if st.button("Change vehicle or consumption"):
        st.session_state.pop("vehicle", None)
        st.rerun()

    # Requirement 4 — The search mode determines the required inputs and distance metric.
    planned = st.radio("Search type", ["Near a location", "Along a route"], horizontal=True) == "Along a route"
    with st.form("station_search"):
        first, second = st.columns(2)
        address = first.text_input("Start address or city" if planned else "Address or city")
        destination = second.text_input("Destination address or city") if planned else ""
        litres = second.number_input("Litres to buy", min_value=1.0, value=40.0, step=1.0)
        radius = first.number_input(
            "Search radius around route points (km)" if planned else "Search radius (km)",
            min_value=2, max_value=25, value=8,
        )
        limit = "All found stations"
        if not demo:
            limit = second.selectbox(
                "Stations to check", [25, 15, 35, "All found stations"],
                help="Lower live prices are checked first with a limit. Checking all may hit the free routing quota.",
            )
        submitted = st.form_submit_button("Find the cheapest stops", type="primary")

    if not submitted:
        return
    if not address.strip() or (planned and not destination.strip()):
        st.warning("Enter a start and destination." if planned else "Enter an address or city.")
        return

    required_keys = ("ORS_API_KEY",) if demo else ("ORS_API_KEY", "TANKERKOENIG_API_KEY")
    try:
        routes_key = st.secrets["ORS_API_KEY"]
        tanker_key = None if demo else st.secrets["TANKERKOENIG_API_KEY"]
    except (KeyError, FileNotFoundError):
        st.error(f"Required Streamlit Secrets for this mode: {', '.join(required_keys)}.")
        return

    try:
        models = load_the_model()
    except Exception as error:
        st.error(f"Could not load THE_MODEL.joblib ({type(error).__name__}). Check the file and model dependencies.")
        return

    # Requirement 2 — Query geocoding, directions and prices after form submission.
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

                if demo:
                    stations, failed_searches = demo_stations(start, line, radius, fuel), 0
                else:
                    centres = list(route_search_points(line, radius * 1.5)) if planned else [start]
                    stations, failed_searches = find_stations(session, centres, radius, fuel, tanker_key)
                if not stations:
                    st.info("No demo stops could be placed on this route." if demo else
                            "No stations with a reported price were found. Try a wider search radius.")
                    return

                # Use one reference price for driving cost across the whole search.
                reference_price = median(station["price"] for station in stations)
                stations.sort(key=lambda station: (station["price"], station["id"]))
                candidates = stations[:limit] if isinstance(limit, int) else stations
                departure = datetime.now(ZoneInfo("Europe/Berlin"))
                stops, first_route_error = [], None
                progress = st.progress(0, text=f"Checking 0 of {len(candidates)} stops")

                for index, station in enumerate(candidates, 1):
                    try:
                        stop = compare_stop(
                            session, station, start, end, direct, routes_key, fuel,
                            departure, models, litres, consumption, reference_price,
                        )
                        if stop is not None:
                            stops.append(stop)
                    except SearchError as error:
                        first_route_error = first_route_error or error
                        if "HTTP 401" in str(error) or "HTTP 403" in str(error):
                            raise
                        if "HTTP 429" in str(error):
                            break
                    progress.progress(index / len(candidates),
                                      text=f"Checking {index} of {len(candidates)} stops")

                progress.empty()
                if not stops and first_route_error:
                    raise first_route_error
        except SearchError as error:
            st.error(str(error))
            return

    if not stops:
        st.info("No driving route could be calculated through these stations.")
        return

    stops = sorted(stops, key=lambda stop: (stop["total"], stop["distance"], stop["id"]))
    distance_label = "Extra driving distance" if planned else "Driving distance to station"
    st.subheader("Cheapest stops checked")
    st.caption(f"{start_label} → {end_label}" if planned else start_label)
    stop_count = (
        f"{len(stops)} of {len(stations)} fictional stops shown."
        if demo else f"{len(stops)} of {len(stations)} stations found with a {fuel_label} price are shown."
    )
    st.caption(
        f"{stop_count} "
        f"Driving fuel cost uses a shared reference price of €{reference_price:.3f}/L."
    )
    failed_routes = len(candidates) - len(stops)
    if failed_searches or failed_routes:
        st.warning(
            f"Results are partial. {failed_searches} price search areas and "
            f"{failed_routes} stop routes could not be included."
        )

    # Requirement 3 — Share one ranking between the clickable map pins and table.
    draw_map(start, end if planned else None, line, stops, distance_label, price_label)
    table = []
    for rank, stop in enumerate(stops, 1):
        estimate = stop["estimate"]
        row = {
            "Rank": rank, "Station": stop["name"], "Street": stop["address"],
            "Demo €/L" if demo else "Live €/L": f"{stop['live']:.3f}",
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
    routes_credit = "[Routes: openrouteservice](https://openrouteservice.org/)"
    if demo:
        st.markdown(f"Fictional stops and sample prices · {routes_credit}")
    else:
        st.markdown(f"[Price data: Tankerkönig](https://www.tankerkoenig.de/) · {routes_credit}")

    # Both modes link to the stop ranked first by total cost.
    latitude, longitude = stops[0]["point"]
    directions = urlencode({
        "api": 1,
        "destination": f"{latitude},{longitude}",
        "travelmode": "driving",
    })
    label = (
        "Open cheapest stop in Google Maps"
        if demo else "Open cheapest stop in Google Maps"
    )
    st.link_button(label, f"https://www.google.com/maps/dir/?{directions}")


if __name__ == "__main__":
    main()