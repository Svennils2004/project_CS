# AI assistance: OpenAI ChatGPT helped write this prediction module.
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import streamlit as st


@st.cache_resource
def load_model():
    # Load the seven-month trees once for the Streamlit app.
    return joblib.load(Path(__file__).with_name("THE_MODEL.joblib"))


def price_for_stop(fuel, live_price, eta_minutes):
    # Check the actual ETA before rounding it for the model.
    if not 45 <= eta_minutes <= 1440:
        return live_price, "Current price"

    # Round down only to select the tree. For example, 68 becomes 60.
    model_eta = int(eta_minutes // 15) * 15
    tree = load_model().get((fuel, model_eta))
    if tree is None:
        return live_price, "Current price"

    # The tree predicts a change in €/L from the live price.
    now = datetime.now(ZoneInfo("Europe/Berlin"))
    departure_minute = now.hour * 60 + now.minute
    change = tree.predict([[departure_minute, live_price]])[0]
    return live_price + float(change), "Estimated at arrival"

if __name__ == "__main__":
    import requests

    st.title("Tankerkönig live price and forecast test")

    fuel = st.selectbox("Fuel", ["e5", "e10", "diesel"])
    eta_minutes = st.number_input("Drive time to the station (minutes)", min_value=0, value=68)

    if st.button("Fetch live price and test forecast"):
        # Find a station with a live price near Konstanz.
        try:
            response = requests.get(
                "https://creativecommons.tankerkoenig.de/json/list.php",
                params={
                    "lat": 47.66,
                    "lng": 9.17,
                    "rad": 5,
                    "type": fuel,
                    "sort": "dist",
                    "apikey": st.secrets["TANKERKOENIG_API_KEY"],
                },
                timeout=15,
            )
            response.raise_for_status()
            data = response.json()
        except (KeyError, FileNotFoundError):
            st.error("Add TANKERKOENIG_API_KEY to this Streamlit test app's Secrets.")
            st.stop()
        except (requests.RequestException, ValueError):
            st.error("Could not retrieve live prices from Tankerkönig.")
            st.stop()

        if not data.get("ok"):
            st.error("Tankerkönig rejected the search. Check the API key.")
            st.stop()

        station = next(
            (row for row in data["stations"] if (row.get("price") or 0) > 0),
            None,
        )
        if station is None:
            st.warning("No station with a live price was found for this fuel.")
            st.stop()

        # Run THE_MODEL with the live price and the ETA you entered.
        live_price = station["price"]
        result, label = price_for_stop(fuel, live_price, eta_minutes)

        st.write(station["name"])
        st.write(f"Live price: €{live_price:.3f}/L")
        st.write(f"Drive time: {eta_minutes} minutes")
        st.write(f"**{label}: €{result:.3f}/L**")

        if label == "Estimated at arrival":
            model_eta = (eta_minutes // 15) * 15
            st.caption(f"Tree used: {fuel.upper()}, {model_eta} minutes")