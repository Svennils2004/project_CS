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