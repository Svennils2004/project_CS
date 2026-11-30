import csv
from pathlib import Path

import streamlit as st

FILES = (
    "my1995-2014-fuel-consumption-ratings-5-cycle.csv",
    "my2015-2024-fuel-consumption-ratings.csv",
)
FUELS = {
    "X": "Regular petrol",
    "Z": "Premium petrol",
    "D": "Diesel",
    "E": "E85 ethanol",
    "N": "Natural gas",
}


@st.cache_data
def load_vehicles(folder):
    # 1. Read both CSVs and group variants by make/model, year and fuel.
    vehicles = {}
    for filename in FILES:
        with (folder / filename).open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                name = f"{row['Make']} {row['Model']}"
                key = (name, int(row["Model year"]), row["Fuel type"])
                consumption = float(row["Combined (L/100 km)"])
                variant = (
                    f"{row['Engine size (L)']} L engine · {row['Transmission']} "
                    f"transmission · {consumption:g} L/100 km"
                )
                vehicles.setdefault(key, {})[variant] = consumption
    return vehicles


def require_vehicle():
    # 2. Show setup until the user confirms a vehicle, then return it.
    if "vehicle" in st.session_state:
        return st.session_state["vehicle"]

    st.title("Your vehicle")
    try:
        vehicles = load_vehicles(Path(__file__).resolve().parent)
    except FileNotFoundError as error:
        st.error(f"Missing vehicle data file: {Path(error.filename).name}")
        st.stop()

    names = sorted({name for name, _, _ in vehicles}, key=str.casefold)
    years = sorted({year for _, year, _ in vehicles}, reverse=True)

    name = st.selectbox(
        "Make and model", names, index=None,
        placeholder="Search, e.g. Audi A3", accept_new_options=True,
    )
     # Wait for the user to select a make and model.
    if name is None:
        st.stop()

    # Show only the years available for that exact model.
    years = sorted(
        {year for model, year, _ in vehicles if model == name},
        reverse=True,
    )
    if not years:
        st.warning("We couldn't find this vehicle. Check the model, model year or fuel type")
        st.stop()

    year = st.selectbox("Model year", years, index=None, key=f"year:{name}")
    fuel = st.selectbox(
        "Fuel type", list(FUELS), index=None, format_func=FUELS.__getitem__
    )
 # 3. Show only the fuels available for the selected model and year.
    if name is None or year is None:
        st.stop()

    fuel_options = [code for code in FUELS if (name, year, code) in vehicles]
    if not fuel_options:
        st.warning(
            "We couldn't find this vehicle. Check the model, model year or fuel type"
        )
        st.stop()

    fuel = st.radio(
        "Fuel type",
        fuel_options,
        format_func=FUELS.__getitem__,
        index=None,
        horizontal=True,
        key=f"fuel:{name}:{year}",
    )
    if fuel is None:
        st.stop()

    # Look up the variants for the fuel the user clicked.
    variants = vehicles[(name, year, fuel)]
    if len(variants) == 1:
        variant = next(iter(variants))
    else: 
        variant = st.selectbox(
            "Engine and transmission",
            sorted(variants),
            index=None,
            key=f"variant:{name}:{year}:{fuel}",
        )
        if variant is None:
            st.stop()
     # 4. Save the selected vehicle and open the next screen on Continue.
    consumption = variants[variant]
    st.write(f"Combined fuel consumption: **{consumption:g} L/100 km**")

    if st.button("Continue", type="primary"):
        st.session_state["vehicle"] = {
            "make_model": name,
            "model_year": year,
            "fuel_code": fuel,
            "consumption_l_per_100_km": consumption,
        }
        st.rerun()

    st.stop()


if __name__ == "__main__":
    # 5. Temporary next screen for testing this file on its own.
    vehicle = require_vehicle()
    st.title("Vehicle confirmed")
    st.write(f"{vehicle['make_model']} ({vehicle['model_year']})")
    st.write(f"Combined fuel consumption: {vehicle['consumption_l_per_100_km']:g} L/100 km")

    if st.button("Change vehicle"):
        del st.session_state["vehicle"]
        st.rerun()

