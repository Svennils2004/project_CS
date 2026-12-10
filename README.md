# Tank Stop Planner

[Open the app on Streamlit](https://projectcs-p9apcu2xksayt9ivuqjqma.streamlit.app/)

Tank Stop Planner ranks refuelling stops in Germany by the estimated cost of buying fuel and driving to the station. Search near an address or along a route, then look up your vehicle’s fuel consumption or enter it manually in L/100 km.

## Files needed to run the app

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit application and entry point |
| `requirements.txt` | Python dependencies |
| `THE_MODEL.joblib` | Trained model used to estimate E5, E10 and diesel prices at arrival |
| `my1995-2014-fuel-consumption-ratings-5-cycle.csv` | Vehicle fuel-consumption ratings for model years 1995–2014 |
| `my2015-2024-fuel-consumption-ratings.csv` | Vehicle fuel-consumption ratings for model years 2015–2024 |

Keep these files together in the same folder.

## Run locally

1. Open a terminal in the project folder and install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Create a folder named `.streamlit` in the project folder. Inside it, create `secrets.toml` with these entries and replace the placeholders with valid API keys:

   ```toml
   ORS_API_KEY = "eyJvcmciOiI1YjNjZTM1OTc4NTExMTAwMDFjZjYyNDgiLCJpZCI6IjI0NzU3OGI4NmYwZDQ0YTA5MGFhNzNkNzNiZWJlMWUzIiwiaCI6Im11cm11cjY0In0="
   TANKERKOENIG_API_KEY = "8ebbd031-5cb6-45dd-8348-cb78bbc4c5ed"
   ```

   **Demo mode** uses fictional stops and prices and requires only `ORS_API_KEY` for address lookup and driving routes. **Live mode** requires both keys. Keep real keys out of the repository and submission ZIP.

3. Start the app:

   ```bash
   python -m streamlit run app.py
   ```

## Data and external services

| Resource | Used for |
| --- | --- |
| [Natural Resources Canada](https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64) | Vehicle fuel-consumption CSVs |
| [Tankerkönig](https://creativecommons.tankerkoenig.de/) and its [historical archive](https://data.tankerkoenig.de/) | Live station data and historical prices used to train the model |
| [HeiGIT API](https://api.heigit.org/) | OpenRouteService driving routes, distances and times, and Pelias address lookup |
| [Leaflet](https://leafletjs.com/) and [OpenStreetMap](https://www.openstreetmap.org/copyright) | Interactive map and basemap tiles |
| [Google Maps](https://www.google.com/maps/) | Directions link to the highest-ranked stop |