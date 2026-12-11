r"""Web GIS decision-support app: Manavgat land valuation (CME434 final project).

Run:  .venv\Scripts\python -m streamlit run app/app.py

Every page shows the project title, the group members, the supervisor and the "guidance only" note, drawn here
before the page runs. All processing is local: the trained model, the listings, the OpenStreetMap layers and the
remote-sensing GeoTIFFs are files in this repository; the online basemap is optional.
"""

import streamlit as st

import shared

st.set_page_config(page_title="Manavgat land valuation", page_icon=":material/landscape:", layout="wide")

page = st.navigation(
    [
        st.Page("app_pages/valuation_map.py", title="Valuation map", icon=":material/map:", default=True,
                help="Click any place or listing to see its estimated price per m² and check whether an asking price "
                     "is fair."),
        st.Page("app_pages/find_land.py", title="Find land", icon=":material/search:",
                help="Search listings by budget, area and zoning, and see the best-value options on the map."),
        st.Page("app_pages/scenarios.py", title="Scenarios", icon=":material/science:",
                help="Change emsal or zoning, or add a park or station, and see how the predicted value changes."),
        st.Page("app_pages/price_index.py", title="Price index map", icon=":material/grid_on:",
                help="Estimated prices as an index (district median = 100), per 100 m square and per mahalle."),
        st.Page("app_pages/compare_models.py", title="Compare models", icon=":material/compare:",
                help="All nine models side by side: accuracy on unseen areas, estimates for the same place, reaction "
                     "to one feature, and a live test with your own settings."),
        st.Page("app_pages/data_model.py", title="Data & model", icon=":material/database:",
                help="Upload new listings or feature data, retrain the model, compare accuracy and download results."),
        st.Page("app_pages/help.py", title="Help", icon=":material/help:",
                help="Tutorial for every page, and the ideas behind the values: GIS, the features, the models, how "
                     "they are tested, what drives the price, limits and a glossary."),
    ],
    position="top",
)

shared.header()
page.run()
