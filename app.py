import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Boston Airbnb Price Estimator", layout="wide")


@st.cache_resource
def load():
    with open("app_numbers.json") as f:
        nums = json.load(f)
    return joblib.load("model.pkl"), nums


model, nums = load()

st.title("What should a new Boston Airbnb charge per night?")
st.markdown(
    "A starting nightly price for a new Boston listing, predicted from what a host knows before the "
    "first booking. The range shows how far real prices fell from the model's predictions on listings "
    "from hosts it never saw."
)

with st.sidebar:
    st.header("Your listing")
    hoods = nums["neighbourhoods"]
    hood = st.selectbox("Neighbourhood", hoods, index=hoods.index(nums["default_neighbourhood"]))
    room = st.selectbox("Room type", nums["room_types"])
    guests = st.slider("Guests", 1, 16, 2)
    bedrooms = st.slider("Bedrooms (0 = studio)", 0, 8, 1)
    bathrooms = st.slider("Bathrooms", 0.0, 5.0, 1.0, step=0.5)
    shared = st.checkbox("The bathroom is shared", value=False)
    stay = st.radio("Stay length", ["Short stays (under 29 nights)", "Monthly (29+ night minimum)"])
    amenities = st.slider("Number of amenities listed", 0, 120, int(round(nums["defaults"]["n_amenities"])))
monthly = stay.startswith("Monthly")


def make_row(guests_value):
    row = dict(nums["defaults"])
    for col in nums["columns"]:
        if col.startswith(("neighbourhood_cleansed_", "room_type_", "property_group_")):
            row[col] = 0.0
    chosen = (f"neighbourhood_cleansed_{hood}", f"room_type_{room}",
              f"property_group_{nums['property_for_room'][room]}")
    for col in chosen:
        if col in row:  # the first category of each feature has no column of its own
            row[col] = 1.0
    lat, lon = nums["centroids"][hood]
    row.update({
        "latitude": lat, "longitude": lon, "accommodates": guests_value, "bedrooms": bedrooms,
        "beds": max(1, bedrooms), "bathrooms": bathrooms, "bath_shared": float(shared),
        "n_amenities": amenities, "minimum_nights": 30.0 if monthly else nums["short_min_nights"],
        "monthly_stay": float(monthly),
    })
    return row


X = pd.DataFrame([make_row(guests)])[nums["columns"]]
log_pred = model.predict(X)[0]
price = np.exp(log_pred)
lo, hi = np.exp(log_pred + nums["err_lo"]), np.exp(log_pred + nums["err_hi"])

c1, c2, c3 = st.columns(3)
c1.metric("Suggested starting price", f"${price:,.0f} a night")
c2.metric(f"{nums['level']:.0%} range", f"${lo:,.0f} to ${hi:,.0f}")
c3.metric("Typical error on held-out listings", f"${nums['test_mae_usd']:,.0f}")
st.caption(
    f"The range is the middle {nums['level']:.0%} of the model's errors on held-out Boston listings. "
    f"On a separate set of held-out listings it contained {nums['measured_coverage']:.0%} of real prices. "
    "It shows typical error, not every source of uncertainty. Data: Inside Airbnb, Boston, scraped "
    "19 September 2026 (CC BY 4.0)."
)

grid = np.arange(1, 17)
Xg = pd.DataFrame([make_row(int(g)) for g in grid])[nums["columns"]]
pg = model.predict(Xg)
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.fill_between(grid, np.exp(pg + nums["err_lo"]), np.exp(pg + nums["err_hi"]), color="#257de0",
                alpha=0.15, linewidth=0, label=f"{nums['level']:.0%} range")
ax.plot(grid, np.exp(pg), color="#257de0", linewidth=2, label="Predicted price")
ax.scatter([guests], [price], color="#191919", zorder=3, s=40, label="Your listing")
ax.set_xticks(grid)
ax.set_xlabel("Guests")
ax.set_ylabel("Nightly price ($)")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e7e7e7")
ax.legend(frameon=False, loc="upper left")
ax.set_title("How the estimate changes with guests, other inputs held fixed", loc="left", fontsize=11)
st.pyplot(fig)
