"""Run: pip install streamlit pandas scikit-learn
        streamlit run app.py      (train_delays.csv in the same folder)"""
import datetime as dt

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

CATS = ["train_type", "source_station", "destination_station"]


def features(d):
    dep = d.scheduled_departure
    X = pd.get_dummies(d[CATS], dtype=int)
    X["month"] = dep.dt.month
    X["weekday"] = dep.dt.dayofweek
    X["hour"] = dep.dt.hour
    X["duration_min"] = (d.scheduled_arrival - dep).dt.total_seconds() / 60
    return X


@st.cache_resource
def train():
    d = pd.read_csv("train_delays.csv",
                    parse_dates=["scheduled_departure", "scheduled_arrival"])
    X = features(d)
    model = RandomForestClassifier(n_estimators=100, max_depth=10,
                                   class_weight="balanced", random_state=42)
    model.fit(X, d.departure_delay_min > 15)
    return d, model, X.columns


d, model, columns = train()
st.title("Train Delay Classification")
st.warning("Demo only: on test data this model was no better than random guessing.")

row = {c: st.selectbox(c.replace("_", " ").title(), sorted(d[c].unique())) for c in CATS}
date = st.date_input("Departure date")
time = st.time_input("Departure time", dt.time(12, 0))
hours = st.number_input("Scheduled journey (hours)", 1.0, 60.0, 8.0)

if st.button("Predict"):
    if row["source_station"] == row["destination_station"]:
        st.error("Source and destination must be different.")
    else:
        row["scheduled_departure"] = pd.Timestamp.combine(date, time)
        row["scheduled_arrival"] = row["scheduled_departure"] + pd.Timedelta(hours=hours)
        x = features(pd.DataFrame([row])).reindex(columns=columns, fill_value=0)
        late = model.predict(x)[0]
        st.subheader("Likely late (over 15 min)" if late else "Likely on time")
st.subheader("Trips the model predicts as late")
pred_late = d[model.predict(features(d))].head(20).copy()
pred_late["journey_hours"] = (pred_late.scheduled_arrival
                              - pred_late.scheduled_departure).dt.total_seconds() / 3600
st.dataframe(pred_late[["train_type", "source_station", "destination_station",
                        "scheduled_departure", "scheduled_arrival",
                        "journey_hours", "departure_delay_min"]], hide_index=True)