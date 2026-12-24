"""Shows the alarms and the sensors of the official test engines.

    streamlit run dashboard.py
"""
import plotly.express as px
import streamlit as st

import config
import data_loader
import models
from preprocessing import prepare_datasets

st.set_page_config(page_title="Predictive Maintenance Dashboard", layout="wide")


@st.cache_data(show_spinner="Preparing the data...")
def load_datasets():
    return prepare_datasets(*data_loader.load_data())


@st.cache_data
def load_sensors():
    """The measurements in their own units, for the curves."""
    return data_loader.load_data()[1]


@st.cache_resource(show_spinner="Training the model...")
def train_model(name):
    return models.train(name, load_datasets()[0])


st.title("Predictive Maintenance Dashboard")
st.markdown(f"Engines the models have never seen. An alarm means a failure within {config.FAILURE_THRESHOLD} cycles.")

model = train_model(st.sidebar.selectbox("Model", list(models.MODELS)))
test = load_datasets()[2]
probability = models.failure_probability(model, test)
test = test[["unit_number", "time_cycles", models.TARGET]].join(load_sensors()[config.SENSOR_COLUMNS])
test["Probability"] = probability

st.header("Model performance")
scores = models.score(test[models.TARGET], test["Probability"])
for column, (name, value) in zip(st.columns(len(scores)), scores.items()):
    column.metric(name, f"{value:.3f}")

st.header("Alarms")
alarms = test[test["Probability"] >= 0.5].sort_values("Probability", ascending=False)
st.write(f"{len(alarms)} cycles with an alarm, in {alarms['unit_number'].nunique()} engines.")
st.dataframe(
    alarms[["unit_number", "time_cycles", "Probability", models.TARGET]].rename(
        columns={"unit_number": "Engine", "time_cycles": "Cycle", models.TARGET: "Really close to failure"}
    ),
    hide_index=True,
)

st.header("One engine")
number = st.selectbox("Engine", alarms["unit_number"].unique() if len(alarms) else test["unit_number"].unique())
engine = test[test["unit_number"] == number]
danger = engine[engine[models.TARGET] == 1]["time_cycles"]
for column, title in (("Probability", "Probability of a failure"),
                      (st.selectbox("Sensor", config.SENSOR_COLUMNS), "Sensor")):
    figure = px.line(engine, x="time_cycles", y=column, title=f"{title}, engine {number}")
    if len(danger):
        figure.add_vrect(x0=danger.min(), x1=danger.max(), fillcolor="red", opacity=0.2, line_width=0,
                         annotation_text="Close to failure", annotation_position="top left")
    st.plotly_chart(figure)
