import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, classification_report

import config
import data_loader
import preprocessing
import models

st.set_page_config(page_title="Predictive Maintenance Dashboard", layout="wide")

st.title("Predictive Maintenance Dashboard")
st.markdown("Monitor engine health and visualize failure alerts based on sensor data.")

# --- Data Loading & Preprocessing ---
@st.cache_data
def load_and_preprocess_data():
    # Load Data
    train_df, test_df, rul_df = data_loader.load_data()
    
    train_part, val_part, test_part, feature_columns = preprocessing.prepare_datasets(train_df, test_df, rul_df)

    return train_part, test_part, test_df, feature_columns

with st.spinner("Loading and preprocessing data..."):
    train_part, test_part, test_raw, feature_columns = load_and_preprocess_data()

# --- Model Training ---
@st.cache_resource
def train_models(_df, _feature_cols):  # Leading underscores: Streamlit does not hash these
    X_train, y_train, engines = _df[_feature_cols], _df['failure_imminent'], _df['unit_number']
    rf_model = models.train_random_forest(X_train, y_train, engines)
    xgb_model = models.train_xgboost(X_train, y_train, engines)
    return rf_model, xgb_model

with st.spinner("Training models (this may take a moment)..."):
    rf_model, xgb_model = train_models(train_part, feature_columns)

# Results are shown on the official test engines, which the models never saw.
X_test, y_test = test_part[feature_columns], test_part['failure_imminent']

# --- Sidebar ---
st.sidebar.header("Settings")
model_choice = st.sidebar.selectbox("Select Model", ["Random Forest", "XGBoost"])

selected_model = rf_model if model_choice == "Random Forest" else xgb_model

# --- Predictions ---
predictions = selected_model.predict(X_test)
probabilities = selected_model.predict_proba(X_test)[:, 1]

# Create a results dataframe for visualization
results_df = X_test.copy()
results_df['Actual'] = y_test
results_df['Predicted'] = predictions
results_df['Probability'] = probabilities
results_df['Unit'] = test_part['unit_number']
results_df['Time_Cycle'] = test_part['time_cycles']

# --- Metrics Section ---
st.header("Model Performance")
col1, col2, col3, col4 = st.columns(4)
acc = (results_df['Actual'] == results_df['Predicted']).mean()
precision = len(results_df[(results_df['Predicted'] == 1) & (results_df['Actual'] == 1)]) / len(results_df[results_df['Predicted'] == 1]) if len(results_df[results_df['Predicted'] == 1]) > 0 else 0
recall = len(results_df[(results_df['Predicted'] == 1) & (results_df['Actual'] == 1)]) / len(results_df[results_df['Actual'] == 1]) if len(results_df[results_df['Actual'] == 1]) > 0 else 0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

col1.metric("Accuracy", f"{acc:.4f}")
col2.metric("Precision", f"{precision:.4f}")
col3.metric("Recall", f"{recall:.4f}")
col4.metric("F1 Score", f"{f1:.4f}")

# --- Alerts Section ---
st.header("Failure Alerts")
st.markdown("Instances where the model predicts imminent failure.")

# Filter for alerts
alerts = results_df[results_df['Predicted'] == 1].sort_values('Probability', ascending=False)

st.write(f"Total Alerts: {len(alerts)}")

if not alerts.empty:
    st.dataframe(alerts[['Unit', 'Time_Cycle', 'Probability', 'Actual']].style.format({'Probability': '{:.4f}'}))
    
    # Visualization of specific unit
    st.subheader("Unit Analysis")
    selected_unit = st.selectbox("Select Unit to Inspect", alerts['Unit'].unique())
    
    if selected_unit:
        unit_data = test_raw[test_raw['unit_number'] == selected_unit].copy()
        unit_data['failure_imminent'] = test_part.loc[unit_data.index, 'failure_imminent']
        
        # Plot sensor data
        st.write(f"Sensor Data for Unit {selected_unit}")
        sensor_to_plot = st.selectbox("Select Sensor", config.SENSOR_COLUMNS)
        
        fig = px.line(unit_data, x='time_cycles', y=sensor_to_plot, title=f'{sensor_to_plot} over time for Unit {selected_unit}')
        
        # Highlight the "Failure Imminent" zone
        failure_zone = unit_data[unit_data['failure_imminent'] == 1]
        if not failure_zone.empty:
            fig.add_vrect(x0=failure_zone['time_cycles'].min(), x1=failure_zone['time_cycles'].max(), 
                          annotation_text="Failure Imminent", annotation_position="top left",
                          fillcolor="red", opacity=0.25, line_width=0)
            
        st.plotly_chart(fig, use_container_width=True)

else:
    st.success("No failure alerts detected in the test set.")
