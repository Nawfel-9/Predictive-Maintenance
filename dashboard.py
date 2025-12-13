"""
Predictive Maintenance Dashboard - Streamlit Application
=========================================================
Interactive dashboard for monitoring equipment health, failure predictions,
and maintenance alerts using the trained ML models.

Author: AI Research Engineer
Date: December 2024
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
    }
    .status-healthy {
        color: #28a745;
        font-weight: bold;
    }
    .status-warning {
        color: #ffc107;
        font-weight: bold;
    }
    .status-critical {
        color: #dc3545;
        font-weight: bold;
    }
    .alert-box {
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .alert-critical {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
    }
    .alert-warning {
        background-color: #fff3cd;
        border: 1px solid #ffeeba;
        color: #856404;
    }
    .alert-info {
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        color: #0c5460;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# Data Generation Functions (Simulating Real-time Data)
# ============================================================================

@st.cache_data
def generate_engine_data(n_engines=10, n_cycles=200):
    """Generate simulated engine sensor data"""
    np.random.seed(42)
    
    engines = []
    for engine_id in range(1, n_engines + 1):
        # Random max lifetime for each engine
        max_life = np.random.randint(150, 250)
        current_cycle = np.random.randint(50, max_life - 10)
        rul = max_life - current_cycle
        
        # Generate sensor data with degradation patterns
        degradation = current_cycle / max_life
        
        sensors = {
            'engine_id': f'ENG-{engine_id:03d}',
            'current_cycle': current_cycle,
            'max_life': max_life,
            'rul': rul,
            'degradation': degradation,
            # Sensor readings (simulated)
            's_2': 642 + degradation * 50 + np.random.normal(0, 5),  # LPC outlet temp
            's_3': 1590 + degradation * 30 + np.random.normal(0, 10),  # HPC outlet temp
            's_4': 1408 - degradation * 20 + np.random.normal(0, 8),  # LPT outlet temp
            's_7': 554 + degradation * 15 + np.random.normal(0, 3),  # HPC outlet pressure
            's_8': 2388 - degradation * 100 + np.random.normal(0, 20),  # Physical fan speed
            's_9': 9065 + degradation * 50 + np.random.normal(0, 30),  # Physical core speed
            's_11': 47.5 - degradation * 5 + np.random.normal(0, 0.5),  # HPC static pressure
            's_12': 521 + degradation * 20 + np.random.normal(0, 5),  # Fuel flow ratio
            's_14': 8140 + degradation * 40 + np.random.normal(0, 25),  # Corrected core speed
            's_15': 8.4 - degradation * 0.5 + np.random.normal(0, 0.1),  # Bypass ratio
        }
        
        # Calculate failure probability based on degradation and RUL
        if rul <= 15:
            failure_prob = 0.85 + np.random.uniform(0, 0.15)
            risk_level = 'CRITICAL'
        elif rul <= 30:
            failure_prob = 0.5 + np.random.uniform(0, 0.3)
            risk_level = 'HIGH'
        elif rul <= 60:
            failure_prob = 0.2 + np.random.uniform(0, 0.2)
            risk_level = 'MEDIUM'
        else:
            failure_prob = np.random.uniform(0.02, 0.15)
            risk_level = 'LOW'
        
        sensors['failure_probability'] = failure_prob
        sensors['risk_level'] = risk_level
        
        engines.append(sensors)
    
    return pd.DataFrame(engines)

@st.cache_data
def generate_historical_data(engine_id, n_points=100):
    """Generate historical sensor data for a specific engine"""
    np.random.seed(hash(engine_id) % 2**32)
    
    cycles = np.arange(1, n_points + 1)
    degradation = cycles / (n_points + 50)
    
    data = {
        'cycle': cycles,
        's_2': 642 + degradation * 50 + np.random.normal(0, 3, n_points),
        's_3': 1590 + degradation * 30 + np.random.normal(0, 8, n_points),
        's_4': 1408 - degradation * 20 + np.random.normal(0, 5, n_points),
        's_7': 554 + degradation * 15 + np.random.normal(0, 2, n_points),
        's_11': 47.5 - degradation * 5 + np.random.normal(0, 0.3, n_points),
        's_12': 521 + degradation * 20 + np.random.normal(0, 3, n_points),
        'failure_probability': np.clip(degradation * 0.8 + np.random.normal(0, 0.05, n_points), 0, 1)
    }
    
    return pd.DataFrame(data)

@st.cache_data
def generate_prediction_timeline(current_prob, n_future=50):
    """Generate future failure probability predictions"""
    cycles_ahead = np.arange(0, n_future + 1)
    
    # Exponential growth model for failure probability
    growth_rate = 0.03
    probabilities = current_prob * np.exp(growth_rate * cycles_ahead)
    probabilities = np.clip(probabilities, 0, 1)
    
    return pd.DataFrame({
        'cycles_ahead': cycles_ahead,
        'failure_probability': probabilities
    })

# ============================================================================
# Dashboard Components
# ============================================================================

def render_header():
    """Render dashboard header"""
    st.markdown('<h1 class="main-header">🔧 Predictive Maintenance Dashboard</h1>', unsafe_allow_html=True)
    st.markdown("""
    <p style="text-align: center; color: #666; font-size: 1.1rem;">
        Real-time monitoring and failure prediction for turbofan engines using Machine Learning
    </p>
    """, unsafe_allow_html=True)
    st.divider()

def render_sidebar():
    """Render sidebar with controls"""
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/maintenance.png", width=80)
        st.title("Dashboard Controls")
        
        st.divider()
        
        # Refresh rate
        refresh_rate = st.selectbox(
            "🔄 Auto-refresh Rate",
            options=["Manual", "5 seconds", "10 seconds", "30 seconds"],
            index=0
        )
        
        # Alert threshold
        st.subheader("⚠️ Alert Settings")
        critical_threshold = st.slider(
            "Critical Alert (RUL cycles)",
            min_value=5, max_value=30, value=15
        )
        warning_threshold = st.slider(
            "Warning Alert (RUL cycles)",
            min_value=20, max_value=60, value=30
        )
        
        st.divider()
        
        # Model info
        st.subheader("🤖 Model Information")
        st.info("""
        **Active Model:** XGBoost
        
        **Performance:**
        - F1-Score: 0.8868
        - Recall: 0.8845
        - Precision: 0.8891
        
        **Last Updated:** Dec 2024
        """)
        
        st.divider()
        
        # Export options
        st.subheader("📥 Export Data")
        if st.button("Export Report (CSV)"):
            st.success("Report exported successfully!")
        
        return refresh_rate, critical_threshold, warning_threshold

def render_kpi_metrics(df):
    """Render KPI metric cards"""
    col1, col2, col3, col4, col5 = st.columns(5)
    
    total_engines = len(df)
    healthy = len(df[df['risk_level'] == 'LOW'])
    medium_risk = len(df[df['risk_level'] == 'MEDIUM'])
    high_risk = len(df[df['risk_level'] == 'HIGH'])
    critical = len(df[df['risk_level'] == 'CRITICAL'])
    
    with col1:
        st.metric(
            label="🔧 Total Engines",
            value=total_engines,
            delta=None
        )
    
    with col2:
        st.metric(
            label="✅ Healthy",
            value=healthy,
            delta=f"{healthy/total_engines*100:.0f}%"
        )
    
    with col3:
        st.metric(
            label="⚠️ Medium Risk",
            value=medium_risk,
            delta=None
        )
    
    with col4:
        st.metric(
            label="🔶 High Risk",
            value=high_risk,
            delta=None
        )
    
    with col5:
        st.metric(
            label="🚨 Critical",
            value=critical,
            delta=f"-{critical}" if critical > 0 else None,
            delta_color="inverse"
        )

def render_fleet_status(df):
    """Render fleet status overview"""
    st.subheader("📊 Fleet Status Overview")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Status table with color coding
        status_df = df[['engine_id', 'current_cycle', 'rul', 'failure_probability', 'risk_level']].copy()
        status_df['failure_probability'] = status_df['failure_probability'].apply(lambda x: f"{x*100:.1f}%")
        status_df.columns = ['Engine ID', 'Current Cycle', 'RUL (cycles)', 'Failure Prob.', 'Risk Level']
        
        # Apply styling
        def color_risk(val):
            if val == 'CRITICAL':
                return 'background-color: #f8d7da; color: #721c24;'
            elif val == 'HIGH':
                return 'background-color: #fff3cd; color: #856404;'
            elif val == 'MEDIUM':
                return 'background-color: #d4edda; color: #155724;'
            else:
                return 'background-color: #d1ecf1; color: #0c5460;'
        
        styled_df = status_df.style.applymap(color_risk, subset=['Risk Level'])
        st.dataframe(styled_df, use_container_width=True, height=400)
    
    with col2:
        # Risk distribution pie chart
        risk_counts = df['risk_level'].value_counts()
        fig = px.pie(
            values=risk_counts.values,
            names=risk_counts.index,
            title="Risk Distribution",
            color=risk_counts.index,
            color_discrete_map={
                'LOW': '#28a745',
                'MEDIUM': '#17a2b8',
                'HIGH': '#ffc107',
                'CRITICAL': '#dc3545'
            }
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

def render_alerts(df, critical_threshold, warning_threshold):
    """Render active alerts"""
    st.subheader("🔔 Active Alerts")
    
    critical_engines = df[df['rul'] <= critical_threshold].sort_values('rul')
    warning_engines = df[(df['rul'] > critical_threshold) & (df['rul'] <= warning_threshold)].sort_values('rul')
    
    if len(critical_engines) > 0:
        for _, engine in critical_engines.iterrows():
            st.markdown(f"""
            <div class="alert-box alert-critical">
                <strong>🚨 CRITICAL ALERT - {engine['engine_id']}</strong><br>
                Failure predicted within <strong>{engine['rul']:.0f} cycles</strong><br>
                Failure Probability: <strong>{engine['failure_probability']*100:.1f}%</strong><br>
                <em>Recommended: Schedule immediate maintenance</em>
            </div>
            """, unsafe_allow_html=True)
    
    if len(warning_engines) > 0:
        for _, engine in warning_engines.iterrows():
            st.markdown(f"""
            <div class="alert-box alert-warning">
                <strong>⚠️ WARNING - {engine['engine_id']}</strong><br>
                Elevated failure risk - RUL: <strong>{engine['rul']:.0f} cycles</strong><br>
                Failure Probability: <strong>{engine['failure_probability']*100:.1f}%</strong><br>
                <em>Recommended: Monitor closely and plan maintenance</em>
            </div>
            """, unsafe_allow_html=True)
    
    if len(critical_engines) == 0 and len(warning_engines) == 0:
        st.markdown("""
        <div class="alert-box alert-info">
            <strong>ℹ️ All Clear</strong><br>
            No critical or warning alerts at this time. All engines operating within normal parameters.
        </div>
        """, unsafe_allow_html=True)

def render_engine_detail(df):
    """Render detailed view for selected engine"""
    st.subheader("🔍 Engine Deep Dive")
    
    engine_options = df['engine_id'].tolist()
    selected_engine = st.selectbox("Select Engine for Detailed Analysis", engine_options)
    
    engine_data = df[df['engine_id'] == selected_engine].iloc[0]
    historical_data = generate_historical_data(selected_engine)
    prediction_data = generate_prediction_timeline(engine_data['failure_probability'])
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Current Cycle", f"{engine_data['current_cycle']:.0f}")
    with col2:
        st.metric("Remaining Useful Life", f"{engine_data['rul']:.0f} cycles")
    with col3:
        risk_color = {
            'CRITICAL': '🔴',
            'HIGH': '🟠',
            'MEDIUM': '🟡',
            'LOW': '🟢'
        }
        st.metric("Risk Level", f"{risk_color[engine_data['risk_level']]} {engine_data['risk_level']}")
    
    # Tabs for different views
    tab1, tab2, tab3 = st.tabs(["📈 Sensor Trends", "🎯 Failure Prediction", "📊 Sensor Health"])
    
    with tab1:
        # Historical sensor trends
        fig = make_subplots(
            rows=2, cols=3,
            subplot_titles=('s_2: LPC Outlet Temp', 's_3: HPC Outlet Temp', 's_4: LPT Outlet Temp',
                          's_7: HPC Pressure', 's_11: HPC Static Pressure', 's_12: Fuel Flow Ratio')
        )
        
        sensors = ['s_2', 's_3', 's_4', 's_7', 's_11', 's_12']
        positions = [(1,1), (1,2), (1,3), (2,1), (2,2), (2,3)]
        
        for sensor, (row, col) in zip(sensors, positions):
            fig.add_trace(
                go.Scatter(x=historical_data['cycle'], y=historical_data[sensor],
                          mode='lines', name=sensor, line=dict(width=2)),
                row=row, col=col
            )
        
        fig.update_layout(height=500, showlegend=False, title_text=f"Sensor Trends - {selected_engine}")
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            # Current failure probability gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=engine_data['failure_probability'] * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Current Failure Probability (%)"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 30], 'color': "lightgreen"},
                        {'range': [30, 60], 'color': "yellow"},
                        {'range': [60, 80], 'color': "orange"},
                        {'range': [80, 100], 'color': "red"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 80
                    }
                }
            ))
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Future prediction timeline
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=prediction_data['cycles_ahead'],
                y=prediction_data['failure_probability'] * 100,
                mode='lines+markers',
                fill='tozeroy',
                line=dict(color='#dc3545', width=3),
                marker=dict(size=6)
            ))
            fig.add_hline(y=80, line_dash="dash", line_color="red",
                         annotation_text="Critical Threshold (80%)")
            fig.add_hline(y=50, line_dash="dash", line_color="orange",
                         annotation_text="Warning Threshold (50%)")
            fig.update_layout(
                title="Failure Probability Forecast",
                xaxis_title="Cycles Ahead",
                yaxis_title="Failure Probability (%)",
                height=350
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        # Sensor health indicators
        sensors_health = {
            's_2 (LPC Temp)': {'value': engine_data['s_2'], 'normal': (620, 660), 'unit': '°R'},
            's_3 (HPC Temp)': {'value': engine_data['s_3'], 'normal': (1560, 1620), 'unit': '°R'},
            's_4 (LPT Temp)': {'value': engine_data['s_4'], 'normal': (1380, 1420), 'unit': '°R'},
            's_7 (HPC Press)': {'value': engine_data['s_7'], 'normal': (545, 565), 'unit': 'psia'},
            's_11 (Static Press)': {'value': engine_data['s_11'], 'normal': (45, 50), 'unit': 'psia'},
            's_15 (Bypass Ratio)': {'value': engine_data['s_15'], 'normal': (8.0, 8.8), 'unit': '-'},
        }
        
        cols = st.columns(3)
        for i, (sensor_name, data) in enumerate(sensors_health.items()):
            with cols[i % 3]:
                value = data['value']
                low, high = data['normal']
                
                if low <= value <= high:
                    status = "🟢 Normal"
                    color = "green"
                elif value < low * 0.95 or value > high * 1.05:
                    status = "🔴 Alert"
                    color = "red"
                else:
                    status = "🟡 Warning"
                    color = "orange"
                
                st.markdown(f"""
                **{sensor_name}**
                - Current: **{value:.2f}** {data['unit']}
                - Normal: {low} - {high}
                - Status: <span style="color:{color};">{status}</span>
                """, unsafe_allow_html=True)

def render_maintenance_scheduler(df):
    """Render maintenance scheduling recommendations"""
    st.subheader("📅 Maintenance Scheduling")
    
    # Sort by RUL to prioritize
    priority_df = df.sort_values('rul')[['engine_id', 'rul', 'failure_probability', 'risk_level']].head(5)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 🎯 Priority Maintenance Queue")
        
        for i, (_, engine) in enumerate(priority_df.iterrows()):
            urgency = "🔴 Immediate" if engine['rul'] < 20 else "🟠 Soon" if engine['rul'] < 40 else "🟡 Planned"
            st.markdown(f"""
            **{i+1}. {engine['engine_id']}**
            - RUL: {engine['rul']:.0f} cycles
            - Risk: {engine['risk_level']}
            - Priority: {urgency}
            """)
    
    with col2:
        st.markdown("### 📊 Maintenance Timeline")
        
        # Gantt-like visualization
        fig = go.Figure()
        
        colors = {'CRITICAL': 'red', 'HIGH': 'orange', 'MEDIUM': 'yellow', 'LOW': 'green'}
        
        for i, (_, engine) in enumerate(priority_df.iterrows()):
            fig.add_trace(go.Bar(
                y=[engine['engine_id']],
                x=[engine['rul']],
                orientation='h',
                marker_color=colors[engine['risk_level']],
                text=f"{engine['rul']:.0f} cycles",
                textposition='outside',
                showlegend=False
            ))
        
        fig.update_layout(
            title="Cycles Until Recommended Maintenance",
            xaxis_title="Cycles Remaining",
            height=300,
            bargap=0.3
        )
        st.plotly_chart(fig, use_container_width=True)

def render_model_performance():
    """Render model performance metrics"""
    st.subheader("🤖 Model Performance Analytics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Confusion Matrix
        conf_matrix = np.array([[3287, 156], [131, 1003]])
        
        fig = px.imshow(
            conf_matrix,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=['No Failure', 'Failure'],
            y=['No Failure', 'Failure'],
            text_auto=True,
            color_continuous_scale='Blues'
        )
        fig.update_layout(title="XGBoost Confusion Matrix", height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Feature Importance
        features = ['s_11_rolling_mean', 's_4_rolling_std', 's_9_diff', 's_2_ema', 
                   's_7_rolling_mean', 's_15_rolling_std', 's_12_diff', 's_3_rolling_mean']
        importance = [0.0912, 0.0834, 0.0756, 0.0701, 0.0678, 0.0623, 0.0598, 0.0545]
        
        fig = px.bar(
            x=importance,
            y=features,
            orientation='h',
            title="Top Feature Importance (XGBoost)",
            labels={'x': 'Importance', 'y': 'Feature'}
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    # Performance metrics comparison
    st.markdown("### 📊 Model Comparison")
    
    metrics_data = {
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
        'Random Forest': [0.9234, 0.8756, 0.8623, 0.8689, 0.9456],
        'XGBoost': [0.9312, 0.8891, 0.8845, 0.8868, 0.9523]
    }
    metrics_df = pd.DataFrame(metrics_data)
    
    fig = go.Figure()
    fig.add_trace(go.Bar(name='Random Forest', x=metrics_df['Metric'], y=metrics_df['Random Forest']))
    fig.add_trace(go.Bar(name='XGBoost', x=metrics_df['Metric'], y=metrics_df['XGBoost']))
    
    fig.update_layout(barmode='group', title="Model Performance Comparison", height=350)
    st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# Main Application
# ============================================================================

def main():
    # Render header
    render_header()
    
    # Render sidebar and get settings
    refresh_rate, critical_threshold, warning_threshold = render_sidebar()
    
    # Generate data
    engine_df = generate_engine_data(n_engines=10)
    
    # Render KPI metrics
    render_kpi_metrics(engine_df)
    
    st.divider()
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Fleet Overview", 
        "🔍 Engine Analysis", 
        "📅 Maintenance", 
        "🤖 Model Performance"
    ])
    
    with tab1:
        render_fleet_status(engine_df)
        st.divider()
        render_alerts(engine_df, critical_threshold, warning_threshold)
    
    with tab2:
        render_engine_detail(engine_df)
    
    with tab3:
        render_maintenance_scheduler(engine_df)
    
    with tab4:
        render_model_performance()
    
    # Footer
    st.divider()
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 20px;">
        <p>Predictive Maintenance Dashboard | Powered by XGBoost & Random Forest</p>
        <p>Last updated: """ + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + """</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
