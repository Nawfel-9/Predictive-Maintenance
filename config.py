"""
Configuration settings for Predictive Maintenance System
"""
import numpy as np
import os

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Create results directory if not exists
os.makedirs('results', exist_ok=True)
os.makedirs('models', exist_ok=True)

# Define column names for C-MAPSS dataset
# The dataset contains: unit number, time cycles, 3 operational settings, 21 sensor measurements
INDEX_COLUMNS = ['unit_number', 'time_cycles']
SETTING_COLUMNS = ['setting_1', 'setting_2', 'setting_3']
SENSOR_COLUMNS = [f's_{i}' for i in range(1, 22)]
ALL_COLUMNS = INDEX_COLUMNS + SETTING_COLUMNS + SENSOR_COLUMNS

# Local path for NASA C-MAPSS dataset
DATA_PATH = os.path.join('data', 'CMAPSSData')
DATA_DOWNLOAD_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"

# Prediction settings
FAILURE_THRESHOLD = 30  # Predict failure within 30 cycles
