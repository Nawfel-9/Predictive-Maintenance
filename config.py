"""Names of the columns of the NASA files, and settings of the prediction."""

RANDOM_STATE = 42
FAILURE_THRESHOLD = 30  # an engine is in danger when it has at most this many cycles left

DATA_FOLDER = "data"
DATA_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
RESULTS_FOLDER = "results"

INDEX_COLUMNS = ["unit_number", "time_cycles"]
SETTING_COLUMNS = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLUMNS = [f"s_{i}" for i in range(1, 22)]
ALL_COLUMNS = INDEX_COLUMNS + SETTING_COLUMNS + SENSOR_COLUMNS
