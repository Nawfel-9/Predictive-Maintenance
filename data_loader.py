"""
Data loading module
"""
import pandas as pd
import os
import urllib.request
import zipfile
import io
import config

def download_dataset():
    """Download and extract the NASA C-MAPSS dataset if not found"""
    if os.path.exists(config.DATA_PATH):
        # Check if essential files exist
        required_files = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]
        if all(os.path.exists(os.path.join(config.DATA_PATH, f)) for f in required_files):
            print(f"Dataset already exists at {config.DATA_PATH}")
            return

    print(f"Dataset not found at {config.DATA_PATH}")
    print(f"Downloading from {config.DATA_DOWNLOAD_URL}...")
    
    try:
        # Create data directory if it doesn't exist
        os.makedirs('data', exist_ok=True)
        
        # Download the file
        with urllib.request.urlopen(config.DATA_DOWNLOAD_URL) as response:
            zip_content = response.read()
            
        print("Extracting dataset...")
        with zipfile.ZipFile(io.BytesIO(zip_content)) as z:
            z.extractall('data')
            
        print(f"✓ Dataset downloaded and extracted to {config.DATA_PATH}")
        
    except Exception as e:
        print(f"Error downloading/extracting dataset: {e}")
        raise

def load_data():
    """Load NASA C-MAPSS FD001 Dataset from local files"""
    # Ensure data exists
    download_dataset()

    print("\nLoading NASA C-MAPSS FD001 Dataset...")
    
    train_path = os.path.join(config.DATA_PATH, "train_FD001.txt")
    test_path = os.path.join(config.DATA_PATH, "test_FD001.txt")
    rul_path = os.path.join(config.DATA_PATH, "RUL_FD001.txt")
    
    # Check if files exist
    if not all(os.path.exists(p) for p in [train_path, test_path, rul_path]):
        raise FileNotFoundError(
            f"Dataset files not found in {config.DATA_PATH}. "
            "Please ensure train_FD001.txt, test_FD001.txt, and RUL_FD001.txt are present."
        )

    try:
        train_df = pd.read_csv(train_path, sep=r'\s+', header=None, names=config.ALL_COLUMNS)
        test_df = pd.read_csv(test_path, sep=r'\s+', header=None, names=config.ALL_COLUMNS)
        rul_df = pd.read_csv(rul_path, sep=r'\s+', header=None, names=['RUL'])
        print(f"✓ Dataset loaded successfully from {config.DATA_PATH}")
        return train_df, test_df, rul_df
    except Exception as e:
        print(f"Error loading data: {e}")
        raise

def print_data_stats(train_df, test_df):
    """Display basic information about the dataset"""
    print(f"\n{'─' * 60}")
    print("DATASET STATISTICS")
    print(f"{'─' * 60}")
    print(f"Training samples: {len(train_df):,}")
    print(f"Test samples: {len(test_df):,}")
    print(f"Number of training engines: {train_df['unit_number'].nunique()}")
    print(f"Number of test engines: {test_df['unit_number'].nunique()}")
    print(f"Number of features: {len(config.SENSOR_COLUMNS) + len(config.SETTING_COLUMNS)}")
    print(f"Sensor measurements: {len(config.SENSOR_COLUMNS)}")
    print(f"Operational settings: {len(config.SETTING_COLUMNS)}")

    print("\n\nTraining Data Sample (first 5 rows):")
    print(train_df.head())

    print("\n\nDataset Info:")
    print(f"Memory usage: {train_df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
