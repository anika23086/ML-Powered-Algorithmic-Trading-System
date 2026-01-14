# data_exploration.py
from numin import NuminAPI
import pandas as pd
import numpy as np
from config import API_KEY
import io
import zipfile

# Initialize API
numin_client = NuminAPI(api_key=API_KEY)

def load_data_from_bytesio(data_raw):
    """
    Try to load data from BytesIO, handling ZIP files
    """
    if not isinstance(data_raw, io.BytesIO):
        return data_raw
    
    data_raw.seek(0)  # Reset to beginning
    
    # Check if it's a ZIP file (starts with PK)
    first_bytes = data_raw.read(2)
    data_raw.seek(0)
    
    if first_bytes == b'PK':
        print("✓ Detected ZIP file, extracting...")
        with zipfile.ZipFile(data_raw, 'r') as zip_ref:
            # List files in the zip
            file_list = zip_ref.namelist()
            print(f"  Files in ZIP: {file_list}")
            
            # Read the first CSV file (usually there's only one)
            csv_file = [f for f in file_list if f.endswith('.csv')][0]
            print(f"  Reading: {csv_file}")
            
            with zip_ref.open(csv_file) as csv_data:
                data = pd.read_csv(csv_data)
                return data
    
    # Try other formats
    try:
        data_raw.seek(0)
        data = pd.read_csv(data_raw)
        print("✓ Loaded as CSV")
        return data
    except:
        pass
    
    try:
        data_raw.seek(0)
        data = pd.read_pickle(data_raw)
        print("✓ Loaded as Pickle")
        return data
    except:
        pass
    
    print(f"Could not parse data. Type: {type(data_raw)}")
    return None

def fetch_and_inspect_data():
    """
    Fetch training, validation, and current round data from NUMIN
    and display their structure
    """
    print("=" * 60)
    print("FETCHING DATA FROM NUMIN API")
    print("=" * 60)
    
    # Fetch training data
    print("\n1. Fetching training data...")
    training_data_raw = numin_client.get_data(data_type='training')
    training_data = load_data_from_bytesio(training_data_raw)
    
    if training_data is None:
        print("Failed to load training data!")
        return None, None
    
    print(f"\nTraining data shape: {training_data.shape}")
    print("\nTraining data columns:")
    print(training_data.columns.tolist())
    print("\nFirst few rows:")
    print(training_data.head(10))
    print("\nData types:")
    print(training_data.dtypes)
    print("\nBasic statistics:")
    print(training_data.describe())
    
    # Fetch validation data
    print("\n" + "=" * 60)
    print("2. Fetching validation data...")
    validation_data_raw = numin_client.get_data(data_type='validation')
    validation_data = load_data_from_bytesio(validation_data_raw)
    
    if validation_data is None:
        print("Failed to load validation data!")
        return training_data, None
        
    print(f"\nValidation data shape: {validation_data.shape}")
    print(validation_data.head(10))
    
    # Fetch current round data (if available)
    print("\n" + "=" * 60)
    print("3. Fetching current round data...")
    try:
        round_data_raw = numin_client.get_data(data_type='round')
        round_data = load_data_from_bytesio(round_data_raw)
        
        if round_data is not None:
            print(f"\nRound data shape: {round_data.shape}")
            print(round_data.head(10))
    except Exception as e:
        print(f"Could not fetch round data: {e}")
        round_data = None
    
    # Check for missing values
    print("\n" + "=" * 60)
    print("4. Checking for missing values...")
    print("\nTraining data missing values:")
    missing = training_data.isnull().sum()
    print(missing[missing > 0])
    
    # Save data locally for faster access
    print("\n" + "=" * 60)
    print("5. Saving data locally...")
    training_data.to_csv('data/training_data.csv', index=False)
    validation_data.to_csv('data/validation_data.csv', index=False)
    if round_data is not None:
        round_data.to_csv('data/round_data.csv', index=False)
    print("Data saved successfully!")
    
    return training_data, validation_data

if __name__ == "__main__":
    # Create data directory if it doesn't exist
    import os
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # Run data exploration
    training_data, validation_data = fetch_and_inspect_data()