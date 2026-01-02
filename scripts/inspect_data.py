"""Inspect the downloaded dataset"""
import pandas as pd
from pathlib import Path

def inspect_dataset():
    """Load and inspect the Amazon dataset"""
    
    data_dir = Path("data/raw")
    csv_files = list(data_dir.glob("*.csv"))
    
    if not csv_files:
        print("No CSV files found. Run download_dataset.py first.")
        return
    
    # Load the main dataset (usually largest file)
    csv_file = max(csv_files, key=lambda f: f.stat().st_size)
    print(f"Loading {csv_file.name}...")
    
    # Read first 10K rows to check structure
    df = pd.read_csv(csv_file, nrows=10000)
    
    print("\n" + "="*60)
    print(f"Dataset Overview")
    print("="*60)
    print(f"Total rows (sample): {len(df):,}")
    print(f"Total columns: {len(df.columns)}")
    print(f"\nColumns: {list(df.columns)}")
    
    print("\n" + "="*60)
    print("Sample Product:")
    print("="*60)
    print(df.iloc[0].to_dict())
    
    print("\n" + "="*60)
    print("Data Types:")
    print("="*60)
    print(df.dtypes)
    
    print("\n" + "="*60)
    print("Missing Values:")
    print("="*60)
    print(df.isnull().sum())
    
    print("\n" + "="*60)
    print("Value Counts for Key Fields:")
    print("="*60)
    
    if 'category' in df.columns:
        print("\nTop 10 Categories:")
        print(df['category'].value_counts().head(10))
    
    # Now load full dataset to get actual count
    print("\n" + "="*60)
    print("Loading full dataset for exact count...")
    print("="*60)
    df_full = pd.read_csv(csv_file)
    print(f"✓ Total products in dataset: {len(df_full):,}")
    
    return df_full

if __name__ == "__main__":
    df = inspect_dataset()
