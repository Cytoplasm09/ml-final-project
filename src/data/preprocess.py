import os
import pandas as pd
from .load_data import load_dataset


def clean_dataset(df: pd.DataFrame):
    """
    Clean the raw churn data. Drops columns that are identifiers or leak the target.
    
    Returns: 
        The cleaned dataset without modifying the original.
    """
    
    df = df.copy()
    
    # replace "none" with 0 for consistency
    df['Support Calls'] = pd.to_numeric(df['Support Calls'].replace('none', 0))
    
    # Convert date columns to datetime format
    df['Last Due Date'] = pd.to_datetime(df['Last Due Date'], format="%m-%d")
    df['Last Payment Date'] = pd.to_datetime(df['Last Payment Date'], format="%m-%d")
    # Fill in missing Payment Delay values by subtracting Last Payment Date with Last Due Date
    # this matches the original Payment Delay in every row where it exists, so the whole column is recomputed
    df['Payment Delay'] = (df['Last Payment Date'] - df['Last Due Date']).dt.days
    
    df = df.fillna({'Tenure': 0})
    
    # drop columns that are not useful for ML or leak data
    # Customer Status lines up exactly with Churn in the training data, and CustomerID is just an identifier
    df = df.drop(columns=['Last Due Date', 'Last Payment Date', 'Customer Status', 'CustomerID'])

    return df

if __name__ == "__main__":
    # Load the raw dataset
    raw = load_dataset("data/raw/churn_train.csv")
    # Clean the dataset
    cleaned = clean_dataset(raw)
    # Ensure the processed directory exists
    os.makedirs("data/processed", exist_ok=True)
    # Save the cleaned data
    processed_path = "data/processed/churn_clean.csv"
    cleaned.to_csv(processed_path, index=False)
    print(f"Cleaned data saved to {processed_path}")
