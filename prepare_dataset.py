import pandas as pd
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def prepare_higgs_data(csv_path, batch_size=64, test_size=0.2):
    print("Loading data...")
    # Read the dataset
    df = pd.read_csv(csv_path)
    
    # Extract features (cols 1-28) and labels (col 0)
    X_raw = df.iloc[:, 1:].values
    y_raw = df.iloc[:, 0].values

    print("Applying Feature Engineering...")
    
    # 1. Log Transform for right-skewed energy, momentum, and mass features
    # These are the 0-based indices for p_T, missing energy, and all the derived mass features
    skewed_indices = [0, 3, 5, 9, 13, 17, 21, 22, 23, 24, 25, 26, 27] 
    
    # Apply log(x + 1) to compress the massive energy spikes
    X_raw[:, skewed_indices] = np.log1p(np.maximum(X_raw[:, skewed_indices], 0))

    # 2. Cyclic Encoding for phi (azimuthal angles)
    # These are the 0-based indices for the 6 phi columns
    phi_indices = [2, 4, 7, 11, 15, 19]
    
    # Create empty arrays to hold our new sine and cosine features
    sin_features = np.sin(X_raw[:, phi_indices])
    cos_features = np.cos(X_raw[:, phi_indices])
    
    # 3. Rebuild the dataset
    # Delete the original phi columns from the dataset
    X_raw = np.delete(X_raw, phi_indices, axis=1)
    
    # Concatenate the remaining original features with the new cyclic features
    # Our feature count goes from 28 -> minus 6 -> plus 12 = 34 features total!
    X_engineered = np.concatenate([X_raw, sin_features, cos_features], axis=1)

    print(f"New feature matrix shape: {X_engineered.shape} (Expanded from 28 to 34 features)")

    print("Splitting data...")
    # Split the data, using stratify to maintain the 53/47 background-to-signal ratio
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_engineered, y_raw, test_size=test_size, random_state=42, stratify=y_raw
    )
    
    print("Scaling features...")
    # Scale the features
    scaler = StandardScaler()
    # Fit ONLY on the training data to prevent data leakage!
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Moving data to {device}...")
    
    # Convert to PyTorch Tensors
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(device)
    
    X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(device)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1).to(device)
    
    # Create highly optimized DataLoaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print("Data processing complete!")
    return train_loader, val_loader

if __name__ == "__main__":
    train_loader, val_loader = prepare_higgs_data('higgs-boson-detection-2026/train.csv')