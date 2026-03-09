import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score
import numpy as np
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import random

def prepare_higgs_data(csv_path, batch_size=64, test_size=0.2):
    print("Loading data...")
    df = pd.read_csv(csv_path)
    
    X_raw = df.iloc[:, 1:].values
    y_raw = df.iloc[:, 0].values

    print("Applying Feature Engineering...")
    skewed_indices = [0, 3, 5, 9, 13, 17, 21, 22, 23, 24, 25, 26, 27] 
    X_raw[:, skewed_indices] = np.log1p(np.maximum(X_raw[:, skewed_indices], 0))

    phi_indices = [2, 4, 7, 11, 15, 19]
    sin_features = np.sin(X_raw[:, phi_indices])
    cos_features = np.cos(X_raw[:, phi_indices])
    
    X_raw = np.delete(X_raw, phi_indices, axis=1)
    X_engineered = np.concatenate([X_raw, sin_features, cos_features], axis=1)

    print("Splitting data...")
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_engineered, y_raw, test_size=test_size, random_state=42, stratify=y_raw
    )
    
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Moving data to {device}...")
    
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(device)
    
    X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(device)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1).to(device)
    
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print("Data processing complete!")
    return train_loader, val_loader

class ModernHiggsBosonDetector(nn.Module):
    def __init__(self, dropout_rate=0.5):
        super(ModernHiggsBosonDetector, self).__init__()
        
        self.layer1 = nn.Sequential(nn.Linear(34, 300), nn.BatchNorm1d(300), nn.ReLU(), nn.Dropout(dropout_rate))
        self.layer2 = nn.Sequential(nn.Linear(300, 300), nn.BatchNorm1d(300), nn.ReLU(), nn.Dropout(dropout_rate))
        self.layer3 = nn.Sequential(nn.Linear(300, 300), nn.BatchNorm1d(300), nn.ReLU(), nn.Dropout(dropout_rate))
        self.layer4 = nn.Sequential(nn.Linear(300, 300), nn.BatchNorm1d(300), nn.ReLU(), nn.Dropout(dropout_rate))
        self.layer5 = nn.Sequential(nn.Linear(300, 300), nn.BatchNorm1d(300), nn.ReLU(), nn.Dropout(dropout_rate))
        self.output = nn.Linear(300, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.output(x)
        return x

def train_higgs_model(train_loader, val_loader, model, device, save_path, num_epochs=50, patience=5):
    criterion = nn.BCEWithLogitsLoss()
    
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    best_val_auc = 0.0
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        model.train() 
        running_train_loss = 0.0
        
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            scheduler.step()
            
            running_train_loss += loss.item()
            
        avg_train_loss = running_train_loss / len(train_loader)

        model.eval() 
        running_val_loss = 0.0
        all_true_labels = []
        all_pred_probs = []

        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                running_val_loss += loss.item()

                probs = torch.sigmoid(outputs)
                all_true_labels.extend(labels.cpu().numpy())
                all_pred_probs.extend(probs.cpu().numpy())

        avg_val_loss = running_val_loss / len(val_loader)
        val_auc = roc_auc_score(all_true_labels, all_pred_probs)

        print(f"Epoch {epoch + 1:02d}/{num_epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val AUC: {val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            epochs_no_improve = 0
            torch.save(model.state_dict(), save_path)
            print("  -> New best model saved!")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\nEarly stopping triggered! The model hasn't improved in {patience} epochs.")
                break

    print(f"Training Complete. Best Validation AUC: {best_val_auc:.4f}")

def train_ensemble(train_loader, val_loader, device, num_models=5):
    print(f"Starting Ensemble Training for {num_models} models on {device}...")
    saved_model_paths = []
    
    for i in range(num_models):
        print(f"\n" + "="*40)
        print(f"      TRAINING ENSEMBLE MODEL {i+1}/{num_models}")
        print("="*40)
        
        seed = 42 + i
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        
        model = ModernHiggsBosonDetector(dropout_rate=0.5).to(device)
        save_path = f"ensemble_higgs_model_{i+1}.pth"
        saved_model_paths.append(save_path)
        
        train_higgs_model(
            train_loader, 
            val_loader, 
            model, 
            device, 
            save_path=save_path,
            num_epochs=50, 
            patience=5
        )
        
    print("\nEnsemble Training Complete! All models saved to disk.")
    return saved_model_paths

if __name__ == "__main__":
    train_loader, val_loader = prepare_higgs_data('higgs-boson-detection-2026/train.csv')
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Call the ensemble function
    saved_models = train_ensemble(train_loader, val_loader, device, num_models=5)