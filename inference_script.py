import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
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


def generate_ensemble_submission(train_path, test_path, num_models=5, output_path="submission.csv"):
    print("Re-fitting the Scaler on Training Data...")
    train_df = pd.read_csv(train_path)
    X_train_raw = train_df.iloc[:, 1:].values
    
    # Feature Engineering (Training)
    skewed_indices = [0, 3, 5, 9, 13, 17, 21, 22, 23, 24, 25, 26, 27]
    X_train_raw[:, skewed_indices] = np.log1p(np.maximum(X_train_raw[:, skewed_indices], 0))
    
    phi_indices = [2, 4, 7, 11, 15, 19]
    sin_train = np.sin(X_train_raw[:, phi_indices])
    cos_train = np.cos(X_train_raw[:, phi_indices])
    X_train_raw = np.delete(X_train_raw, phi_indices, axis=1)
    X_train_engineered = np.concatenate([X_train_raw, sin_train, cos_train], axis=1)
    
    # Fit scaler
    scaler = StandardScaler()
    scaler.fit(X_train_engineered)

    print("2. Processing the Test Data...")
    test_df = pd.read_csv(test_path)
    X_test_raw = test_df.values # No label column to drop in Kaggle test sets
    
    # Feature Engineering (Test)
    X_test_raw[:, skewed_indices] = np.log1p(np.maximum(X_test_raw[:, skewed_indices], 0))
    
    sin_test = np.sin(X_test_raw[:, phi_indices])
    cos_test = np.cos(X_test_raw[:, phi_indices])
    X_test_raw = np.delete(X_test_raw, phi_indices, axis=1)
    X_test_engineered = np.concatenate([X_test_raw, sin_test, cos_test], axis=1)
    
    X_test_scaled = scaler.transform(X_test_engineered)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
    
    # Array to hold the sum of all probabilities
    accumulated_probs = np.zeros(len(X_test_tensor))

    print(f"Generating predictions across {num_models} models...")
    with torch.no_grad():
        for i in range(num_models):
            model_path = f"ensemble_higgs_model_{i+1}.pth"
            print(f"   -> Loading {model_path}...")
            
            # Initialize model and load weights
            model = ModernHiggsBosonDetector(dropout_rate=0.5).to(device)
            model.load_state_dict(torch.load(model_path))
            model.eval() # Turn OFF dropout
            
            # Predict
            logits = model(X_test_tensor)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            
            # Add to running total
            accumulated_probs += probs
            
    # Calculate the final average probability
    final_ensemble_probs = accumulated_probs / num_models

    print("Saving Kaggle Submission File...")
    
    submission_df = pd.DataFrame({
        'Id': np.arange(0, len(final_ensemble_probs)), # Starts at 0
        'Predicted': final_ensemble_probs              # Raw probabilities
    })
    
    submission_df.to_csv(output_path, index=False)
    print(f"Success! Predictions saved to {output_path} and ready for upload.")

if __name__ == "__main__":
    generate_ensemble_submission(
        train_path='higgs-boson-detection-2026/train.csv', 
        test_path='higgs-boson-detection-2026/test.csv',
        num_models=5
    )