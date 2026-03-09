import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from torch.utils.data import Dataset, DataLoader


class HiggsDataset(Dataset):
    def __init__(self, csv_file, device=None):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
        self.data = pd.read_csv(csv_file)
        
        self.features = torch.tensor(self.data.iloc[:, 1:].values, dtype=torch.float32).to(device)
        self.labels = torch.tensor(self.data.iloc[:, 0].values, dtype=torch.float32).unsqueeze(1).to(device)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

class HiggsBosonDetectorOriginal(nn.Module):
    def __init__(self):
        super(HiggsBosonDetectorOriginal, self).__init__()
        self.fc1 = nn.Linear(28, 300)
        self.fc2 = nn.Linear(300, 300)
        self.fc3 = nn.Linear(300, 300)
        self.fc4 = nn.Linear(300, 300)
        self.fc5 = nn.Linear(300, 300)
        self.fc6 = nn.Linear(300, 1)

    def forward(self, x):
        # Updated to the modern torch.tanh instead of F.tanh
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        x = torch.tanh(self.fc3(x))
        x = torch.tanh(self.fc4(x))
        x = torch.tanh(self.fc5(x))
        x = self.fc6(x)
        return x

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Pass the device to the Dataset
    train_dataset = HiggsDataset('higgs-boson-detection-2026/train.csv', device=device)
    
    # Use the built-in PyTorch DataLoader
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    # Initialize the model and move it to the GPU/CPU
    model = HiggsBosonDetectorOriginal().to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print("Model and data loader initialized successfully. Starting training...")

    for epoch in range(10):
        # We only need to track the final loss for the epoch print statement
        for inputs, labels in train_loader:
            # Zero the gradients FIRST
            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
        # Print the loss at the end of each epoch to monitor progress
        print(f"Epoch {epoch + 1}/10, Final Batch Loss: {loss.item():.4f}")

    print("Training complete.")
