"""
CNN detector for self-driving car simulation.
Detects road position and heading relative to car centerline.
"""

import argparse
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import os

# Import required components from sim
from sim.sensors import ego_patch
from sim.track import Track
from sim.config import CarConfig, CarState

class RoadDetector(nn.Module):
    """3-layer CNN for road detection."""
    
    def __init__(self):
        super(RoadDetector, self).__init__()
        
        # Input: 64x64 grayscale image
        # Conv1: 8 filters, 3x3 kernel, stride 1, padding 1 (reduced from 16)
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1)
        # Conv2: 16 filters, 3x3 kernel, stride 1, padding 1 (reduced from 32)  
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1)
        # Conv3: 32 filters, 3x3 kernel, stride 1, padding 1 (reduced from 64)
        self.conv3 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        
        # Fully connected layers - even smaller to reduce parameters
        self.fc1 = nn.Linear(32 * 8 * 8, 16)  # 2048 -> 16 (reduced from 32)
        self.fc2 = nn.Linear(16, 8)  # 16 -> 8 (reduced from 16)
        self.fc3 = nn.Linear(8, 2)  # 8 -> 2 (output: [e_y, e_psi])
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        # Convolutional layers with ReLU and max pooling
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)  # 64x64 -> 32x32
        
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)  # 32x32 -> 16x16
        
        x = F.relu(self.conv3(x))
        x = F.max_pool2d(x, 2)  # 16x16 -> 8x8
        
        # Flatten for fully connected layers
        batch_size = x.size(0)
        x = x.view(batch_size, -1)  # Flatten to batch_size x 2048
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)  # Output: [e_y, e_psi]
        
        return x

def create_sample_data(num_samples: int = 1000):
    """Create sample training data."""
    # Create track and car configuration
    track = Track(width=10.0, lane_width=3.0)
    cfg = CarConfig()
    
    # Generate sample data
    data = []
    for _ in range(num_samples):
        # Random car state
        x = np.random.uniform(0, 100)
        y = np.random.uniform(-5, 5)  # Within track boundaries
        psi = np.random.uniform(-0.5, 0.5)  # Random heading
        v = np.random.uniform(5, 25)  # Random speed
        
        state = CarState(x=x, y=y, psi=psi, v=v, steer=0.0, gear=1, rpm=1000.0, skid=False, rolled=False)
        
        # Generate patch
        patch = ego_patch(track, state)
        
        # Create target values (simplified - in real implementation these would be computed from ground truth)
        # e_y: lateral error from center line (meters)
        # e_psi: heading error from center line (radians)
        e_y = y - track.center_line  # Distance from center line
        e_psi = psi  # Heading relative to center line (simplified)
        
        data.append((patch, torch.tensor([e_y, e_psi], dtype=torch.float32)))
    
    return data

class RoadDataset(Dataset):
    """Dataset for road detection training."""
    
    def __init__(self, data):
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        patch, target = self.data[idx]
        # Add channel dimension for CNN input
        patch = torch.tensor(patch, dtype=torch.float32).unsqueeze(0)  # Add channel dimension
        return patch, target

def train_model(model, train_loader, val_loader, num_epochs=50):
    """Train the road detection model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Create logs directory if it doesn't exist
    Path("logs").mkdir(exist_ok=True)
    
    # Open CSV file for logging metrics
    with open("logs/detector_metrics.csv", "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["epoch", "train_loss", "val_mae_ey", "val_mae_epsi"])
        
        for epoch in range(num_epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            for patches, targets in train_loader:
                patches, targets = patches.to(device), targets.to(device)
                
                optimizer.zero_grad()
                outputs = model(patches)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation phase
            model.eval()
            val_mae_ey = 0.0
            val_mae_epsi = 0.0
            val_samples = 0
            
            with torch.no_grad():
                for patches, targets in val_loader:
                    patches, targets = patches.to(device), targets.to(device)
                    outputs = model(patches)
                    
                    # Calculate MAE for each component
                    mae_ey = torch.mean(torch.abs(outputs[:, 0] - targets[:, 0]))
                    mae_epsi = torch.mean(torch.abs(outputs[:, 1] - targets[:, 1]))
                    
                    val_mae_ey += mae_ey.item()
                    val_mae_epsi += mae_epsi.item()
                    val_samples += targets.size(0)
            
            val_mae_ey /= val_samples
            val_mae_epsi /= val_samples
            
            # Log metrics
            writer.writerow([epoch, train_loss/len(train_loader), val_mae_ey, val_mae_epsi])
            print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss/len(train_loader):.4f}, "
                  f"Val MAE e_y: {val_mae_ey:.4f}, Val MAE e_psi: {val_mae_epsi:.4f}")
    
    return model

def smoke_test():
    """Run a smoke test to verify the detector works."""
    print("Running smoke test...")
    
    # Create a simple test
    track = Track(width=10.0, lane_width=3.0)
    cfg = CarConfig()
    
    # Create a simple car state
    state = CarState(x=0.0, y=0.0, psi=0.0, v=10.0, steer=0.0, gear=1, rpm=1000.0, skid=False, rolled=False)
    
    # Generate patch
    patch = ego_patch(track, state)
    
    # Create model
    model = RoadDetector()
    
    # Test forward pass
    patch_tensor = torch.tensor(patch, dtype=torch.float32)  # Keep original shape [64, 64]
    patch_tensor = patch_tensor.unsqueeze(0)  # Add batch dimension [1, 64, 64]
    patch_tensor = patch_tensor.unsqueeze(0)  # Add channel dimension [1, 1, 64, 64]
    print(f"Input patch shape: {patch_tensor.shape}")
    
    # Test the full forward pass
    output = model(patch_tensor)
    
    print(f"Output shape: {output.shape}")
    print(f"Sample output: {output}")
    
    # Check that output is reasonable
    assert output.shape == (1, 2), f"Expected output shape (1, 2), got {output.shape}"
    print("Smoke test passed!")

def main():
    """Main function to handle command line arguments."""
    parser = argparse.ArgumentParser(description="Road detector for self-driving car")
    parser.add_argument("--smoke", action="store_true", help="Run smoke test")
    parser.add_argument("--train", action="store_true", help="Train the model")
    
    args = parser.parse_args()
    
    if args.smoke:
        smoke_test()
        return
    
    if args.train:
        print("Training model...")
        
        # Create sample data
        print("Creating sample data...")
        data = create_sample_data(1000)
        
        # Split into train and validation
        split_idx = int(0.8 * len(data))
        train_data = data[:split_idx]
        val_data = data[split_idx:]
        
        # Create datasets and dataloaders
        train_dataset = RoadDataset(train_data)
        val_dataset = RoadDataset(val_data)
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        
        # Create and train model
        model = RoadDetector()
        
        # Check model parameter count
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Model has {total_params} parameters")
        assert total_params < 100000, f"Model has {total_params} parameters, exceeds 100k limit"
        
        # Train model
        trained_model = train_model(model, train_loader, val_loader, num_epochs=20)
        
        # Save model
        Path("models").mkdir(exist_ok=True)
        torch.save(trained_model.state_dict(), "models/detector.pt")
        print("Model saved to models/detector.pt")
        
        # Verify training results
        print("Training completed. Model saved.")
    else:
        print("No arguments provided. Use --smoke or --train")

if __name__ == "__main__":
    main()