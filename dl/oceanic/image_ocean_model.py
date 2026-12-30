"""
SpatialOceanNet Architecture with Monte Carlo Dropout for Uncertainty Quantification.
"""

import torch
import torch.nn as nn

DEPTH_LEVELS = [0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000]


class SpatialOceanNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=15, p_dropout=0.1):
        super(SpatialOceanNet, self).__init__()
        
        # Spatial Feature Encoder with Dropout for UQ
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout2d(p=p_dropout),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Dropout2d(p=p_dropout),
            
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

        # Volumetric Decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout2d(p=p_dropout),
            
            nn.Conv2d(64, out_channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        features = self.encoder(x)
        return self.decoder(features)

    def predict_with_uncertainty(self, x, num_samples=20):
        """
        Runs Monte Carlo Dropout forward passes to compute mean prediction and variance/uncertainty.
        """
        self.train()  # Keep dropout layers active during inference
        predictions = []

        with torch.no_grad():
            for _ in range(num_samples):
                preds = self.forward(x)
                predictions.append(preds.unsqueeze(0))

        # Stack predictions: (num_samples, batch_size, 15, H, W)
        predictions = torch.cat(predictions, dim=0)
        mean_pred = predictions.mean(dim=0)
        std_pred = predictions.std(dim=0)  # Standard deviation = Uncertainty

        return mean_pred, std_pred