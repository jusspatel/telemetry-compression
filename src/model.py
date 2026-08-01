import torch
import torch.nn as nn
from torch.ao.quantization import QuantStub, DeQuantStub

DWT_COEFF_DIM = 640

class TelemetryCNNEncoder(nn.Module):
    def __init__(self, latent_channels=20):
        super().__init__()
        self.quant = QuantStub()
        
        self.conv = nn.Sequential(
            nn.Conv1d(5, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, latent_channels, kernel_size=5, stride=1, padding=2),
            nn.ReLU()
        )
        self.dequant = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.conv(x)
        x = self.dequant(x)
        return x

class TelemetryCNNDecoder(nn.Module):
    def __init__(self, latent_channels=20):
        super().__init__()
        
        self.deconv = nn.Sequential(
            nn.Conv1d(latent_channels, 32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            
            nn.Upsample(scale_factor=2, mode='linear', align_corners=False),
            nn.Conv1d(32, 16, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            
            nn.Upsample(scale_factor=2, mode='linear', align_corners=False),
            nn.Conv1d(16, 5, kernel_size=5, stride=1, padding=2),
        )

    def forward(self, x):
        x = self.deconv(x)
        return x

class TelemetryAutoencoder(nn.Module):
    def __init__(self, input_dim=None, latent_channels=20):
        super().__init__()
        self.encoder = TelemetryCNNEncoder(latent_channels)
        self.decoder = TelemetryCNNDecoder(latent_channels)

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed

    def fuse_model(self, is_qat=False):
        import torch.ao.quantization as quant
        modules_to_fuse = [['0', '1'], ['2', '3'], ['4', '5']]
        if is_qat:
            quant.fuse_modules_qat(self.encoder.conv, modules_to_fuse, inplace=True)
        else:
            quant.fuse_modules(self.encoder.conv, modules_to_fuse, inplace=True)
