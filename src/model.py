import torch
import torch.nn as nn
from torch.ao.quantization import QuantStub, DeQuantStub
from torch.nn.quantized import FloatFunctional

class TelemetryCNNEncoder(nn.Module):
    def __init__(self, latent_channels=4):
        super().__init__()
        self.quant = QuantStub()
        
        # High-frequency path
        self.conv_small = nn.Sequential(
            nn.Conv1d(5, 16, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, latent_channels, kernel_size=5, stride=1, padding=2)
        )
        
        # Context path
        self.conv_large = nn.Sequential(
            nn.Conv1d(5, 16, kernel_size=15, stride=1, padding=7),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=15, stride=1, padding=7),
            nn.ReLU(),
            nn.Conv1d(32, latent_channels, kernel_size=15, stride=1, padding=7)
        )
        
        self.add = FloatFunctional()
        self.relu = nn.ReLU()
        self.dequant = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        out_s = self.conv_small(x)
        out_l = self.conv_large(x)
        out = self.add.add(out_s, out_l)
        out = self.relu(out)
        out = self.dequant(out)
        return out

class TelemetryCNNDecoder(nn.Module):
    def __init__(self, latent_channels=4):
        super().__init__()
        
        self.deconv_small = nn.Sequential(
            nn.Conv1d(latent_channels, 32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 16, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.Conv1d(16, 5, kernel_size=5, stride=1, padding=2)
        )

        self.deconv_large = nn.Sequential(
            nn.Conv1d(latent_channels, 32, kernel_size=15, stride=1, padding=7),
            nn.ReLU(),
            nn.Conv1d(32, 16, kernel_size=15, stride=1, padding=7),
            nn.ReLU(),
            nn.Conv1d(16, 5, kernel_size=15, stride=1, padding=7)
        )
        
        self.add = FloatFunctional()

    def forward(self, x):
        out_s = self.deconv_small(x)
        out_l = self.deconv_large(x)
        return self.add.add(out_s, out_l)

class TelemetryAutoencoder(nn.Module):
    def __init__(self, input_dim=None, latent_channels=4):
        super().__init__()
        self.encoder = TelemetryCNNEncoder(latent_channels)
        self.decoder = TelemetryCNNDecoder(latent_channels)

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed

    def fuse_model(self, is_qat=False):
        import torch.ao.quantization as quant
        modules_to_fuse = [['0', '1'], ['2', '3']]
        if is_qat:
            quant.fuse_modules_qat(self.encoder.conv_small, modules_to_fuse, inplace=True)
            quant.fuse_modules_qat(self.encoder.conv_large, modules_to_fuse, inplace=True)
            quant.fuse_modules_qat(self.decoder.deconv_small, modules_to_fuse, inplace=True)
            quant.fuse_modules_qat(self.decoder.deconv_large, modules_to_fuse, inplace=True)
        else:
            quant.fuse_modules(self.encoder.conv_small, modules_to_fuse, inplace=True)
            quant.fuse_modules(self.encoder.conv_large, modules_to_fuse, inplace=True)
            quant.fuse_modules(self.decoder.deconv_small, modules_to_fuse, inplace=True)
            quant.fuse_modules(self.decoder.deconv_large, modules_to_fuse, inplace=True)
