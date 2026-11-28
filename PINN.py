import torch
import torch.nn as nn
import torch.nn.functional as F

class Net(nn.Module):
    """4-level 2D U-Net surrogate for steady-state Stokes flow prediction.

    Maps a 4-channel geometric input `(mask, normalized SDF, x_grid, y_grid)`
    to 3 normalized flow fields `(ux, uy, p)` using SiLU activations, replicate
    padding, and bilinear upsampling.
    """
    def __init__(self, target_mean: list[float], target_std: list[float]) -> None:
        """Initialize the U-Net architecture and register target normalization stats.

        Args:
            target_mean: Per-channel means `[ux, uy, p]` from the training set.
            target_std: Per-channel standard deviations `[ux, uy, p]` from the training set.
        """
        super().__init__()

        mean_tensor = torch.tensor(target_mean, dtype=torch.float32).view(1, 3, 1, 1)
        std_tensor = torch.tensor(target_std, dtype=torch.float32).view(1, 3, 1, 1)

        self.register_buffer('target_mean', mean_tensor)
        self.register_buffer('target_std', std_tensor)
            
        # Encoder:

        # First Level Input: 256x128x4
        self.e11 = nn.Conv2d(4, 16, kernel_size=3, padding=1, padding_mode='replicate') # Output: 256x128x16
        self.e12 = nn.Conv2d(16, 16, kernel_size=3, padding=1, padding_mode='replicate') # Output: 256x128x16
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2) # Output: 128x64x16

        # Second Level Input: 128x64x16
        self.e21 = nn.Conv2d(16, 32, kernel_size=3, padding=1, padding_mode='replicate') # Output: 128x64x32
        self.e22 = nn.Conv2d(32, 32, kernel_size=3, padding=1, padding_mode='replicate') # Output: 128x64x32
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2) # Output: 64x32x32

        # Third Level Input: 64x32x32
        self.e31 = nn.Conv2d(32, 64, kernel_size=3, padding=1, padding_mode='replicate') # Output: 64x32x64
        self.e32 = nn.Conv2d(64, 64, kernel_size=3, padding=1, padding_mode='replicate') # Output: 64x32x64
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2) # Output: 32x16x64

        # Fourth Level Input: 32x16x64
        self.e41 = nn.Conv2d(64, 128, kernel_size=3, padding=1, padding_mode='replicate') # Output: 32x16x128
        self.e42 = nn.Conv2d(128, 128, kernel_size=3, padding=1, padding_mode='replicate') # Output: 32x16x128

        # Decoder:

        # First Level Input: 32x16x128
        self.upconv1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, padding_mode='replicate')
        ) # Output: 64x32x64
        self.d11 = nn.Conv2d(128, 64, kernel_size=3, padding=1, padding_mode='replicate') # Output: 64x32x64
        self.d12 = nn.Conv2d(64, 64, kernel_size=3, padding=1, padding_mode='replicate') # Output: 64x32x64

        # Second Level Input: 64x32x64
        self.upconv2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1, padding_mode='replicate')
        ) # Output: 128x64x32
        self.d21 = nn.Conv2d(64, 32, kernel_size=3, padding=1, padding_mode='replicate') # Output: 128x64x32
        self.d22 = nn.Conv2d(32, 32, kernel_size=3, padding=1, padding_mode='replicate') # Output: 128x64x32

        # Third Level Input: 128x64x32
        self.upconv3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1, padding_mode='replicate')
        ) # Output: 256x128x16
        self.d31 = nn.Conv2d(32, 16, kernel_size=3, padding=1, padding_mode='replicate') # Output: 256x128x16
        self.d32 = nn.Conv2d(16, 16, kernel_size=3, padding=1, padding_mode='replicate') # Output: 256x128x16

        # Output Layer:
        # No padding needed here since kernel_size=1
        self.out_conv = nn.Conv2d(16, 3, kernel_size=1) # Output: 256x128x3
        # 3 Output channels are u_x, u_y and pressure

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Run a forward pass to predict normalized flow fields.

        Args:
            input: Input tensor of shape `(B, 4, H, W)` where `H` and `W` are divisible by 8.

        Returns:
            Normalized prediction tensor of shape `(B, 3, H, W)` for `(ux, uy, p)`.
        """
        encoder11 = F.silu(self.e11(input))
        encoder12 = F.silu(self.e12(encoder11))
        downsample1 = self.pool1(encoder12)

        encoder21 = F.silu(self.e21(downsample1))
        encoder22 = F.silu(self.e22(encoder21))
        downsample2 = self.pool2(encoder22)

        encoder31 = F.silu(self.e31(downsample2))
        encoder32 = F.silu(self.e32(encoder31))
        downsample3 = self.pool3(encoder32)

        bottleneck1 = F.silu(self.e41(downsample3))
        bottleneck2 = F.silu(self.e42(bottleneck1))

        upsample1 = self.upconv1(bottleneck2)

        # Concatenate channels of upconvolution stage with earlier encoder stage 
        skip1 = torch.cat([upsample1, encoder32], dim=1)

        decoder11 = F.silu(self.d11(skip1))
        decoder12 = F.silu(self.d12(decoder11))

        upsample2 = self.upconv2(decoder12)

        skip2 = torch.cat([upsample2, encoder22], dim=1)

        decoder21 = F.silu(self.d21(skip2))
        decoder22 = F.silu(self.d22(decoder21))

        upsample3 = self.upconv3(decoder22)

        skip3 = torch.cat([upsample3, encoder12], dim=1)

        decoder31 = F.silu(self.d31(skip3))
        decoder32 = F.silu(self.d32(decoder31))

        output = self.out_conv(decoder32)
        return output
    
    def unnormalised_prediction(self, input:torch.Tensor) -> torch.Tensor:
        """Predict flow fields rescaled back to physical units.

        Args:
            input: Input tensor of shape `(B, 4, H, W)`.

        Returns:
            Unnormalized prediction tensor of shape `(B, 3, H, W)` for `(ux, uy, p)`.
        """
        normalised_prediction = self.forward(input)
        return normalised_prediction * self.target_std + self.target_mean