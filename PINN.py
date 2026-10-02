import numpy as np 
import torch
import torch.nn as nn
import torch.nn.functional as F

class Net(nn.Module):
    def __init__(self):
        super().__init__()
            
        #Encoder:

        #First Level Input: 256x128x1
        self.e11 = nn.Conv2d(1,16,kernel_size=3,padding=1) #Output: 256x128x16
        self.e12 = nn.Conv2d(16,16,kernel_size=3,padding=1) #Output: 256x128x16
        self.pool1 = nn.MaxPool2d(kernel_size=2,stride=2) #Output: 128x64x16

        #Second Level Input: 128x64x16
        self.e21 = nn.Conv2d(16,32,kernel_size=3,padding=1) #Output: 128x64x32
        self.e22 = nn.Conv2d(32,32,kernel_size=3,padding=1) #Output: 128x64x32
        self.pool2 = nn.MaxPool2d(kernel_size=2,stride=2) #Output: 64x32x32

        #Third Level Input: 64x32x32
        self.e31 = nn.Conv2d(32,64,kernel_size=3,padding=1) #Output: 64x32x64
        self.e32 = nn.Conv2d(64,64,kernel_size=3,padding=1) #Output: 64x32x64
        self.pool3 = nn.MaxPool2d(kernel_size=2,stride=2) # Output: 32x16x64

        #Fourth Level Input: 32x16x64
        self.e41 = nn.Conv2d(64,128,kernel_size=3,padding=1) #Output: 32x16x128
        self.e42 = nn.Conv2d(128,128,kernel_size=3,padding=1) #Output: 32x16x128

        #Decoder:

        #First Level Input: 32x16x128
        self.upconv1 = nn.ConvTranspose2d(128,64,kernel_size=2,stride=2) #Output: 64x32x64
        self.d11 = nn.Conv2d(128,64,kernel_size=3,padding=1) # Output: 64x32x64
        self.d12 = nn.Conv2d(64,64,kernel_size=3,padding=1) #Output: 64x32x64

        #Second Level Input: 64x32x64
        self.upconv2 = nn.ConvTranspose2d(64,32,kernel_size=2,stride=2) #Output: 128x64x32
        self.d21 = nn.Conv2d(64,32,kernel_size=3,padding=1) # Output: 128x64x32
        self.d22 = nn.Conv2d(32,32,kernel_size=3,padding=1) #Output: 128x64x32

        #Third Level Input: 128x64x32
        self.upconv3 = nn.ConvTranspose2d(32,16,kernel_size=2,stride=2) #Output: 256x128x16
        self.d31 = nn.Conv2d(32,16,kernel_size=3,padding=1) #Output: 256x128x16
        self.d32 = nn.Conv2d(16,16,kernel_size=3,padding=1) #Output: 256x128x16

        #Output Layer:
        self.out_conv = nn.Conv2d(16, 3, kernel_size=1) # Output: 256x128x3
        #3 Output channels are u_x, u_y and pressure

    def forward(self,input):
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

        #Concatenate channels of upconvolution stage with earlier encoder stage 
        skip1 = torch.cat([upsample1,encoder32],dim=1)

        decoder11 = F.silu(self.d11(skip1))
        decoder12 = F.silu(self.d12(decoder11))

        upsample2 = self.upconv2(decoder12)

        skip2 = torch.cat([upsample2,encoder22],dim=1)

        decoder21 = F.silu(self.d21(skip2))
        decoder22 = F.silu(self.d22(decoder21))

        upsample3 = self.upconv3(decoder22)

        skip3 = torch.cat([upsample3,encoder12],dim=1)

        decoder31 = F.silu(self.d31(skip3))
        decoder32 = F.silu(self.d32(decoder31))

        output = self.out_conv(decoder32)
        return output

    def stokes_loss(self,prediction,mask,target_mean,target_std,mu = 1.0,epsilon = 1e-8):
        physical_prediction = prediction*target_std + target_mean

        ux = physical_prediction[:,0:1,:,:]
        uy = physical_prediction[:,1:2,:,:]
        p = physical_prediction[:,2:3,:,:]

        device = prediction.device

        diff_x_kernel = torch.tensor([[0.0,0.0,0.0],[-0.5,0.0,0.5],[0.0,0.0,0.0]],device=device).view(1,1,3,3)
        diff_y_kernel = torch.tensor([[0.0,-0.5,0.0],[0.0,0.0,0.0],[0.0,0.5,0.0]],device=device).view(1,1,3,3)

        laplacian_kernel = torch.tensor([[0.0,1.0,0.0],[1.0,-4.0,1.0],[0.0,1.0,0.0]],device=device).view(1,1,3,3)


        #First derivatives 
        dux_dx = F.conv2d(ux,diff_x_kernel,padding=1)
        duy_dy = F.conv2d(uy,diff_y_kernel,padding=1)

        dp_dx = F.conv2d(p,diff_x_kernel,padding=1)
        dp_dy = F.conv2d(p,diff_y_kernel,padding=1)

        #Second derivatives
        laplace_ux = F.conv2d(ux,laplacian_kernel,padding=1)
        laplace_uy = F.conv2d(uy,laplacian_kernel,padding=1)

        #We expect both mass and momentum to be adhered to so:

        #Mass conservation:
        mass_residual = dux_dx + duy_dy

        #Momentum conservation:
        momentum_residual_x = mu*laplace_ux - dp_dx
        momentum_residual_y = mu*laplace_uy - dp_dy

        fluid_pixels = mask.sum()

        loss_mass = torch.abs(mass_residual*mask).sum()/(fluid_pixels+epsilon)
        loss_momentum_x = torch.abs(momentum_residual_x*mask).sum()/(fluid_pixels+epsilon)
        loss_momentum_y = torch.abs(momentum_residual_y*mask).sum()/(fluid_pixels+epsilon)

        stokes_loss = loss_mass + loss_momentum_x + loss_momentum_y
        
        return stokes_loss 
        




        

        

