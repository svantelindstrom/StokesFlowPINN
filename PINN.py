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

    



    

