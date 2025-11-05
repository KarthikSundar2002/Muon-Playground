import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.swish = nn.SiLU()
        self.batchnorm = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = self.swish(x)
        x = self.batchnorm(x)
        return x

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.input = nn.Conv2d(3,8,kernel_size=3,padding=1)
        self.conv1 = self.ConvBlock(8,32)
        self.pool1 = nn.MaxPool2d(2,2)
        self.conv2 = self.ConvBlock(32,64)
        self.pool2 = nn.MaxPool2d(2,2)
        self.fc1 = nn.Linear(64*8*8,128)
        self.swish1 = nn.SiLU()
        self.output = nn.Linear(128,10)
    
    def forward(self, x):
        x = self.input(x)
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = x.view(-1, 64*8*8)
        x = self.fc1(x)
        x = self.swish1(x)
        x = self.output(x)
        return x
       

