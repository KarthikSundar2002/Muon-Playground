import torch
from model import Model
from train import train

torch.backends.cudnn.benchmark = True

model = Model().cuda().to(memory_format=torch.channels_last)
model = torch.compile(model, mode='max-autotune')

train(model, 'warmup', 'adamw')
train(model, 'train', 'adamw')