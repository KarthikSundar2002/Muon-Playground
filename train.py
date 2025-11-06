import torch
import torch.nn as nn
import torch.optim as optim
import time
import torchvision
import torchvision.transforms as transforms
import torch.nn.functional as F

from model import Model
from dataloader import DataLoader
from muon_optim import Muon
from evaluate import evaluate

from math import ceil

starter = torch.cuda.Event(enable_timing=True)
finisher = torch.cuda.Event(enable_timing=True)

def start_timer():
    starter.record()

def end_timer():
    finisher.record()
    torch.cuda.synchronize()
    return starter.elapsed_time(finisher)

def train(model,run, optimizer_name):
    print(f"Training with {optimizer_name} optimizer for {run}")
    time_seconds = 0
    
    BATCH_SIZE = 2000
    BIAS_LR = 0.053
    HEAD_LR = 0.67
    WEIGHT_DECAY = 2e-6 * BATCH_SIZE

    test_loader = DataLoader(path='cifar10', batch_size=128, train=False)
    train_loader = DataLoader(path='cifar10', batch_size=BATCH_SIZE, aug={'flip': True, 'translate': 2})

    if run == "warmup":
        train_loader.labels = torch.randint(0, 10, size=(len(train_loader.labels),), device=train_loader.labels.device)
    
    total_train_steps = ceil(8 * len(train_loader))
    whiten_bias_train_steps = ceil(3 * len(train_loader))


    conv_params = [p for p in model.parameters() if len(p.shape) == 4 and p.requires_grad]
    norm_params = [p for n, p in model.named_parameters() if 'norm' in n and p.requires_grad]

    param_configs = [
        dict(params=[model.whiten.bias], lr=BIAS_LR,  weight_decay=WEIGHT_DECAY/BIAS_LR),
        dict(params=norm_params, lr=BIAS_LR, weight_decay=WEIGHT_DECAY/BIAS_LR),
        dict(params=[model.head.weight], lr=HEAD_LR, weight_decay=WEIGHT_DECAY/HEAD_LR),
    ]


    if optimizer_name == 'adamw':
        param_configs = [
            *param_configs,
            dict(params=conv_params, lr=0.24, momentum=0.6, nesterov=True),
        ]
        optimizer = [optim.AdamW(param_configs, fused=True)]
    elif optimizer_name == 'sgd':
        param_configs = [
            *param_configs,
            dict(params=conv_params, lr=0.24, momentum=0.6, nesterov=True),
        ]
        optimizer = [optim.SGD(param_configs, momentum=0.85, nesterov=True, fused=True)]
    elif optimizer_name == 'muon':
        optimizer1 = optim.SGD(param_configs, momentum=0.85, nesterov=True, fused=True)
        optimizer2 = Muon(conv_params, lr=0.24, momentum=0.6, nesterov=True)
        optimizer = [optimizer1, optimizer2]
    
    for opt in optimizer:
        for grp in opt.param_groups:
            grp['initial_lr'] = grp['lr']

    model.reset()
    step = 0

    start_timer()
    train_images = train_loader.normalize(train_loader.images[:5000])
    model.init_whiten(train_images)
    t = end_timer()
    time_seconds += 1e-3 * t
    print(f"Time taken to initialize whitening: {time_seconds:.2f} seconds")
    time_seconds = 0

    for epoch in range(ceil(total_train_steps/ len(train_loader))):
        start_timer()
        model.train()
        for images, labels in train_loader:
            outputs = model(images, whiten_bias_grad=(step < whiten_bias_train_steps))
            loss = F.cross_entropy(outputs, labels, label_smoothing=0.2, reduction='sum')
            loss.backward()
            # Detach loss for logging to avoid issues after backward()
           
            if optimizer_name == 'muon':
                for group in optimizer[0].param_groups[:1]:
                    group["lr"] = group["initial_lr"] * (1 - step / whiten_bias_train_steps)
                for group in optimizer[0].param_groups[1:]+optimizer[1].param_groups:
                    group["lr"] = group["initial_lr"] * (1 - step / total_train_steps)
            
            for opt in optimizer:
                opt.step()
            
            model.zero_grad(set_to_none=True)
            step += 1

            if step >= total_train_steps:
                break
        t = end_timer()
        time_seconds += 1e-3 * t
        train_acc = (outputs.detach().argmax(1) == labels).float().mean().item()
        val_acc = evaluate(model, test_loader, tta_level=0)
        print(f"Epoch {epoch+1}/{ceil(total_train_steps/ len(train_loader))} | | Train Acc: {train_acc:.3f} | Val Acc: {val_acc:.3f} | Time: {time_seconds:.2f} seconds")
    
    print(f"Time taken to train: {time_seconds:.2f} seconds")
    time_seconds = 0
    start_timer()
    tta_val_acc = evaluate(model, test_loader, tta_level=2)
    t = end_timer()
    time_seconds += 1e-3 * t
    print(f"TTA Val Acc: {tta_val_acc:.3f} | Time: {time_seconds:.2f} seconds")

    return tta_val_acc




