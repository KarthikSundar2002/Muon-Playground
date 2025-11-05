import torch
import torch.nn as nn
import torch.optim as optim
import time
import torchvision
import torchvision.transforms as transforms
from muon import Muon


from model import Model




transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

trainset = torchvision.datasets.CIFAR10(root='/scratch/ks02450/data', train=True, download=True, transform=transforms)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=4, shuffle=True, num_workers=2)

testset = torchvision.datasets.CIFAR10(root='/scratch/ks02450/data', train=False, download=True, transform=transforms)
testloader = torch.utils.data.DataLoader(testset, batch_size=4, shuffle=False, num_workers=2)

def train_and_evaluate(model, optimizer_list, target_accuracy=0.70, max_epochs=10):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    start_time = time.time()
    
    for epoch in range(max_epochs):
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            
            # Zero gradients for all optimizers
            for opt in optimizer_list:
                opt.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            
            # Step for all optimizers
            for opt in optimizer_list:
                opt.step()
            
            running_loss += loss.item()

        # --- Validation ---
        correct = 0
        total = 0
        with torch.no_grad():
            for data in testloader:
                images, labels = data[0].to(device), data[1].to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = correct / total
        print(f"Epoch {epoch+1}/{max_epochs} | Loss: {running_loss / len(trainloader):.3f} | Val Accuracy: {accuracy:.4f}")
        
        if accuracy >= target_accuracy:
            print(f"Reached target accuracy of {target_accuracy*100}%!")
            break
            
    end_time = time.time()
    total_time = end_time - start_time
    print(f"Finished Training. Total time: {total_time:.2f} seconds")
    return total_time, accuracy

if __name__ == "__main__":
    print("--- Starting Test 1: Baseline (AdamW) ---")
    model_adamw = Model()
    # AdamW optimizes ALL parameters
    optimizer_adamw = optim.AdamW(model_adamw.parameters(), lr=1e-3)
    time_adamw, acc_adamw = train_and_evaluate(model_adamw, [optimizer_adamw], target_accuracy=0.70)
    print(f"AdamW Result: {time_adamw:.2f}s, Final Accuracy: {acc_adamw:.4f}\n")


    # === Test 2: Muon + AdamW ===
    print("--- Starting Test 2: Muon + AdamW ---")
    model_muon = Model()

    # As per the article, Muon optimizes hidden 2D/4D layers.
    # AdamW optimizes the input/output layers, biases, and any other parameters (like batch norm, though we don't have them here).
    muon_params = []
    adamw_params = []
    for name, param in model_muon.named_parameters():
        print(name)
        if 'conv' in name or 'fc' in name:
            muon_params.append(param)
        else:
            adamw_params.append(param)

    optimizer_muon = Muon(muon_params, lr=1e-3, momentum=0.9) # Using default momentum
    optimizer_adamw_combo = optim.AdamW(adamw_params, lr=1e-3)

    time_muon, acc_muon = train_and_evaluate(model_muon, [optimizer_muon, optimizer_adamw_combo], target_accuracy=0.70)
    print(f"Muon+AdamW Result: {time_muon:.2f}s, Final Accuracy: {acc_muon:.4f}\n")


    # --- 5. Comparison ---
    print("--- Results ---")
    print(f"AdamW (Baseline): {time_adamw:.2f} seconds to reach {acc_adamw*100:.2f}%")
    print(f"Muon + AdamW:     {time_muon:.2f} seconds to reach {acc_muon*100:.2f}%")