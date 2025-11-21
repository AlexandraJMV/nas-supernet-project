import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from models.anchors import build_resnet_stage_blocks, load_convnext_from_timm, load_efficientnet_from_timm

def get_anchor_model(anchor_name, num_classes, device='cpu'):
    """
    Loads a pretrained anchor and wraps it to output class logits.
    We stick a simple GlobalPool + Linear head on top of the raw anchor.
    """
    if "resnet" in anchor_name:
        # ResNet from timm/torchvision usually has a .fc or .classifier
        # For probing, we can just load the full model and replace the head.
        import timm
        model = timm.create_model(anchor_name, pretrained=True, num_classes=num_classes)
        # Freezing happens in the probe function
        return model.to(device)
    
    elif "convnext" in anchor_name:
        import timm
        model = timm.create_model(anchor_name, pretrained=True, num_classes=num_classes)
        return model.to(device)
    
    elif "efficientnet" in anchor_name:
        import timm
        model = timm.create_model(anchor_name, pretrained=True, num_classes=num_classes)
        return model.to(device)
    
    else:
        raise ValueError(f"Unknown anchor name for probing: {anchor_name}")

def run_linear_probe(anchor_name, dataloaders, cfg):
    """
    Trains a linear head on top of a frozen anchor.
    Returns: Best Validation Accuracy (float)
    """
    device = cfg.get("device", "cpu")
    epochs = cfg.get("training", {}).get("probe_epochs", 1)
    lr = cfg.get("training", {}).get("lr", 1e-3)
    
    # 1. Prepare Model
    train_loader, val_loader, num_classes = dataloaders
    model = get_anchor_model(anchor_name, num_classes, device)
    
    # 2. Freeze everything except the head (classifier/fc)
    # Heuristic: typically the last layer is named 'fc', 'classifier', or 'head'
    params_to_train = []
    for name, param in model.named_parameters():
        if any(x in name for x in ['fc', 'classifier', 'head']):
            param.requires_grad = True
            params_to_train.append(param)
        else:
            param.requires_grad = False
            
    if not params_to_train:
        print(f"Warning: Could not auto-detect head for {anchor_name}. Training all params (slow!).")
        params_to_train = model.parameters()
        for p in model.parameters(): p.requires_grad = True

    optimizer = optim.Adam(params_to_train, lr=lr)
    criterion = nn.CrossEntropyLoss()

    # 3. Training Loop
    print(f"Probing {anchor_name} for {epochs} epochs...")
    best_acc = 0.0
    
    for epoch in range(epochs):
        model.train()
        # Training pass
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        # Validation pass
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]", leave=False):
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        acc = 100 * correct / total
        if acc > best_acc:
            best_acc = acc
        
        print(f"  Epoch {epoch+1}: Val Acc = {acc:.2f}%")

    return best_acc