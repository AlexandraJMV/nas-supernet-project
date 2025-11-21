import sys
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.config_utils import load_config
from data.datasets import get_dataloaders
from models.anchors import build_resnet_stage_blocks
from models.stitched_backbone import StitchedBackbone

def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for i, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        # CRITICAL: passing training=True triggers the random sampling 
        # logic inside StitchedBackbone.forward()
        # It selects random blocks and random width multipliers.
        outputs = model(images, training=True)
        
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        if i % 1 == 0:
            print(f"Epoch [{epoch}] Step [{i}/{len(loader)}] "
                  f"Loss: {loss.item():.4f} Acc: {100.*correct/total:.2f}%")

def validate(model, loader, criterion, device):
    """
    Validate using the 'canonical' (largest) subnet to track progress.
    """
    model.eval()
    loss_sum = 0
    correct = 0
    total = 0
    
    # Select the "largest" path (all 0s if your candidates are sorted, 
    # or you can define a fixed path)
    # Here we just pick the first candidate in every stage for stability.
    fixed_selection = [0] * model.num_stages
    fixed_width = [1.0] * model.num_stages
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images, selection=fixed_selection, width_mult=fixed_width)
            
            loss = criterion(outputs, labels)
            loss_sum += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
    print(f"Validation (Canon/Max Subnet) -> Acc: {100.*correct/total:.2f}%")

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # 1. Config & Data
    cfg = load_config()
# Use the small_subset flag from your config
    use_small = cfg.get("small_subset", True)
    train_loader, val_loader, num_classes = get_dataloaders("cifar10", cfg, split_small=use_small)
    # 2. Build Search Space (Example: ResNet18 broken into stages)
    canonical = [64, 128, 256, 512]
    # You can add more architectures here to 'mix' them!
    # For PoC, we start with just ResNet stages to verify the loop works.
    stage_lists, meta = build_resnet_stage_blocks("resnet18", canonical, device=device)
    
    # 3. Initialize Supernet
    model = StitchedBackbone(stage_lists, canonical, safe_mode=True).to(device)
    
    # Add a classifier head (Linear Probe style)
    # StitchedBackbone returns [B, 512, H, W] -> GlobalPool -> FC
    model.global_pool = nn.AdaptiveAvgPool2d(1)
    model.fc = nn.Linear(canonical[-1], num_classes).to(device)
    
    # Wrap forward to include head
    original_forward = model.forward
    def forward_with_head(x, **kwargs):
        feat = original_forward(x, **kwargs)
        feat = model.global_pool(feat).flatten(1)
        return model.fc(feat)
    model.forward = forward_with_head

    # 4. Setup Optimization
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    criterion = nn.CrossEntropyLoss()
    
    # 5. Training Loop
    print("Starting Simple Blockwise/Supernet Training...")
    for epoch in range(1, 6):
        train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
        validate(model, val_loader, criterion, device)
        scheduler.step()
        
        # --- INSERT CHECKPOINT SAVING HERE ---
        checkpoint_path = "supernet_checkpoint.pth"
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")
if __name__ == "__main__":
    main()