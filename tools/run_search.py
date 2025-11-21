import sys
import torch
import torch.nn as nn
import random
import json
from pathlib import Path
from tqdm import tqdm

# Add project root
sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.config_utils import load_config
from data.datasets import get_dataloaders
from models.anchors import build_resnet_stage_blocks
from models.stitched_backbone import StitchedBackbone
from utils.bn_utils import recompute_bn_stats

def get_random_config(num_stages, stage_candidates, width_choices=[0.5, 1.0]):
    """
    Returns a random selection vector and width multiplier vector.
    """
    selection = []
    for i in range(num_stages):
        # Pick one candidate index for this stage
        n_candidates = len(stage_candidates[i])
        selection.append(random.randint(0, n_candidates - 1))
    
    # For prototype, we use the same width multiplier for all stages (simplest elasticity)
    # or you can mix them [0.5, 1.0, 0.5, 1.0]
    w = random.choice(width_choices)
    width_mult = [w] * num_stages
    
    return selection, width_mult

def evaluate_candidate(model, val_loader, device, selection, width_mult):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            # Use the specific path for this candidate
            outputs = model(images, selection=selection, width_mult=width_mult)
            
            # Simple global pool + fc (assuming model has the head attached like in your training script)
            # If your model structure differs, adapt this part
            if hasattr(model, 'global_pool') and hasattr(model, 'fc'):
                 feat = model.global_pool(outputs).flatten(1)
                 outputs = model.fc(feat)
            
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
    return 100.0 * correct / total

def main():
    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"--- Running Cheap Search on {device} ---")

    # 1. Load Data
    # We use training loader for BN calibration, Val loader for scoring
    train_loader, val_loader, num_classes = get_dataloaders("cifar10", cfg, split_small=True)

    # 2. Build Supernet (Must match training setup)
    canonical = [64, 128, 256, 512]
    # NOTE: Ensure you load the SAME anchors you trained with!
    stage_lists, meta = build_resnet_stage_blocks("resnet18", canonical, device=device)
    model = StitchedBackbone(stage_lists, canonical, safe_mode=True).to(device)
    
    # Attach Head (Must match training setup)
    model.global_pool = nn.AdaptiveAvgPool2d(1)
    model.fc = nn.Linear(canonical[-1], num_classes).to(device)
    
    # 3. Load Trained Weights (Optional but recommended if you actually trained it)
    checkpoint_path = "supernet_checkpoint.pth" # Default name from training
    if Path(checkpoint_path).exists():
        print(f"Loading weights from {checkpoint_path}")
        # Note: If you saved full state dict, handle keys carefully. 
        # For simplicity, we assume strict=False to ignore head mismatch if any.
        state = torch.load(checkpoint_path, map_location=device)
        # Often checkpoints save {'model': ...}, check your save format
        if 'model' in state: state = state['model'] 
        model.load_state_dict(state, strict=False)
    else:
        print("Warning: No checkpoint found. Running search on random weights (Sanity Check).")

    # 4. Search Loop
    num_samples = cfg.get("search", {}).get("random_samples", 10)
    print(f"Sampling {num_samples} random architectures...")
    
    results = []
    
    for i in range(num_samples):
        # A. Sample
        sel, width = get_random_config(model.num_stages, model.stage_candidates)
        
        # B. Calibrate BN (Crucial Step)
        # We pass the model, train_loader, and the config
        recompute_bn_stats(model, train_loader, device, sel, width, num_batches=15)
        
        # C. Evaluate
        acc = evaluate_candidate(model, val_loader, device, sel, width)
        
        # D. Record
        results.append({
            "id": i,
            "selection": sel,
            "width": width,
            "acc": acc
        })
        print(f"  [Cand {i}] Sel: {sel} Width: {width[0]} -> Acc: {acc:.2f}%")

    # 5. Top-K
    results.sort(key=lambda x: x['acc'], reverse=True)
    print("\n=== Top 3 Architectures ===")
    for res in results[:3]:
        print(res)

    # Save best config
    with open("best_arch.json", "w") as f:
        json.dump(results[0], f, indent=4)
    print("Best architecture saved to best_arch.json")

if __name__ == "__main__":
    main()