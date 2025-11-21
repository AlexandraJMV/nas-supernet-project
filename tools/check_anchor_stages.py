import torch
import torch.nn as nn
from models.anchors import (
    build_resnet_stage_blocks,
    load_convnext_from_timm,
    extract_convnext_stage_modules,
    load_efficientnet_from_timm,
    extract_efficientnet_stage_modules,
    StageBlock
)

canonical = [64, 128, 256, 512]
device = "cpu"

# ---------------------------
# 1. Check RESNET anchor
# ---------------------------
print("\n=== Testing ResNet18 ===")
# This works because build_resnet_stage_blocks has the correct logic internally
sbl_res, meta_res = build_resnet_stage_blocks("resnet18", canonical, device=device)
print("meta:", meta_res)

blocks_res = [lst[0] for lst in sbl_res]
img = torch.randn(1, 3, 224, 224)
out = img

for i, blk in enumerate(blocks_res):
    out = blk(out)
    print(f"ResNet stage {i} →", out.shape)


# ---------------------------
# 2. Check ConvNeXt-Tiny
# ---------------------------
print("\n=== Testing ConvNeXt-Tiny ===")

convnext = load_convnext_from_timm("convnext_tiny", pretrained=True)
convnext_stages = extract_convnext_stage_modules(convnext)

stage_blocks = []
img = torch.randn(1, 3, 224, 224)

# Track the actual input channels the anchor expects
# Stage 0 expects 3 (Image). Stage 1 expects Stage 0's output, etc.
current_anchor_in_ch = 3

with torch.no_grad():
    # Use a dummy variable for shape tracing to keep 'img' clean
    dummy_out = torch.randn(1, 3, 224, 224)

    for k, mod in enumerate(convnext_stages):
        # 1. Run the raw module to find its output shape
        dummy_out = mod(dummy_out)
        anchor_out_ch = dummy_out.shape[1]
        
        # 2. Determine Canonicals (Supernet interface)
        # For Stage 0, we standardize input to 3 channels just like the anchor
        if k == 0:
             c_in = 3
        else:
             c_in = canonical[k-1]
        c_out = canonical[k]
        
        # 3. Create StageBlock with CORRECT anchor_in_ch
        sb = StageBlock(mod,
                        canonical_in_ch=c_in,
                        canonical_out_ch=c_out,
                        anchor_in_ch=current_anchor_in_ch, # FIX: Use tracked input
                        anchor_out_ch=anchor_out_ch,
                        use_groupnorm=True)
        stage_blocks.append(sb)
        
        # Update tracker: Next stage input = This stage output
        current_anchor_in_ch = anchor_out_ch

# Run chaining test
out = img
for i, blk in enumerate(stage_blocks):
    out = blk(out)
    print(f"ConvNeXt stage {i} →", out.shape)


# ---------------------------
# 3. Check EfficientNet-B0
# ---------------------------
print("\n=== Testing EfficientNet-B0 ===")

eff = load_efficientnet_from_timm("efficientnet_b0", pretrained=True)
eff_stages = extract_efficientnet_stage_modules(eff)

stage_blocks = []
current_anchor_in_ch = 3

with torch.no_grad():
    dummy_out = torch.randn(1, 3, 224, 224)

    for k, mod in enumerate(eff_stages):
        dummy_out = mod(dummy_out)
        anchor_out_ch = dummy_out.shape[1]
        
        if k == 0:
             c_in = 3
        else:
             c_in = canonical[k-1]
        c_out = canonical[k]
        
        sb = StageBlock(mod,
                        canonical_in_ch=c_in,
                        canonical_out_ch=c_out,
                        anchor_in_ch=current_anchor_in_ch, # FIX: Use tracked input
                        anchor_out_ch=anchor_out_ch,
                        use_groupnorm=True)
        stage_blocks.append(sb)
        
        current_anchor_in_ch = anchor_out_ch

out = img
for i, blk in enumerate(stage_blocks):
    out = blk(out)
    print(f"EfficientNet stage {i} →", out.shape)