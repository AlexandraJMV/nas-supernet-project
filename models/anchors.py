# project/models/anchors.py
import torch
import torch.nn as nn
import timm
from models.stage_block import StageBlock
import torchvision.models as tv_models
# Only for anchor shape extraction: make strides 1 and remove maxpool
def patch_resnet_for_anchor(resnet_model: nn.Module):
    # patch conv1 + maxpool
    if hasattr(resnet_model, "conv1"):
        resnet_model.conv1 = nn.Conv2d(
            resnet_model.conv1.in_channels,
            resnet_model.conv1.out_channels,
            kernel_size=resnet_model.conv1.kernel_size,
            stride=1,  # keep stride 1
            padding=resnet_model.conv1.padding,
            bias=resnet_model.conv1.bias is not None
        )
    if hasattr(resnet_model, "maxpool"):
        resnet_model.maxpool = nn.Identity()
    
    # Patch layer strides to 1 (so residual shapes match)
    for layer in [resnet_model.layer2, resnet_model.layer3, resnet_model.layer4]:
        for block in layer:
            if hasattr(block, "conv1") and block.conv1.stride[0] > 1:
                block.conv1.stride = (1, 1)
            if hasattr(block, "downsample") and block.downsample is not None:
                # Make the downsample stride match conv1 stride
                for ds in block.downsample:
                    if isinstance(ds, nn.Conv2d) and ds.stride[0] > 1:
                        ds.stride = (1, 1)
    return resnet_model

# ---------------------------------------------------------
# 1. RESNET EXTRACTORS
# ---------------------------------------------------------
# anchors.py (add at the top, after imports)
def patch_resnet_stem(resnet_model):
    """Keep stem stride=1 and remove maxpool to preserve spatial resolution."""
    if hasattr(resnet_model, 'conv1'):
        resnet_model.conv1.stride = (1, 1)
    if hasattr(resnet_model, 'maxpool'):
        resnet_model.maxpool = nn.Identity()
    return resnet_model

def patch_resnet_stages(resnet_model):
    """Reduce stride in later stages to avoid over-downsampling."""
    for layer in [resnet_model.layer2, resnet_model.layer3, resnet_model.layer4]:
        for block in layer:
            if hasattr(block, 'conv1') and block.conv1.stride[0] > 1:
                block.conv1.stride = (1,1)
            # optionally use dilation to preserve receptive field
            if hasattr(block, 'conv2'):
                block.conv2.dilation = (2,2)
                block.conv2.padding = (2,2)
    return resnet_model



def load_resnet_from_timm_or_torch(name: str, pretrained=True):
    try:
        m = timm.create_model(name, pretrained=pretrained, features_only=False)
        if hasattr(m, 'conv1') and hasattr(m, 'layer1'):
            return m
    except Exception:
        pass
    # Fallback to torchvision
    if name.startswith("resnet"):
        idx = name.replace("resnet", "")
        if idx in ("18","34","50","101","152"):
            return getattr(tv_models, f"resnet{idx}")(pretrained=pretrained)
    raise RuntimeError(f"Could not load ResNet-like model named {name}")

def extract_resnet_stage_modules(resnet_model: nn.Module, device='cpu'):
    # Stage 0: Stem (conv1+bn+relu+maxpool) + Layer 1
    modules_stage0 = [resnet_model.conv1]
    if hasattr(resnet_model, 'bn1'): modules_stage0.append(resnet_model.bn1)
    if hasattr(resnet_model, 'relu'): modules_stage0.append(resnet_model.relu)
    if hasattr(resnet_model, 'maxpool'): modules_stage0.append(resnet_model.maxpool)
    modules_stage0.append(resnet_model.layer1)

    stage0 = nn.Sequential(*modules_stage0)
    stage1 = resnet_model.layer2
    stage2 = resnet_model.layer3
    stage3 = resnet_model.layer4

    return [stage0, stage1, stage2, stage3]

def build_resnet_stage_blocks(resnet_name: str, canonical_channels: list, device='cpu'):
    model = load_resnet_from_timm_or_torch(resnet_name, pretrained=True)
    model = patch_resnet_for_anchor(model).to(device).eval()

    stage_modules = extract_resnet_stage_modules(model, device=device)
    
    # Dummy forward to get anchor shapes
    with torch.no_grad():
        x = torch.randn(1, 3, 64, 64).to(device)
        shapes = []
        out = x
        for mod in stage_modules:
            out = mod(out)
            shapes.append(tuple(out.shape))
    
    stage_block_lists = []
    for k, (mod, shape) in enumerate(zip(stage_modules, shapes)):
        anchor_out = shape[1]
        
        # --- FIX: Input Channels Logic ---
        # Stage 0 input is Image (3).
        # Stage K input is Canonical[K-1].
        if k == 0:
            c_in = 3
        else:
            c_in = canonical_channels[k-1]
        
        c_out = canonical_channels[k]
        
        # Anchor actual input (for adapter internals)
        anchor_in_actual = 3 if k == 0 else shapes[k-1][1]

        sb = StageBlock(mod, 
                        canonical_in_ch=c_in, 
                        canonical_out_ch=c_out,
                        anchor_in_ch=anchor_in_actual,
                        anchor_out_ch=anchor_out,
                        use_groupnorm=True)
        stage_block_lists.append([sb])
        
    meta = {'anchor': resnet_name, 'shapes': shapes}
    return stage_block_lists, meta

# ---------------------------------------------------------
# 2. CONVNEXT EXTRACTORS
# ---------------------------------------------------------
def load_convnext_from_timm(name: str, pretrained=True):
    return timm.create_model(name, pretrained=pretrained, features_only=False)

def extract_convnext_stage_modules(convnext_model: nn.Module):
    children = dict(convnext_model.named_children())
    
    # Find Stem
    stem = children.get('stem')
    if stem is None: stem = children.get('patch_embed')
    
    # Find Stages
    stages = children.get('stages')
    
    # Fallback for different timm versions
    if stem is None or stages is None:
        if 'features' in children:
            feats = list(children['features'].children())
            stem = feats[0]
            stages = nn.Sequential(*feats[1:])
        else:
            raise RuntimeError("Could not find 'stem' or 'stages' in ConvNeXt")

    # Stage 0 = Stem + Block 0
    # Check if stages[0] has .blocks or is the block itself
    s0_main = stages[0]
    if hasattr(s0_main, 'blocks'):
        # It's a ConvNeXtStage wrapper, keep it whole to preserve downsample logic if any
        pass
    
    stage0 = nn.Sequential(stem, s0_main)
    
    # Stages 1, 2, 3
    res = [stage0]
    for i in range(1, 4):
        if i < len(stages):
            res.append(stages[i])
        else:
            res.append(nn.Identity()) 
            
    return res

# ---------------------------------------------------------
# 3. EFFICIENTNET EXTRACTORS
# ---------------------------------------------------------
def load_efficientnet_from_timm(name: str, pretrained=True):
    return timm.create_model(name, pretrained=pretrained, features_only=False)

def extract_efficientnet_stage_modules(eff_model: nn.Module):
    # 1. Locate blocks
    blocks = None
    if hasattr(eff_model, 'blocks'): blocks = eff_model.blocks
    elif hasattr(eff_model, 'features'): blocks = eff_model.features
    
    if blocks is None: raise RuntimeError("No 'blocks' found in EfficientNet")

    # Flatten
    all_blocks = []
    if isinstance(blocks, (nn.Sequential, nn.ModuleList, list)):
        for b in blocks:
            if isinstance(b, (nn.Sequential, nn.ModuleList, list)):
                for sub_b in b: all_blocks.append(sub_b)
            else:
                all_blocks.append(b)

    # 2. Group by stride > 1 (Resolution reduction)
    # Start with Stem
    start_layers = []
    if hasattr(eff_model, 'conv_stem'): start_layers.append(eff_model.conv_stem)
    if hasattr(eff_model, 'bn1'): start_layers.append(eff_model.bn1)
    if hasattr(eff_model, 'act1'): start_layers.append(eff_model.act1)

    current_stage = list(start_layers)
    stages = []

    for blk in all_blocks:
        is_downsample = False
        for m in blk.modules():
            if isinstance(m, nn.Conv2d) and getattr(m, 'stride', (1,1))[0] > 1:
                is_downsample = True
                break
        
        if is_downsample and len(current_stage) > 0:
            stages.append(nn.Sequential(*current_stage))
            current_stage = []
        current_stage.append(blk)
    
    if current_stage: stages.append(nn.Sequential(*current_stage))

    # 3. Force exactly 4 stages
    while len(stages) > 4:
        last = stages.pop()
        second_last = stages.pop()
        stages.append(nn.Sequential(second_last, last))
    while len(stages) < 4:
        stages.append(nn.Identity())

    return stages