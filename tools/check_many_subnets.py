import torch
from models.anchors import build_resnet_stage_blocks
from models.stitched_backbone import StitchedBackbone

# Config
input_size = 64  # new upscaled CIFAR
batch_size = 8
canonical_channels = [64, 128, 256, 512]

# Fake CIFAR batch
x = torch.randn(batch_size, 3, input_size, input_size)

# Build anchor StageBlocks
stages, meta = build_resnet_stage_blocks('resnet18', canonical_channels, device='cpu')

# Create stitched backbone
backbone = StitchedBackbone(stages, canonical_channels, debug=True)

# Forward pass
out = backbone(x, training=False)
print("Output shape:", out.shape)
