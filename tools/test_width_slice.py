# tools/test_width_slice.py
import torch
from models.anchors import build_resnet_stage_blocks
from models.stitched_backbone import StitchedBackbone

canonical = [64,128,256,512]
stage_lists, _ = build_resnet_stage_blocks("resnet18", canonical, device='cpu')

sb = StitchedBackbone(stage_lists, canonical, debug=True, safe_mode=True)

img = torch.randn(1,3,224,224)

out_full = sb(img, selection=[0,0,0,0], width_mult=[1.0,1.0,1.0,1.0])
out_half = sb(img, selection=[0,0,0,0], width_mult=[0.5,0.5,0.5,0.5])

print("out_full:", out_full.shape)
print("out_half:", out_half.shape)
