# tools/test_stitched_backbone.py
import sys
import traceback
import torch

from models.anchors import (
    build_resnet_stage_blocks,
    load_convnext_from_timm,
    extract_convnext_stage_modules,
    load_efficientnet_from_timm,
    extract_efficientnet_stage_modules,
    # NOTE: build_convnext_stage_blocks or build_efficientnet may not exist as single-call helpers;
    # we'll build StageBlocks manually for convnext/efficientnet using StageBlock if needed.
)
from models.stage_block import StageBlock
from models.stitched_backbone import StitchedBackbone

canonical = [64, 128, 256, 512]
device = "cpu"

def smoke_resnet():
    stage_lists, meta = build_resnet_stage_blocks("resnet18", canonical, device=device)
    sb = StitchedBackbone(stage_lists, canonical, debug=True)
    img = torch.randn(1,3,224,224)
    out = sb(img, selection=[0,0,0,0])
    assert out.shape[1] == canonical[-1], f"ResNet final channels {out.shape[1]} != {canonical[-1]}"
    print("ResNet smoke OK:", out.shape)

def smoke_convnext():
    convnext = load_convnext_from_timm("convnext_tiny", pretrained=True)
    convnext_stages = extract_convnext_stage_modules(convnext)
    # build StageBlock wrappers similar to check_anchor_stages.py logic
    stage_blocks = []
    current_anchor_in_ch = 3
    dummy = torch.randn(1,3,224,224)
    with torch.no_grad():
        tmp = dummy
        for k, mod in enumerate(convnext_stages):
            tmp = mod(tmp)
            anchor_out_ch = tmp.shape[1]
            if k == 0:
                c_in = 3
            else:
                c_in = canonical[k-1]
            c_out = canonical[k]
            sb = StageBlock(mod, canonical_in_ch=c_in, canonical_out_ch=c_out,
                            anchor_in_ch=current_anchor_in_ch,
                            anchor_out_ch=anchor_out_ch, use_groupnorm=True)
            stage_blocks.append([sb])
            current_anchor_in_ch = anchor_out_ch

    sb = StitchedBackbone(stage_blocks, canonical, debug=True)
    img = torch.randn(1,3,224,224)
    out = sb(img, selection=[0,0,0,0])
    assert out.shape[1] == canonical[-1], f"ConvNeXt final channels {out.shape[1]} != {canonical[-1]}"
    print("ConvNeXt smoke OK:", out.shape)

def smoke_efficientnet():
    eff = load_efficientnet_from_timm("efficientnet_b0", pretrained=True)
    eff_stages = extract_efficientnet_stage_modules(eff)
    stage_blocks = []
    current_anchor_in_ch = 3
    dummy = torch.randn(1,3,224,224)
    with torch.no_grad():
        tmp = dummy
        for k, mod in enumerate(eff_stages):
            tmp = mod(tmp)
            anchor_out_ch = tmp.shape[1]
            if k == 0:
                c_in = 3
            else:
                c_in = canonical[k-1]
            c_out = canonical[k]
            sb = StageBlock(mod, canonical_in_ch=c_in, canonical_out_ch=c_out,
                            anchor_in_ch=current_anchor_in_ch,
                            anchor_out_ch=anchor_out_ch, use_groupnorm=True)
            stage_blocks.append([sb])
            current_anchor_in_ch = anchor_out_ch

    sb = StitchedBackbone(stage_blocks, canonical, debug=True)
    img = torch.randn(1,3,224,224)
    out = sb(img, selection=[0,0,0,0])
    assert out.shape[1] == canonical[-1], f"Eff final channels {out.shape[1]} != {canonical[-1]}"
    print("EfficientNet smoke OK:", out.shape)

def invalid_selection_test():
    stage_lists, _ = build_resnet_stage_blocks("resnet18", canonical, device=device)
    sb = StitchedBackbone(stage_lists, canonical, debug=False)
    img = torch.randn(1,3,224,224)
    try:
        _ = sb(img, selection=[10,0,0,0])  # invalid
    except IndexError:
        print("Invalid-selection test OK (raised IndexError)")
        return
    raise AssertionError("Invalid-selection did not raise IndexError")

def mixed_anchor_test():
    # Compose: stage0 from resnet, stage1 from convnext, stage2 from efficientnet, stage3 from resnet
    r_lists, _ = build_resnet_stage_blocks("resnet18", canonical, device=device)
    convnext = load_convnext_from_timm("convnext_tiny", pretrained=True)
    convnext_stages = extract_convnext_stage_modules(convnext)
    # build convnext StageBlocks (single candidate)
    conv_blocks = []
    current_anchor_in_ch = 3
    tmp = torch.randn(1,3,224,224)
    with torch.no_grad():
        for k, mod in enumerate(convnext_stages):
            tmp = mod(tmp)
            anchor_out_ch = tmp.shape[1]
            if k == 0:
                c_in = 3
            else:
                c_in = canonical[k-1]
            c_out = canonical[k]
            sb = StageBlock(mod, canonical_in_ch=c_in, canonical_out_ch=c_out,
                            anchor_in_ch=current_anchor_in_ch,
                            anchor_out_ch=anchor_out_ch, use_groupnorm=True)
            conv_blocks.append([sb])
            current_anchor_in_ch = anchor_out_ch

    eff = load_efficientnet_from_timm("efficientnet_b0", pretrained=True)
    eff_stages = extract_efficientnet_stage_modules(eff)
    eff_blocks = []
    current_anchor_in_ch = 3
    tmp = torch.randn(1,3,224,224)
    with torch.no_grad():
        for k, mod in enumerate(eff_stages):
            tmp = mod(tmp)
            anchor_out_ch = tmp.shape[1]
            if k == 0:
                c_in = 3
            else:
                c_in = canonical[k-1]
            c_out = canonical[k]
            sb = StageBlock(mod, canonical_in_ch=c_in, canonical_out_ch=c_out,
                            anchor_in_ch=current_anchor_in_ch,
                            anchor_out_ch=anchor_out_ch, use_groupnorm=True)
            eff_blocks.append([sb])
            current_anchor_in_ch = anchor_out_ch

    # Build mixed stage lists:
    mixed = [
        r_lists[0],       # stage0 candidates from resnet
        conv_blocks[1],   # stage1 from convnext
        eff_blocks[2],    # stage2 from efficientnet
        r_lists[3]        # stage3 from resnet
    ]
    sb = StitchedBackbone(mixed, canonical, debug=True, safe_mode=True)
    img = torch.randn(1,3,224,224)
    out = sb(img, selection=[0,0,0,0])
    assert out.shape[1] == canonical[-1], f"Mixed final channels {out.shape[1]} != {canonical[-1]}"
    print("Mixed-anchor test OK:", out.shape)

def main():
    try:
        print("Running ResNet smoke...")
        smoke_resnet()
        print("Running ConvNeXt smoke...")
        smoke_convnext()
        print("Running EfficientNet smoke...")
        smoke_efficientnet()
        print("Running invalid-selection test...")
        invalid_selection_test()
        print("Running mixed-anchor test (safe_mode=True)...")
        mixed_anchor_test()
    except Exception:
        traceback.print_exc()
        sys.exit(2)
    print("All stitched_backbone tests passed")
    sys.exit(0)

if __name__ == "__main__":
    main()
