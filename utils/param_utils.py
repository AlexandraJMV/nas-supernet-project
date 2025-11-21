# utils/param_utils.py
from typing import List
import torch

from models.elastic_wrapper import compute_out_channels

def count_params_for_config(stage_lists: List[List[torch.nn.Module]],
                            selection: List[int],
                            width_mult: List[float]) -> int:
    """
    Approximate parameter count for a given selection+widths.
    - Counts adapter params proportionally to sliced output channels (rows kept).
    - Counts anchor/block parameters fully (conservative).
    """
    total = 0
    for i, sel in enumerate(selection):
        sb = stage_lists[i][sel]
        # input adapter conv
        ia = sb.input_adapter
        if hasattr(ia, "conv"):
            conv = ia.conv
            out_ch, in_ch, _, _ = conv.weight.shape
            used_out = compute_out_channels(out_ch, width_mult[i])
            total += used_out * in_ch  # weights per row (1x1)
        # output adapter conv
        oa = sb.output_adapter
        if hasattr(oa, "conv"):
            conv2 = oa.conv
            out_ch2, in_ch2, _, _ = conv2.weight.shape
            # we keep full conv rows (prototype keeps canonical final), but count rows that would be used if sliced
            used_out2 = compute_out_channels(out_ch2, width_mult[i])
            total += used_out2 * in_ch2
        # anchor params counted fully
        for p in sb.block.parameters():
            total += p.numel()
    return int(total)
