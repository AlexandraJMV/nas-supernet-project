# models/elastic_wrapper.py
import torch
import torch.nn as nn
from typing import Optional

def slice_channels(tensor: torch.Tensor, out_ch: int) -> torch.Tensor:
    """
    Return left-most `out_ch` channels of `tensor`.
    Assumes shape (B, C, H, W).
    """
    if out_ch >= tensor.shape[1]:
        return tensor
    return tensor[:, :out_ch, ...].contiguous()

class ElasticAdapter(nn.Module):
    """
    Wrap a 1x1 conv adapter so it can return a sliced subset of channels for width_mult < 1.
    The full weight tensor is kept; slicing is done on the activation outputs.
    """

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        assert isinstance(conv, nn.Conv2d)
        # accept kernel_size either tuple or int
        k = conv.kernel_size
        assert k == (1,1) or k == 1
        self.conv = conv

    def forward(self, x: torch.Tensor, out_channels: Optional[int] = None) -> torch.Tensor:
        """
        x -> conv(x) -> optionally slice to out_channels
        If out_channels is None or >= conv.out_channels -> return full conv output.
        """
        y = self.conv(x)
        if out_channels is None:
            return y
        if out_channels >= y.shape[1]:
            return y
        return y[:, :out_channels, ...].contiguous()

def compute_out_channels(base_ch: int, width_mult: float) -> int:
    """
    Compute number of output channels for a given base channel count and width multiplier.
    Conservative floor/round choice to avoid zero channels.
    """
    if width_mult is None:
        return base_ch
    if width_mult <= 0:
        raise ValueError("width_mult must be > 0")
    return max(1, int(base_ch * width_mult + 1e-6))
