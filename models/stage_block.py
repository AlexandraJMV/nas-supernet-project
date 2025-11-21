# models/stage_block.py
import math
from typing import Optional, Tuple, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.elastic_wrapper import ElasticAdapter, compute_out_channels

# Utility: simple warning printer (could be replaced by logging)
def _warn(msg: str):
    print("[StageBlock WARNING]", msg)


def _conv_forward_sliced(conv: nn.Conv2d, x: torch.Tensor, out_ch: int, in_ch: Optional[int] = None) -> torch.Tensor:
    """
    Perform a conv forward using a sliced view of conv.weight and conv.bias.
    Slicing keeps the left-most channels.

    conv: nn.Conv2d original module
    x: input tensor with channels >= in_ch (or equal if in_ch is None)
    out_ch: desired output channels (<= conv.out_channels)
    in_ch: desired input channels (<= conv.in_channels); if None uses x.shape[1]
    """
    # Basic pre-checks
    if conv.groups != 1:
        # groups != 1 (e.g., depthwise) not supported in this simple slicer
        raise NotImplementedError("Grouped conv slicing not supported here")

    in_ch = x.shape[1] if in_ch is None else in_ch
    # slice weight: shape (out_channels, in_channels, kH, kW)
    w = conv.weight
    w_s = w[:out_ch, :in_ch, ...]
    b_s = conv.bias[:out_ch] if conv.bias is not None else None

    return F.conv2d(x, w_s, bias=b_s, stride=conv.stride, padding=conv.padding,
                    dilation=conv.dilation, groups=1)


def _bn_forward_sliced(bn: nn.BatchNorm2d, x: torch.Tensor, ch: int) -> torch.Tensor:
    """
    Run batchnorm on the first `ch` channels: use sliced weight/bias/running stats.
    """
    # slice parameters and running stats
    w = bn.weight[:ch] if bn.weight is not None else None
    b = bn.bias[:ch] if bn.bias is not None else None
    rm = bn.running_mean[:ch] if hasattr(bn, "running_mean") else None
    rv = bn.running_var[:ch] if hasattr(bn, "running_var") else None
    training = bn.training
    momentum = bn.momentum
    eps = bn.eps

    # F.batch_norm signature uses running_mean/var tensors
    return F.batch_norm(x, rm, rv, weight=w, bias=b, training=training, momentum=momentum, eps=eps)

def _find_first_conv_in(module: nn.Module) -> Optional[nn.Conv2d]:
    """
    Return the first nn.Conv2d instance found inside `module` (depth-first), or None.
    """
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            return m
    return None


def _run_module_with_slicing(module: nn.Module, x: torch.Tensor, width_mult: float) -> Tuple[torch.Tensor, int]:
    """
    Generic runner that traverses `module` and runs it while slicing Conv2d/BatchNorm2d
    weights according to width_mult. Returns (output_tensor, output_channels_used).

    Improvement: before calling a child submodule, detect the first Conv2d inside that child.
    If the current tensor has more channels than that conv expects, slice the tensor down
    to conv.in_channels so the child sees the expected channel count.
    """
    # current channel count tracker
    cur = x.shape[1]

    # If module is a container, iterate children in order
    if isinstance(module, (nn.Sequential, nn.ModuleList, nn.ModuleDict)):
        out = x
        for name, child in module.named_children():
            # Heuristic: if child expects fewer in-channels than out currently has, slice input
            first_conv = _find_first_conv_in(child)
            if first_conv is not None:
                expected_in = first_conv.in_channels
                if out.shape[1] > expected_in:
                    out = out[:, :expected_in, ...].contiguous()
            out, cur = _run_module_with_slicing(child, out, width_mult)
        return out, cur

    # For leaf Conv2d
    if isinstance(module, nn.Conv2d):
        # desired output channels
        out_ch = compute_out_channels(module.out_channels, width_mult)
        # desired input channels: take from current tensor (cap to module.in_channels)
        in_ch = min(cur, module.in_channels)
        if module.groups != 1:
            # fallback: run original conv (no slicing)
            if width_mult != 1.0:
                _warn(f"Encountered grouped/depthwise Conv2d (groups={module.groups}) in {module}; skipping slicing for this conv.")
            out = module(x)
            cur = out.shape[1]
            return out, cur
        # run sliced conv
        out = _conv_forward_sliced(module, x, out_ch, in_ch)
        cur = out.shape[1]
        return out, cur

    if isinstance(module, nn.BatchNorm2d):
        ch = cur
        out = _bn_forward_sliced(module, x, ch)
        return out, ch

    # Activations/pooling/dropout etc.
    if isinstance(module, (nn.ReLU, nn.ReLU6, nn.SiLU, nn.GELU, nn.Identity)):
        return module(x), cur
    if isinstance(module, (nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d)):
        return module(x), cur
    if isinstance(module, nn.Dropout):
        return module(x), cur

    # Flatten / Linear etc.
    if isinstance(module, nn.Flatten):
        return module(x), cur
    if isinstance(module, nn.Linear):
        out = module(x)
        return out, out.shape[1]

    # For modules with children (e.g., BasicBlock), iterate child modules in order but apply the
    # same input-slicing heuristic before each child.
    children = list(module.named_children())
    if children:
        out = x
        for name, child in children:
            first_conv = _find_first_conv_in(child)
            if first_conv is not None and out.shape[1] > first_conv.in_channels:
                out = out[:, : first_conv.in_channels, ...].contiguous()
            out, cur = _run_module_with_slicing(child, out, width_mult)
        return out, cur

    # Unknown leaf: try to call directly
    try:
        out = module(x)
        return out, out.shape[1] if out.dim() >= 2 else cur
    except Exception as e:
        raise RuntimeError(f"Failed to run module {module} with slicing runner: {e}")


class StageBlock(nn.Module):
    """
    StageBlock with Mode A elastic slicing at anchor internals.

    Behavior summary:
      - Input adapter (1x1) maps canonical_in_ch -> anchor_in_ch (full).
      - If width_mult != 1.0:
          * slice adapter activation to anchor_in_target channels (leftmost)
          * run anchor block via _run_module_with_slicing that slices conv weights & bn params
            where possible (groups==1). Some layers may be skipped (no slicing) with a warning.
          * result has anchor_out_target channels (<= anchor_out_ch)
      - Output adapter (1x1) maps anchor_out_ch (or sliced) -> canonical_out_ch (full).
      - Final output is **padded with zeros on channel axis** to canonical_out_ch if smaller.
    """

    def __init__(self,
                 block_module: nn.Module,
                 canonical_in_ch: int,
                 canonical_out_ch: int,
                 anchor_in_ch: int,
                 anchor_out_ch: int,
                 use_groupnorm: bool = True,
                 gn_groups: int = 8):
        super().__init__()

        # metadata
        self.canonical_in_ch = canonical_in_ch
        self.canonical_out_ch = canonical_out_ch
        self.anchor_in_ch = anchor_in_ch
        self.anchor_out_ch = anchor_out_ch

        # input adapter (canonical -> anchor_in_ch)
        if canonical_in_ch != anchor_in_ch:
            conv = nn.Conv2d(canonical_in_ch, anchor_in_ch, kernel_size=1, bias=False)
            self.input_adapter = ElasticAdapter(conv)
            if use_groupnorm:
                gn = max(1, min(gn_groups, anchor_in_ch // 2))
                self.input_norm = nn.GroupNorm(gn, anchor_in_ch)
            else:
                self.input_norm = nn.Identity()
        else:
            self.input_adapter = nn.Identity()
            self.input_norm = nn.Identity()

        # anchor block
        self.block = block_module

        # output adapter (anchor_out_ch -> canonical_out_ch)
        if anchor_out_ch != canonical_out_ch:
            conv_o = nn.Conv2d(anchor_out_ch, canonical_out_ch, kernel_size=1, bias=False)
            self.output_adapter = ElasticAdapter(conv_o)
            if use_groupnorm:
                gn = max(1, min(gn_groups, canonical_out_ch // 2))
                self.output_norm = nn.GroupNorm(gn, canonical_out_ch)
            else:
                self.output_norm = nn.Identity()
        else:
            self.output_adapter = nn.Identity()
            self.output_norm = nn.Identity()

        # init adapters
        self._init_adapters()

    def _init_adapters(self):
        def init_adapter(adapter):
            if isinstance(adapter, nn.Identity):
                return
            conv = getattr(adapter, "conv", adapter)
            if not isinstance(conv, nn.Conv2d):
                return
            with torch.no_grad():
                conv.weight.zero_()
                in_ch = conv.weight.shape[1]
                out_ch = conv.weight.shape[0]
                cmin = min(in_ch, out_ch)
                for c in range(cmin):
                    conv.weight[c, c, 0, 0] = 1.0
        try:
            init_adapter(self.input_adapter)
            init_adapter(self.output_adapter)
        except Exception:
            pass

    def forward(self, x, width_mult=1.0):
        # Input adapter
        out = self.input_adapter(x)
        out = self.input_norm(out)

        # Anchor block with width slicing
        try:
            out, _ = _run_module_with_slicing(self.block, out, width_mult)
        except NotImplementedError as e:
            _warn(f"Slicing not supported in block: {e}")
            out = self.block(out)  # fallback to full block forward

        # Output adapter
        out = self.output_adapter(out)
        out = self.output_norm(out)

        # Pad channels to canonical_out_ch if necessary
        c_out = out.shape[1]
        if c_out < self.canonical_out_ch:
            pad = self.canonical_out_ch - c_out
            pad_tensor = torch.zeros(
                (out.shape[0], pad, *out.shape[2:]),
                device=out.device, dtype=out.dtype
            )
            out = torch.cat([out, pad_tensor], dim=1)

        return out
