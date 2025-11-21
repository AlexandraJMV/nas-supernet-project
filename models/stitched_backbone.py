# models/stitched_backbone.py
import torch
import torch.nn as nn
from typing import List, Optional, Sequence
import random

class StitchedBackbone(nn.Module):
    """
    Compose stage candidates (lists of StageBlock) into a stitched backbone.
    Accepts per-stage width multipliers (width_mult) and selection vector.
    safe_mode: if True, auto-insert adapters on mismatch (existing behavior).
    """

    def __init__(self,
                 stage_candidates: List[List[nn.Module]],
                 canonical_channels: List[int],
                 debug: bool = False,
                 safe_mode: bool = False):
        super().__init__()
        assert isinstance(stage_candidates, list) and len(stage_candidates) > 0
        self.stage_candidates = stage_candidates
        self.num_stages = len(stage_candidates)
        assert len(canonical_channels) == self.num_stages
        self.canonical_channels = canonical_channels
        self.debug = debug
        self.safe_mode = safe_mode
        self._auto_adapters = nn.ModuleDict()

    def _normalize_width_mult(self, width_mult: Optional[Sequence[float]]) -> List[float]:
        if width_mult is None:
            return [1.0] * self.num_stages
        if isinstance(width_mult, (float, int)):
            return [float(width_mult)] * self.num_stages
        if isinstance(width_mult, (list, tuple)):
            if len(width_mult) == 1:
                return [float(width_mult[0])] * self.num_stages
            if len(width_mult) != self.num_stages:
                raise ValueError("width_mult length must be 1 or num_stages")
            return [float(w) for w in width_mult]
        raise ValueError("Unsupported width_mult type")

    def forward(self,
                x: torch.Tensor,
                selection: Optional[List[int]] = None,
                width_mult: Optional[Sequence[float]] = None,
                training: bool = False):
        """
        Forward through StageBlocks.
        training: if True, randomly sample selection and width_mult to avoid collapse.
        """
        if training:
            # Randomly select a candidate per stage
            selection = [random.randint(0, len(stage) - 1) for stage in self.stage_candidates]
            # Random width multipliers per stage
            wms = [random.uniform(0.5, 1.0) for _ in range(self.num_stages)]
        else:
            if selection is None:
                selection = [0] * self.num_stages
            wms = self._normalize_width_mult(width_mult)

        out = x
        for i, sel in enumerate(selection):
            block = self.stage_candidates[i][sel]
            wm = wms[i]
            if self.debug:
                print(f"[StitchedBackbone] Stage {i}: selected {sel}; width_mult={wm}")
            out = block(out, width_mult=wm)

            # enforce canonical channels with safe_mode fallback
            if out.dim() >= 2:
                ch = out.shape[1]
                expected = self.canonical_channels[i]
                if ch != expected:
                    if not self.safe_mode:
                        raise RuntimeError(f"Stage {i} produced {ch} channels but expected {expected}")
                    key = f"auto_adapter_s{i}"
                    if key not in self._auto_adapters:
                        conv = nn.Conv2d(ch, expected, kernel_size=1, bias=False)
                        with torch.no_grad():
                            conv.weight.zero_()
                            cmin = min(ch, expected)
                            for c in range(cmin):
                                conv.weight[c, c, 0, 0] = 1.0
                        self._auto_adapters[key] = conv.to(out.device)
                    out = self._auto_adapters[key](out)

        return out

    def instantiate_subnet(self, selection: List[int], width_mult: Optional[Sequence[float]] = None) -> nn.Module:
        if len(selection) != self.num_stages:
            raise ValueError("selection length mismatch")
        modules = []
        for i, sel in enumerate(selection):
            modules.append(self.stage_candidates[i][sel])
        return nn.Sequential(*modules)

    def summary(self) -> str:
        lines = []
        for i, lst in enumerate(self.stage_candidates):
            lines.append(f"Stage {i}: {len(lst)} candidates, canonical_out={self.canonical_channels[i]}")
        return "\n".join(lines)
