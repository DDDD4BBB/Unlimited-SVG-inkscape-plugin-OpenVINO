"""Convert the captured Unlimited-SVG block. Separate single-token and prefix graphs."""
import argparse
import json
from pathlib import Path

import numpy as np
import openvino as ov
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/moe"
IR = ROOT / "artifacts/moe"


class SparseBlock(nn.Module):
    def __init__(self, weights, decode: bool, rounded: bool = False):
        super().__init__()
        self.decode = decode
        self.rounded = rounded
        self.register_buffer("router", torch.from_numpy(weights["gate.weight"]))
        for name in ("gate", "up", "down"):
            key = name + "_proj.weight"
            self.register_buffer("shared_" + name, torch.from_numpy(weights["shared_experts." + key]))
            self.register_buffer(name, torch.from_numpy(np.stack([
                weights[f"experts.{i}.{key}"] for i in range(64)
            ])))

    def experts(self, x, gate, up, down):
        h = F.silu(torch.bmm(x, gate.transpose(1, 2))) * torch.bmm(x, up.transpose(1, 2))
        return torch.bmm(h, down.transpose(1, 2))

    def forward(self, x):
        logits = F.linear(x, self.router)
        if self.rounded:
            # GPU plugins may eliminate a BF16 -> FP32 cast pair.
            # Emulate BF16 spacing for normal router logits.
            scale = 2.0 ** (7 - torch.floor(torch.log2(logits.abs().clamp_min(2**-7))))
            logits = torch.round(logits * scale) / scale
        scores = logits.softmax(-1)
        coeff, ids = scores.topk(6, dim=-1)
        shared = F.linear(F.silu(F.linear(x, self.shared_gate)) * F.linear(x, self.shared_up),
                          self.shared_down)
        flat = ids.flatten()
        if self.decode:
            # Gather six weight matrices per projection before doing any expert matmul.
            routed = self.experts(x.expand(6, 1, -1), self.gate[flat],
                                  self.up[flat], self.down[flat]).view(1, 6, -1)
        else:
            # Rank tokens within each expert. Pack a rectangular batch up to the
            # busiest expert, without imposing a fixed per-expert capacity.
            mask = torch.zeros_like(scores).scatter(1, ids, 1.0)
            ranks = mask.cumsum(0)
            width = ranks[-1].max().long()
            slots = flat * width + ranks.gather(1, ids).long().flatten() - 1
            rows = torch.arange(x.shape[0]).repeat_interleave(6)
            order = torch.zeros(64 * width, dtype=torch.long).scatter(0, slots, rows)
            packed = x[order].view(64, -1, 1280)
            y = self.experts(packed, self.gate, self.up, self.down)
            routed = y.flatten(0, 1)[slots].view(-1, 6, 1280)
        return shared + (routed * coeff.unsqueeze(-1)).sum(1), ids.int(), coeff


def export(step: int, rounded: bool = False) -> None:
    meta = json.loads((DATA / "xpu.json").read_text(encoding="utf-8"))
    if (meta["norm"], meta["scale"], meta["activation"], meta["scoring"]) != (False, 1, "silu", "softmax"):
        raise ValueError("Unexpected routing or activation")
    sample = np.load(DATA / "0" / f"{step}.npz")["x"]
    block = SparseBlock(np.load(DATA / "weights.npz"), bool(step), rounded).eval()
    x = torch.from_numpy(sample)
    name = "decode" if step else "prefix"
    if rounded:
        name += "_rounded"
    print("Converting", name)
    graph = ov.convert_model(block, example_input=x, input=[list(x.shape)])
    for port, label in zip(graph.outputs, ("y", "ids", "coeff"), strict=True):
        port.get_tensor().set_names({label})
    IR.mkdir(exist_ok=True, parents=True)
    ov.save_model(graph, IR / f"{name}.xml", compress_to_fp16=True)
    print("Saved", name, len(graph.get_ops()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounded", action="store_true")
    parser.add_argument("graphs", nargs="*", default=["decode", "prefix"])
    args = parser.parse_args()
    for graph in args.graphs:
        export({"decode": 1, "prefix": 0}[graph], args.rounded)
