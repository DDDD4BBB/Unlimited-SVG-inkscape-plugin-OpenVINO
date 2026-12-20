"""Export one layer at a time so conversion fits in 32 GB RAM."""
import argparse
import shutil
import sys

import numpy as np
import openvino as ov
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from export_moe import SparseBlock, ROOT

sys.path.insert(0, str(ROOT / "python"))
from infer_hf import check_snapshot, MODEL

DEST = ROOT / "artifacts/full"


def norm(x, weight):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight


class Layer(nn.Module):
    def __init__(self, f, i, decode):
        super().__init__()
        prefix = f"model.layers.{i}."
        for name in ("input_layernorm", "post_attention_layernorm",
                     "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
            self.register_buffer(name.split(".")[-1], f.get_tensor(prefix + name + ".weight").float())
        self.decode = decode
        self.moe = None
        if i:
            base = prefix + "mlp."
            weights = {k[len(base):]: f.get_tensor(k).float().numpy()
                       for k in f.keys() if k.startswith(base)}
            self.moe = SparseBlock(weights, decode, rounded=True)
        else:
            for name in ("gate_proj", "up_proj", "down_proj"):
                self.register_buffer(name, f.get_tensor(prefix + "mlp." + name + ".weight").float())

    def forward(self, x, cos, sin, past_k=None, past_v=None):
        h = norm(x, self.input_layernorm)

        def project(w):
            return F.linear(h, w).view(1, -1, 10, 128).transpose(1, 2)

        def rotate(y):
            return y * cos + torch.cat((-y[..., 64:], y[..., :64]), -1) * sin

        q, k, v = rotate(project(self.q_proj)), rotate(project(self.k_proj)), project(self.v_proj)
        if self.decode:
            k = torch.cat((past_k, k.half()), 2)
            v = torch.cat((past_v, v.half()), 2)
        a = F.scaled_dot_product_attention(q, k.float(), v.float(), is_causal=not self.decode)
        x = x + F.linear(a.transpose(1, 2).reshape(-1, 1280), self.o_proj)
        h = norm(x, self.post_attention_layernorm)
        if self.moe is None:
            m = F.linear(F.silu(F.linear(h, self.gate_proj)) * F.linear(h, self.up_proj), self.down_proj)
        else:
            m = self.moe(h)[0]
        return x + m, k.half(), v.half()


class Head(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.register_buffer("weight", f.get_tensor("lm_head.weight").float())
        self.register_buffer("scale", f.get_tensor("model.norm.weight").float())

    def forward(self, x):
        return F.linear(norm(x, self.scale), self.weight)


def save(module, name, args, inputs, outputs):
    shapes = [list(t.shape) for t in args]
    for shape in shapes[3:]:
        shape[2] = -1
    trace = torch.jit.trace(module.eval(), tuple(args), check_trace=False)
    m = ov.convert_model(trace, input=shapes)
    for ports, names in ((m.inputs, inputs), (m.outputs, outputs)):
        for p, label in zip(ports, names, strict=True):
            p.get_tensor().set_names({label})
    ov.save_model(m, DEST / (name + ".xml"))
    print(name, [str(p.partial_shape) for p in m.inputs], [str(p.partial_shape) for p in m.outputs])


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    check_snapshot()
    DEST.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(5)
    with safe_open(next(MODEL.glob("*.safetensors")), framework="pt") as f:
        for name in ("image_newline", "view_seperator", "embed_tokens.weight"):
            np.save(DEST / (name + ".npy"), f.get_tensor("model." + name).half().numpy())
        shutil.copyfile(MODEL / "tokenizer.json", DEST / "tokenizer.json")
        save(Head(f), "head", [torch.zeros(1, 1280)], ["x"], ["logits"])
        for i in range(12):
            for decode, n in ((True, 1), (False, 1060)):
                name = ("decode" if decode else "prefix") + str(i)
                if (DEST / (name + ".xml")).exists() and not args.force:
                    continue
                inputs = ["x", "cos", "sin"]
                tensors = [torch.randn(n, 1280), torch.ones(n, 128), torch.zeros(n, 128)]
                if decode:
                    tensors.extend(torch.zeros(1, 10, 8, 128, dtype=torch.float16) for _ in range(2))
                    inputs.extend(["past_k", "past_v"])
                save(Layer(f, i, decode), name, tensors, inputs, ["y", "k", "v"])


if __name__ == "__main__":
    main()
