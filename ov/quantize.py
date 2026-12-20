"""Weight-only compression of the three stacked expert tensors per MoE layer."""
import argparse
import numpy as np
import openvino as ov
from openvino import opset16 as op

from decoder_runtime import IR, ROOT

PROFILES = ("int8", "q8_0", "int4")
NAMES = ("self.moe.gate", "self.moe.up", "self.moe.down")


def quantize(weights: np.ndarray, mode: str):
    """Last dimension contiguous. GGML Q8_0 uses roundf (ties away from zero)."""
    group = {"int8": weights.shape[-1], "int4": 128, "q8_0": 32}[mode]
    w = weights.astype(np.float32).reshape(*weights.shape[:-1], -1, group)
    if mode == "int8":
        lo = np.minimum(w.min(-1, keepdims=True), 0)
        hi = np.maximum(w.max(-1, keepdims=True), 0)
        scale = (hi - lo) / 255
        scale[scale == 0] = 1
        zero = np.rint(-lo/scale).astype(np.uint8)
        q = np.clip(np.rint(w/scale) + zero, 0, 255).astype(np.uint8)
    else:
        bound = 127 if mode == "q8_0" else 7
        scale = np.max(np.abs(w), axis=-1, keepdims=True) / bound
        inv = np.divide(1., scale, where=scale != 0, out=np.zeros_like(scale))
        v = w * inv
        zero = None
        if mode == "q8_0":
            # Avoid rounding a value just below .5 up when adding .5 in float32.
            base = np.trunc(v)
            q = (base + np.sign(v) * (np.abs(v - base) >= .5)).astype(np.int8)
        else:
            codes = (np.rint(v) + 8).astype(np.uint8)
            q = codes[..., :64] | (codes[..., 64:] << 4)
    return q, scale.astype(np.float16), zero


def pack(weights, mode):
    parts = [quantize(block, mode) for block in np.split(weights, 8)]
    return [np.concatenate(a) if a[0] is not None else None for a in zip(*parts)]


def replace(target, packed, mode, decode):
    q, scale, zero = packed
    # In decode, keep codes compressed up to the dynamic selection of 6 experts.
    if decode:
        (edge,) = target.output(0).get_target_inputs()
        target = edge.get_node()
        assert target.get_type_name() == "Gather"
        ids = target.input_value(1)

    def select(data):
        node = op.constant(data)
        return op.gather(node, ids, np.int32(0)) if decode else node

    if mode == "int8" and not decode:
        # Preserve the asymmetric zero point while avoiding the slow u8 MatMul path.
        q = (q ^ np.uint8(128)).view(np.int8)
        zero = np.float16(128) - zero.astype(np.float16)
    data = select(q)
    if mode == "int4":
        lo = op.bitwise_and(data, np.uint8(15))
        hi = op.bitwise_right_shift(data, np.uint8(4))
        v = op.subtract(op.convert(op.concat([lo, hi], 3), "f32"), np.float32(8))
    else:
        v = op.convert(data, "f32")
        if zero is not None:
            v = (op.subtract if decode else op.add)(v, op.convert(select(zero), "f32"))
    y = op.multiply(v, op.convert(select(scale), "f32"))
    y = op.reshape(y, np.array(list(target.output(0).shape), np.int64), False)
    target.output(0).replace(y.output(0))


def compress(profile: str, layer: int):
    core = ov.Core()
    dest = ROOT / "artifacts" / profile
    dest.mkdir(exist_ok=True, parents=True)
    graphs = [core.read_model(IR / f"{stage}{layer}.xml") for stage in ("decode", "prefix")]
    ops = [{n.friendly_name: n for n in graph.get_ops()} for graph in graphs]
    for name in NAMES:
        a, b = [m[name] for m in ops]
        weights = a.input_value(0).get_node().data
        assert np.array_equal(weights, b.input_value(0).get_node().data)
        assert weights.shape[0] == 64 and weights.dtype == np.float16
        packed = pack(weights, profile)
        replace(a, packed, profile, True)
        replace(b, packed, profile, False)
        del packed, weights
    for stage, graph in zip(("decode", "prefix"), graphs):
        graph.validate_nodes_and_infer_types()
        ov.serialize(graph, dest / f"{stage}{layer}.xml")
    print(profile, layer, (dest / f"decode{layer}.bin").stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profiles", nargs="+", choices=PROFILES)
    parser.add_argument("--layers", type=int, nargs="+", default=range(1,12))
    args = parser.parse_args()
    for profile in args.profiles:
        for i in args.layers:
            compress(profile, i)
