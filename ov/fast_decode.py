"""Greedy-only full-vocabulary selection and optional INT8 FC compression."""
import numpy as np
import openvino as ov
from openvino import opset16 as op


def compress_fc(mat: ov.Node):
    source = mat.input_value(1).get_node()
    w = source.input_value(0).get_node().data
    rows, k = w.shape
    # Symmetric per group, streamed to keep the 129280-row head affordable.
    group = 64
    q = np.empty((rows,k//group,group), np.int8)
    scales = np.empty((rows,k//group,1), np.float16)
    for i in range(0,rows,1024):
        block = w[i:i+1024].reshape(-1,k//group,group).astype(np.float32)
        scale = np.max(np.abs(block),axis=-1,keepdims=True)/127
        scale[scale==0] = 1
        q[i:i+1024] = np.rint(block/scale)
        scales[i:i+1024] = scale
    unpack = op.multiply(op.convert(op.constant(q),"f32"),op.convert(op.constant(scales),"f32"))
    mat.input(1).replace_source_output(op.reshape(unpack,np.array([rows,k]),False).output(0))


def optimize_layer(graph: ov.Model):
    for n in graph.get_ordered_ops():
        if n.get_type_name() != "MatMul":
            continue
        name = n.input_value(1).get_node().friendly_name
        if name.startswith("self.moe.shared_") or name in {
                "self.gate_proj","self.up_proj","self.down_proj","self.q_proj","self.k_proj","self.v_proj","self.o_proj"}:
            compress_fc(n)


def combine_layer(graph: ov.Model, quant: bool):
    mats = {n.input_value(1).get_node().friendly_name:n
            for n in graph.get_ordered_ops() if n.get_type_name() == "MatMul"}
    for label, names in [
        ("AttentionQKV", ("self.q_proj","self.k_proj","self.v_proj")),
        ("SharedGateUp", ("self.moe.shared_gate","self.moe.shared_up")),
    ]:
        if names[0] not in mats:
            continue
        layers = [mats[name] for name in names]
        x = layers[0].input_value(0)
        if any(m.input_value(0) != x or m.get_attributes() !=
               dict(transpose_a=False, transpose_b=True) for m in layers):
            raise ValueError(f"Unexpected {label} layout")
        weights = [m.input_value(1).get_node().input_value(0).get_node().data for m in layers]
        linear = op.matmul(x,op.convert(op.constant(np.concatenate(weights)),"f32"),False,True,name=label)
        parts = op.split(linear,np.int64(1),len(layers))
        for i, m in enumerate(layers):
            m.output(0).replace(parts.output(i))
    if quant:
        for name in ("self.gate_proj","self.up_proj","self.down_proj"):
            if name in mats:
                compress_fc(mats[name])
    graph.validate_nodes_and_infer_types()


def greedy_head(head: ov.Model, quant: bool):
    mat = head.get_results()[0].input_value(0).get_node()
    if quant:
        compress_fc(mat)
    mat.set_friendly_name("LMHead")
    top = op.topk(mat,np.int32(1),1,"max","index",stable=True,name="Greedy")
    return [op.result(top.output(i)) for i in (0,1)]
