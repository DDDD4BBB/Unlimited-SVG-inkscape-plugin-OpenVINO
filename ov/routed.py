"""Fuse indexed expert projections for single-token decode on Intel GPU."""
from pathlib import Path
import numpy as np
import openvino as ov
from openvino import opset16 as op


class Routed(ov.Op):
    def __init__(self, args):
        super().__init__(self, args)

    def validate_and_infer_types(self) -> None:
        k = self.get_input_shape(0)[-1]
        n = {1280:896, 896:1280}[k]
        # The OpenCL kernel uses contiguous, fixed-size rows without padding.
        shapes = [[6,1,1,k], [6]]
        types = [ov.Type.f16, ov.Type.f16]
        if self.get_input_size() == 3:
            shapes.append([64,n,k])
            types.append(ov.Type.f16)
        elif self.get_input_size() == 4:
            shapes.extend([[64,n,k//128,64], [64,n,k//128,1]])
            types.extend([ov.Type.u8, ov.Type.f16])
        elif self.get_input_size() == 5:
            shapes.extend([[64,n,1,k], [64,n,1,1], [64,n,1,1]])
            types.extend([ov.Type.u8, ov.Type.f16, ov.Type.u8])
        else:
            raise ValueError("Unsupported routed projection")
        for i, shape in enumerate(shapes):
            if list(self.get_input_shape(i)) != shape or self.get_input_element_type(i) != types[i]:
                raise ValueError(f"Routed input {i} must be {shape} {types[i]}")
        self.set_output_type(0, ov.Type.f16, ov.PartialShape([6,1,1,n]))

    def clone_with_new_inputs(self, args):
        return Routed(args)


class GateUp(ov.Op):
    def __init__(self, args):
        super().__init__(self, args)

    def validate_and_infer_types(self) -> None:
        if self.get_input_size() not in (4, 8) or list(self.get_input_shape(0)) != [6,1,1,1280]:
            raise ValueError("Invalid GateUp inputs")
        self.set_output_type(0, ov.Type.f16, ov.PartialShape([6,1,1,896]))

    def clone_with_new_inputs(self, args):
        return GateUp(args)


def configure(core: ov.Core, mode: str):
    if mode.startswith("gate_"):
        core.set_property("GPU", {"CONFIG_FILE":str(Path(__file__).with_name(mode+".xml"))})
        return
    count = {"fp16":3, "int4":4, "int8":5}[mode]
    core.set_property("GPU", {"CONFIG_FILE":str(Path(__file__).with_name(f"routed{count}.xml"))})


def sources(node):
    if node.get_type_name() == "Gather":
        yield node
    else:
        for edge in node.input_values():
            yield from sources(edge.get_node())


def fuse(graph: ov.Model, mode: str) -> ov.Model:
    combine = mode.startswith("gate_")
    mode = "int8" if mode == "gate_xmx" else mode.removeprefix("gate_")
    mats = [n for n in graph.get_ordered_ops() if "aten::bmm/MatMul" in n.friendly_name]
    assert len(mats) == 3
    if combine:
        gate, up, down = mats
        product = down.input_value(0).get_node()
        if (product.get_type_name() != "Multiply" or product.input_value(1) != up.output(0)
                or product.input_value(0).get_node().get_type_name() != "Swish"
                or product.input_value(0).get_node().input_value(0) != gate.output(0)
                or gate.input_value(0) != up.input_value(0)):
            raise ValueError("Expected SiLU(gate(x)) * up(x)")
    for mat in mats:
        k = mat.input_value(0).shape[-1]
        n = mat.output(0).shape[-1]
        assert list(mat.input_value(0).shape) == [6,1,k] and k*n == 1280*896
        gathers = list(sources(mat.input_value(1).get_node()))
        ids = gathers[0].input_value(1)
        assert all(g.input_value(1) == ids for g in gathers)
        x = op.reshape(op.convert(mat.input_value(0),"f16"),np.array([6,1,1,k]),False)
        args = [x.output(0), op.convert(ids,"f16").output(0)]
        if mode == "fp16":
            args.append(gathers[0].input_value(0).get_node().input_value(0))
        else:
            tables = [g.input_value(0) for g in gathers]
            args.extend([next(t for t in tables if t.shape[-1]>1),
                         next(t for t in tables if t.element_type == ov.Type.f16)])
            if mode == "int8":
                args.append(next(t for t in tables if t.shape[-1]==1 and t.element_type==ov.Type.u8))
        if combine and mat == gate:
            Routed(args)  # validate table shapes
            first, indices = args, ids
            continue
        if combine and mat == up:
            Routed(args)
            if indices != ids:
                raise ValueError("Inconsistent expert ids")
            y = GateUp(first + args[2:])
            mat = product
        else:
            y = Routed(args)
        result = op.reshape(op.convert(y,"f32"),np.array([6,1,n]),False)
        mat.output(0).replace(result.output(0))
    graph.validate_nodes_and_infer_types()
    return graph


if __name__ == "__main__":
    import sys
    from profile_decode import inputs, measure, block, Engine
    for mode in sys.argv[1:]:
        engine = Engine()
        configure(engine.core, mode)
        xs = inputs()
        base = "int8" if mode == "gate_xmx" else mode.removeprefix("gate_")
        graph = fuse(block(engine.core,base),mode)
        y = measure(engine,graph,xs,mode if mode.startswith("gate_") else "fused_"+mode)
        ref = engine.core.compile_model(block(engine.core,base),engine.device,{"INFERENCE_PRECISION_HINT":"f16"})
        expected = np.vstack([ref([x])[0] for x in xs])
        print("relative L2",np.linalg.norm(y-expected)/np.linalg.norm(expected))
        del graph,ref,engine
