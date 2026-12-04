from pathlib import Path

import openvino as ov

from nncf_graph_viewer.errors import ModelLoadError
from nncf_graph_viewer.graph import Edge, Graph, Node
from nncf_graph_viewer.parsers.base import ModelParser


def _to_shape(partial_shape) -> tuple[int | None, ...] | None:
    if partial_shape.rank.is_dynamic:
        return None  # for unknown dimensions  
    return tuple(d.get_length() if d.is_static else None for d in partial_shape)


class OpenVINOParser(ModelParser):
    def parse(self, path: Path) -> Graph:
        path = Path(path)
        if not path.is_file():
            raise ModelLoadError(f"Model file not found: {path}")
        if path.suffix != ".xml":
            raise ModelLoadError(f"Expected an OpenVINO .xml file, got: {path.name}")
        try:
            model = ov.Core().read_model(str(path)) # reads model file
        except Exception as exc:
            raise ModelLoadError(f"Could not read OpenVINO model {path}: {exc}") from exc

        ops = model.get_ordered_ops() # list of nodes in topological order
        graph = Graph()
        id_by_instance: dict[int, int] = {} # for node IDs

        for node_id, op in enumerate(ops): # creating nodes
            id_by_instance[op.get_instance_id()] = node_id
            graph.add_node(Node(node_id, op.get_friendly_name(), op.get_type_name()))

        for op in ops: # creating edges
            to_id = id_by_instance[op.get_instance_id()]
            for inp in op.inputs():
                source = inp.get_source_output()
                graph.add_edge(
                    Edge(
                        from_node=id_by_instance[source.get_node().get_instance_id()],
                        from_port=source.get_index(),
                        to_node=to_id,
                        to_port=inp.get_index(),
                        shape=_to_shape(source.get_partial_shape()),
                        dtype=source.get_element_type().get_type_name(),
                    )
                )
        return graph