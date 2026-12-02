from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from nncf_graph_viewer.graph import Graph
from nncf_graph_viewer.passes.base import TransformationPass
from nncf_graph_viewer.passes.registry import create_pass


@dataclass
class PassSpec:  # one shared description for CLI and Python API of what passes to run
    name: str
    options: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True


class Pipeline:
    def __init__(self, passes: Sequence[TransformationPass]) -> None:
        self._passes = list(passes)

    # builds each pass object, skips disabled specs, keeps the order 
    @classmethod
    def from_specs(cls, specs: Sequence[PassSpec]) -> "Pipeline":
        return cls([create_pass(s.name, **s.options) for s in specs if s.enabled])

    def run(self, graph: Graph) -> Graph:
        working = graph.copy()          # the only copy, the input graph is never modified
        for transformation_pass in self._passes:
            working = transformation_pass.apply(working)
        return working