from abc import ABC, abstractmethod

from nncf_graph_viewer.graph import Graph


class TransformationPass(ABC):
    """One step that changes how a Graph is displayed.

    A pass modifies the graph it receives in place and returns it. The pipeline
    copies the graph once before running passes, so the original is untouched.
    A pass must only use the Graph API, never OpenVINO or Graphviz objects.
    """

    @abstractmethod
    def apply(self, graph: Graph) -> Graph:
        ...