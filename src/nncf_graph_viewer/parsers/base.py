from abc import ABC, abstractmethod
from pathlib import Path

from nncf_graph_viewer.graph import Graph


class ModelParser(ABC):
    @abstractmethod
    def parse(self, path: Path) -> Graph:
        """Load the model file and convert it into a Graph."""