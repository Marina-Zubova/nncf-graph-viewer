from pathlib import Path

from nncf_graph_viewer.errors import ModelLoadError
from nncf_graph_viewer.parsers.base import ModelParser
from nncf_graph_viewer.parsers.openvino_parser import OpenVINOParser

# a dict for 
# To support a new format: write a ModelParser subclass and add one line here.
_PARSERS: dict[str, type[ModelParser]] = {
    ".xml": OpenVINOParser,
}

# looks at the file extension and looks it up in the _PARSERS dict to find relevant model parser 
def get_parser(path: str | Path) -> ModelParser:
    suffix = Path(path).suffix.lower()
    try:
        return _PARSERS[suffix]()
    except KeyError:
        supported = ", ".join(sorted(_PARSERS))
        raise ModelLoadError(
            f"Unsupported model format '{suffix}'. Supported: {supported}"
        ) from None