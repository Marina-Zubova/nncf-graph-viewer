class GraphViewerError(Exception): # for meaningful error messages in CLI
    """Base class for all errors raised by this package."""

class GraphError(GraphViewerError):  
    """Raised when the graph is built or modified incorrectly."""

class ModelLoadError(GraphViewerError):
    """Raised when a model file cannot be read or parsed."""

class RenderError(GraphViewerError):
    """Raised when the graph cannot be rendered or saved."""

class UnknownPassError(GraphViewerError):
    """Raised when a pass name is not registered."""

class PassConfigError(GraphViewerError):
    """Raised when a pass is given invalid options."""