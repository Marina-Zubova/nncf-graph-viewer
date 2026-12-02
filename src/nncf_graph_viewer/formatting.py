

def format_shape(shape: tuple[int | None, ...] | None, sep: str = ",") -> str:
    """Format a shape as [1,768]; unknown dimensions are shown as '?'."""
    if shape is None:
        return ""
    return "[" + sep.join("?" if d is None else str(d) for d in shape) + "]"