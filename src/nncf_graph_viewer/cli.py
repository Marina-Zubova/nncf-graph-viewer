import argparse
import sys
from collections.abc import Sequence

from nncf_graph_viewer.api import visualize
from nncf_graph_viewer.errors import GraphViewerError
from nncf_graph_viewer.passes.pipeline import PassSpec
from nncf_graph_viewer.passes.registry import available_passes


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="nncf-graph-viewer",
        description="Render a neural network graph as SVG, with optional transformation passes.",
    )
    p.add_argument("--model", required=True, help="path to the model (.xml for OpenVINO)")
    p.add_argument("--output", required=True, help="path of the SVG file to write")
    p.add_argument(
        "--passes", default="",
        help=f"comma-separated passes, applied in this order, e.g. hide-constants,highlight-nodes "
             f"(quote the value if it contains spaces). Available: {', '.join(available_passes())}",
    )
    p.add_argument(
        "--pass-option", action="append", default=[], metavar="PASS.KEY=V1,V2",
        help="option for a pass, e.g. highlight-nodes.node_names=mm,add (repeatable). "
             "Values are comma-separated lists; quote the value if it contains spaces.",
    )
    p.add_argument("--fast-layout", action="store_true",
               help="reduce layout effort so very large graphs render in seconds (straighter edges, more crossings)")

    return p


def _parse_pass_options(items: list[str], selected: list[str], parser: argparse.ArgumentParser) -> dict[str, dict]:
    options: dict[str, dict] = {}
    for item in items:
        key, eq, value = item.partition("=")
        name, dot, option = key.partition(".")
        if not eq or not dot or not option:
            parser.error(f"invalid --pass-option '{item}', expected PASS.KEY=V1,V2")
        if name not in selected:
            parser.error(f"--pass-option refers to '{name}', which is not in --passes")
        options.setdefault(name, {})[option] = [v.strip() for v in value.split(",") if v.strip()]
    return options


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    names = [n.strip() for n in args.passes.split(",") if n.strip()]
    options = _parse_pass_options(args.pass_option, names, parser)
    specs = [PassSpec(name, options.get(name, {})) for name in names]

    try:
        result = visualize(args.model, args.output, specs, fast_layout=args.fast_layout)
    except GraphViewerError as exc:        # expected failures: clean message, no traceback
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Saved {args.output}: {result.nodes_before} nodes / {result.edges_before} edges "
        f"-> {result.nodes_after} / {result.edges_after} after passes "
        f"(load {result.load_seconds:.2f}s, passes {result.transform_seconds:.2f}s, "
        f"render {result.render_seconds:.2f}s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())