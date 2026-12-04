# nncf-graph-viewer

Visualize neural network computational graphs as SVG, with configurable transformation
passes (hide constants, highlight nodes). Pipeline: model loading -> framework-independent
graph -> transformation passes -> Graphviz rendering.

## Getting started

Requirements: Python 3.10+ and Graphviz (`dot` on PATH; check with `dot -V`).

    git clone https://github.com/Marina-Zubova/nncf-graph-viewer.git
    cd nncf-graph-viewer
    python -m venv .venv
    .venv\Scripts\Activate.ps1          # Windows; on Linux/macOS: source .venv/bin/activate
    python -m pip install -e ".[dev]"   # add ",export" to export ResNet-18 / TinyLlama

Dependencies are declared in `pyproject.toml` (`openvino`, `graphviz`; dev: `pytest`).

## Usage

**CLI**

    nncf-graph-viewer --model models/tiny.xml --output graph.svg
    nncf-graph-viewer --model models/tiny.xml --output out.svg \
        --passes hide-constants,highlight-nodes \
        --pass-option highlight-nodes.node_names=mm,add
    nncf-graph-viewer --model models/tinyllama/openvino_model.xml --output big.svg \
        --passes hide-constants --fast-layout

`--passes` lists passes in execution order. `--pass-option PASS.KEY=V1,V2` configures a pass
(values are comma-separated lists). `--fast-layout` reduces Graphviz layout effort for very
large graphs. Expected errors (unknown pass, missing file, unsupported format, missing `dot`)
print one `Error: ...` line and exit with code 1.

Separate pass names with commas and no spaces, or quote the whole value if you use spaces (--passes "hide-constants, highlight-nodes").

Any OpenVINO IR model (model.xml plus model.bin in the same folder) can be passed to --model; the examples below are only demos. Other formats (e.g. ONNX) need a new parser (see Extending).

**Python API**
from nncf_graph_viewer.api import visualize
from nncf_graph_viewer.passes.pipeline import PassSpec

    result = visualize(
        "models/tiny.xml", "out.svg",
        [PassSpec("hide-constants"), PassSpec("highlight-nodes", {"node_names": ["mm"]})],
    )
    print(result.nodes_after, result.render_seconds)

Passes: `hide-constants` (hides Constant nodes, shows `[port]: dtype[shape]` on consumers,
with `(shared: <id>)` when several distinct nodes use the same Constant) and
`highlight-nodes` (red border for nodes whose names are listed).

### Using your own OpenVINO model

1.  **Add the model.** Put the OpenVINO IR files (`model.xml` and `model.bin`, same name, same folder)
    somewhere on disk, e.g. `models/my_model/`. To export a Hugging Face model:

        optimum-cli export openvino --model <huggingface-model-name> --weight-format fp16 models/my_model

2.  **Visualize the original graph.**

    nncf-graph-viewer --model models/my_model/openvino_model.xml --output before.svg

3.  **Apply passes.** Hide constants and, optionally, highlight nodes by exact name:

        nncf-graph-viewer --model models/my_model/openvino_model.xml --output after.svg \
            --passes hide-constants,highlight-nodes \
            --pass-option highlight-nodes.node_names=<node_name>

    Node names must match exactly. To find them, open before.svg and read the name, or print them in Python with [n.node_name for n in graph.nodes()].

    Drop `highlight-nodes` and `--pass-option` if you only want to hide constants.

4.  **Get the results.** Open `before.svg` and `after.svg` in a browser. The terminal prints
    node and edge counts before and after the passes, and the time of each stage.

For large models (about a thousand nodes or more), add `--fast-layout` to the commands in steps 2 and 3,
otherwise Graphviz may not finish (see Performance).

## Examples

Models are not stored in the repository, so create them first, then run the examples:

    python examples/01_prepare_models.py                # all models (TinyLlama is a ~2 GB download)
    python examples/02_run_examples.py                  # run the examples, write SVGs

See `examples/README.md` for what each example shows. Generated SVGs are in `examples/output/`.

## Architecture

    model file -> parsers/ -> Graph -> passes/ (Pipeline) -> renderer.py -> SVG
                  (OpenVINO)  graph.py  hide-constants,        (Graphviz)
                                        highlight-nodes

- `graph.py`: `Node` (id, name, op type, attributes, `viz` metadata), frozen `Edge`
  (from/to node and port, shape, dtype), `Graph` with two adjacency tables.
- `parsers/`: `ModelParser` interface; `OpenVINOParser` is the only module importing openvino.
  `registry.py` maps file extension to parser.
- `passes/`: `TransformationPass` interface, decorator-based registry, `Pipeline`.
- `renderer.py`: the only module importing graphviz.
- `api.py` (library entry point, returns node/edge counts and stage timings), `cli.py` (thin wrapper).

## Design decisions

- Integer node IDs, separate from names (names can repeat). Ports live on edges, so
  Split->Add with two connections is represented correctly.
- Two adjacency tables (in/out edges per node): passes never scan all edges.
- Edges are frozen, so a graph copy shares them; only nodes are duplicated.
- Passes write visualization metadata (`node.viz`), the renderer reads it. Passes never
  touch Graphviz.
- The pipeline copies the graph once, then passes modify that copy in place: the original
  graph and model are never modified, and memory does not grow with the number of passes.
- Removal instead of "hidden" flags: the renderer stays simple, later passes never see hidden nodes.
- "Shared" means more than one distinct consumer node (confirmed with the task authors); a
  Constant feeding two ports of one node gets two attributes and no marker.
- Passes use a decorator registry; parsers use a plain extension dict (only one parser exists).

Complexity (from the code, not separately measured): add/lookup O(1); `remove_edge`
O(degree); `copy`, parsing O(nodes + edges); highlight O(nodes); hide-constants
O(constants + their edges). Graphviz layout is superlinear and is the bottleneck.

## Extending

- New pass: one file in `passes/` with a `TransformationPass` subclass and
  `@register_pass("name")`, plus one import line in `passes/__init__.py`.
- New model format (e.g. ONNX): a `ModelParser` subclass returning a `Graph`, plus one line
  in `parsers/registry.py`. Passes and renderer are unchanged.

## Testing

    python -m pytest -v

Unit tests (graph, passes, pipeline, renderer) use synthetic graphs without OpenVINO or
Graphviz-specific model files; integration tests cover the parser and end-to-end CLI/API runs.

## Performance

TinyLlama-1.1B-Chat-v1.0 (fp16 export), `--passes hide-constants --fast-layout`:

| Run | Load + graph | Passes (incl. 1 copy) | Render |
| --- | ------------ | --------------------- | ------ |
| 1   | 0.14 s       | 0.01 s                | 9.52 s |
| 2   | 0.15 s       | 0.01 s                | 6.17 s |
| 3   | 0.15 s       | 0.01 s                | 6.12 s |

Graph: 3,168 nodes / 3,741 edges, reduced to 1,911 / 2,429 by hide-constants. This is below
the ~5,000-node target mentioned in the task. ResNet-18: 158 / 165 -> 114 / 121, render
about 0.2-0.3 s.

Layout: on the 1,911-node graph the default Graphviz layout did not finish within 120 s
(also not within 600 s, nor 20 minutes in an earlier attempt). With `--fast-layout`
(`mclimit=0.1, nslimit=1, nslimit1=1, splines=false`) it renders in 6-10 s. Each of the
three layout settings alone did not finish (stopped manually). Compact edge labels gave no
measurable speedup and were removed. Render is about 97% of total time.

Environment: Windows 11 Home (10.0.26200), Intel Core i9-12900H (14 cores / 20 threads),
31.7 GB RAM, Python 3.14.6, OpenVINO 2026.4.1, Graphviz dot 16.1.2, python-graphviz 0.21.
Timings vary between runs; `dot` is single-threaded.

## Known limitations

- `--fast-layout` trades quality (straight edges, more crossings); on small graphs it can
  produce a skewed layout (seen on ResNet-18), so use it only for large graphs.
- fp16 exports contain Constant -> Convert chains: Constants are hidden, Converts stay.
- Sub-models of control-flow ops (If, Loop) are not parsed; bounded dynamic dimensions
  become `?`.
- Pass options from the CLI are lists of strings only; the parser is chosen by file
  extension only.
- `remove_node` is slow for nodes with thousands of edges. Edges cannot be highlighted
  (edges have no visualization metadata). Unknown op types get a default gray color.
- dtype names are OpenVINO's (`f32`), not `fp32` as in the task's pictures.

## Ideas for the optional pass (not implemented)

- Collapse Constant -> Convert chains into the consumer's attributes (simplest).
- Collapse repeated structures, e.g. TinyLlama's 22 identical decoder layers grouped by name
  prefix into one node or a Graphviz cluster. This would also fix the layout bottleneck. It
  needs a "merge nodes" operation on `Graph`.
- Subgraph extraction: keep only nodes within N hops of a chosen node.
