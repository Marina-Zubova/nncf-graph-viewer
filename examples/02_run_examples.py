"""Run the example visualizations and check them against the expected graph sizes.

Usage:
    python examples/02_run_examples.py                 # run all examples whose model exists
    python examples/02_run_examples.py tiny-highlight  # run one by name

Each example prints its purpose, the measured result, a check against the expected
node/edge counts, and how to interpret the picture. SVGs go to examples/output/.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

from nncf_graph_viewer.api import visualize
from nncf_graph_viewer.errors import GraphViewerError
from nncf_graph_viewer.passes.pipeline import PassSpec

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"
OUTPUT = HERE / "output"

HIDE = PassSpec("hide-constants")


@dataclass
class Example:
    name: str
    model_key: str                    # name accepted by 01_prepare_models.py
    model: Path
    passes: list[PassSpec]
    purpose: str
    expected: tuple[int, int, int, int]   # nodes/edges before, nodes/edges after
    interpretation: str
    fast_layout: bool = False


EXAMPLES = [
    Example(
        "tiny-plain", "tiny", MODELS / "tiny.xml", [],
        purpose="Baseline: parse a 6-operation model and render it with no passes.",
        expected=(6, 5, 6, 5),
        interpretation="Constants (yellow) are separate nodes. Every edge shows its output and "
                       "input port (out 0 -> in 1), shape and dtype; MatMul's weights arrive on in 1.",
    ),
    Example(
        "tiny-hide-constants", "tiny", MODELS / "tiny.xml", [HIDE],
        purpose="Constant hiding: Constants disappear, their dtype and shape move to the consumer.",
        expected=(6, 5, 4, 3),
        interpretation="2 Constants and their 2 edges are gone. MatMul shows [1]: f32[768, 1024] and "
                       "Add shows [1]: f32[1, 1024]; the key is the original input port. Each Constant "
                       "had one consumer, so there is no (shared: ...) marker.",
    ),
    Example(
        "tiny-highlight", "tiny", MODELS / "tiny.xml",
        [HIDE, PassSpec("highlight-nodes", {"node_names": ["mm"]})],
        purpose="Pipeline: two passes run in the given order; highlighting works through "
                "visualization metadata.",
        expected=(6, 5, 4, 3),
        interpretation="Same graph as tiny-hide-constants, but the node named 'mm' has a red border. "
                       "Other nodes are unchanged.",
    ),
        Example(
        "shared-constant", "shared", MODELS / "shared.xml", [HIDE],
        purpose="Shared Constant: one Constant feeding two operations.",
        expected=(5, 5, 4, 3),
        interpretation="Constant 'w' is hidden together with its two edges. Both MatMuls show "
                       "'[1]: f32[64, 64] (shared: <id>)' with the same id, so you can see they use "
                       "the same weights. The data path input -> mm1 -> mm2 -> output is unchanged.",
    ),
    Example(
        "resnet18-plain", "resnet18", MODELS / "resnet18" / "openvino_model.xml", [],
        purpose="A real CNN (ResNet-18, fp16 export) rendered without passes.",
        expected=(158, 165, 158, 165),
        interpretation="Weights and biases appear as many separate Constant nodes, which makes "
                       "the picture wide and hard to follow.",
    ),
    Example(
        "resnet18-hide-constants", "resnet18", MODELS / "resnet18" / "openvino_model.xml", [HIDE],
        purpose="Constant hiding on a real model.",
        expected=(158, 165, 114, 121),
        interpretation="44 Constants and 44 edges removed (one edge each, so none are shared); the "
                       "graph is more compact and the data path is easier to follow. Convert nodes "
                       "from the fp16 export stay visible.",
    ),
    Example(
        "tinyllama-hide-constants-fast", "tinyllama",
        MODELS / "tinyllama" / "openvino_model.xml", [HIDE], fast_layout=True,
        purpose="A large graph (3,168 nodes). Fast layout makes Graphviz finish.",
        expected=(3168, 3741, 1911, 2429),
        interpretation="1,257 nodes but 1,312 edges are removed, so some Constants have more than one "
                       "outgoing edge; look for (shared: <id>) markers. Default layout did not finish "
                       "within 120 s on this graph (see scripts/compare_layout.py); fast layout renders "
                       "in about 6-10 s at the cost of straighter edges and more crossings.",
    ),
]


def run(example: Example) -> bool:
    print(f"\n=== {example.name} ===\nPurpose: {example.purpose}")
    if not example.model.exists():
        print(f"SKIPPED: {example.model} not found. "
              f"Run: python examples/01_prepare_models.py {example.model_key}")
        return True
    OUTPUT.mkdir(exist_ok=True)
    out = OUTPUT / f"{example.name}.svg"
    try:
        r = visualize(example.model, out, example.passes, fast_layout=example.fast_layout)
    except GraphViewerError as exc:
        print(f"FAILED: {exc}")
        return False
    got = (r.nodes_before, r.edges_before, r.nodes_after, r.edges_after)
    ok = got == example.expected
    print(f"Result:  {got[0]} nodes / {got[1]} edges -> {got[2]} / {got[3]}  "
          f"(load {r.load_seconds:.2f}s, passes {r.transform_seconds:.2f}s, render {r.render_seconds:.2f}s)")
    print(f"Check:   {'OK' if ok else f'MISMATCH, expected {example.expected}'}")
    print(f"Read it: {example.interpretation}\nOutput:  {out}")
    return ok


def main() -> int:
    names = sys.argv[1:]
    selected = [e for e in EXAMPLES if not names or e.name in names]
    if names and len(selected) != len(names):
        print("unknown example. Available:", ", ".join(e.name for e in EXAMPLES))
        return 2
    results = [run(e) for e in selected]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())