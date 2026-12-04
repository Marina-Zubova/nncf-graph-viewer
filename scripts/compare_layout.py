import subprocess
import sys
import time

CHILD = """
import sys, time
from nncf_graph_viewer.parsers.openvino_parser import OpenVINOParser as P
from nncf_graph_viewer.passes.hide_constants import HideConstantsPass as H
from nncf_graph_viewer.renderer import GraphvizRenderer as R

model, fast, out = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
g = H().apply(P().parse(model))
t = time.perf_counter()
R(fast_layout=fast).render(g, out)
print(f"{g.num_nodes} nodes, {g.num_edges} edges, render {time.perf_counter() - t:.1f}s")
"""


def run(model: str, fast: bool, limit_s: int) -> str:
    out = f"cmp_{int(fast)}.svg"
    proc = subprocess.Popen(
        [sys.executable, "-c", CHILD, model, str(int(fast)), out],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        stdout, _ = proc.communicate(timeout=limit_s)
        return stdout.strip()
    except subprocess.TimeoutExpired:
        # kill the Python process and the dot process it started (Windows)
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        return f"did not finish within {limit_s}s"


if __name__ == "__main__":
    model = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    for fast in [False, True]:
        print(f"fast_layout={fast}: {run(model, fast, limit)}")
     