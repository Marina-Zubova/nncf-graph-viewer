# Examples

These examples show how the library works on several models: a tiny test model, a synthetic shared-Constant model, ResNet-18 and TinyLlama.

## Prerequisites

1.  **Python 3.10 or newer.**
2.  **Graphviz** (the `dot` program):
    - Windows: install from https://graphviz.org/download/ and tick "Add Graphviz to the system PATH" in the installer (or add its `bin` folder to PATH manually).
    - macOS: `brew install graphviz`
    - Linux: `sudo apt install graphviz`

    Check that it works: `dot -V` should print a version.

3.  **Clone the repository and install the project in a virtual environment:**

        git clone https://github.com/Marina-Zubova/nncf-graph-viewer.git
        cd nncf-graph-viewer
        python -m venv .venv
        .venv\Scripts\Activate.ps1        # Windows PowerShell
        source .venv/bin/activate       # macOS / Linux
        python -m pip install -e ".[dev,export]"

    Python dependencies are declared in `pyproject.toml`:

    | Group    | Packages                                                            | Needed for                                  |
    | -------- | ------------------------------------------------------------------- | ------------------------------------------- |
    | core     | `openvino`, `graphviz` (Python wrapper)                             | the library and CLI                         |
    | `dev`    | `pytest`, `pytest-cov`                                              | running the tests                           |
    | `export` | `optimum[openvino]` (pulls in PyTorch and transformers, several GB) | exporting ResNet-18 and TinyLlama in step 1 |

    If you only want the tiny model, `python -m pip install -e ".[dev]"` is enough.

    Run all commands below from the repository root with the virtual environment active.

## Step 1: Prepare the models

| Command                                          | What it prepares                                      | Time                            |
| ------------------------------------------------ | ----------------------------------------------------- | ------------------------------- |
| `python examples/01_prepare_models.py`           | all three models below                                | several minutes, ~2 GB download |
| `python examples/01_prepare_models.py tiny`      | tiny test model (6 operations)                        | seconds                         |
| `python examples/01_prepare_models.py shared`    | synthetic model with a shared Constant (5 operations) | seconds                         |
| `python examples/01_prepare_models.py resnet18`  | ResNet-18 CNN                                         | about a minute                  |
| `python examples/01_prepare_models.py tinyllama` | TinyLlama-1.1B-Chat                                   | several minutes, ~2 GB download |

## Step 2: Run the examples

| Command                                                             | What it runs                                     |
| ------------------------------------------------------------------- | ------------------------------------------------ |
| `python examples/02_run_examples.py`                                | every example whose model was prepared in step 1 |
| `python examples/02_run_examples.py tiny-highlight`                 | one example, by name                             |
| `python examples/02_run_examples.py tiny-plain tiny-hide-constants` | several examples, by name                        |

For each example the script prints its purpose, the measured node and edge counts, a check
against the expected counts (`OK` or `MISMATCH`), and how to read the picture. SVG files are
written to `examples/output/`.

## Available examples

| Example                         | Model              | Shows                                                                             | Nodes / edges before -> after |
| ------------------------------- | ------------------ | --------------------------------------------------------------------------------- | ----------------------------- |
| `tiny-plain`                    | tiny               | ports, shapes and dtypes on edges, no passes                                      | 6 / 5 -> 6 / 5                |
| `tiny-hide-constants`           | tiny               | Constant hiding, attributes keyed by input port                                   | 6 / 5 -> 4 / 3                |
| `tiny-highlight`                | tiny               | two passes in order, red border on node `mm`                                      | 6 / 5 -> 4 / 3                |
| `shared-constant`               | shared (synthetic) | one Constant used by two operations: `(shared: <id>)` on both                     | 5 / 5 -> 4 / 3                |
| `resnet18-plain`                | ResNet-18          | a real CNN without passes                                                         | 158 / 165 -> 158 / 165        |
| `resnet18-hide-constants`       | ResNet-18          | Constant hiding on a real model                                                   | 158 / 165 -> 114 / 121        |
| `tinyllama-hide-constants-fast` | TinyLlama          | large graph, fast layout; real shared Constants (search the SVG for `shared: 49`) | 3168 / 3741 -> 1911 / 2429    |

The TinyLlama example uses `--fast-layout` because the default Graphviz layout did not
finish within 120 s on this graph. The fast layout renders in roughly 6-10 s, with straighter
edges and more crossings.
