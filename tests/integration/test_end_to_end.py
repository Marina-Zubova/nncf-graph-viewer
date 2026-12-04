import xml.etree.ElementTree as ET

import pytest

from nncf_graph_viewer.api import visualize
from nncf_graph_viewer.cli import main
from nncf_graph_viewer.errors import ModelLoadError
from nncf_graph_viewer.parsers.registry import get_parser
from nncf_graph_viewer.passes.pipeline import PassSpec


def test_api_without_passes(tiny_model_path, tmp_path):
    out = tmp_path / "a.svg"
    result = visualize(tiny_model_path, out)

    assert ET.fromstring(out.read_text(encoding="utf-8")).tag.endswith("svg")
    assert (result.nodes_before, result.edges_before) == (6, 5)
    assert (result.nodes_after, result.edges_after) == (6, 5)


def test_api_with_passes_shrinks_graph_and_marks_node(tiny_model_path, tmp_path):
    out = tmp_path / "b.svg"
    result = visualize(
        tiny_model_path, out,
        [PassSpec("hide-constants"), PassSpec("highlight-nodes", {"node_names": ["mm"]})],
    )

    assert (result.nodes_after, result.edges_after) == (4, 3)   # 2 Constants and their edges gone
    svg = out.read_text(encoding="utf-8")
    assert 'stroke="red"' in svg and "[1]: f32[768, 1024]" in svg


def test_cli_success(tiny_model_path, tmp_path, capsys):
    out = tmp_path / "c.svg"
    code = main(["--model", str(tiny_model_path), "--output", str(out),
                 "--passes", "hide-constants,highlight-nodes",
                 "--pass-option", "highlight-nodes.node_names=mm,add"])

    assert code == 0 and out.exists()
    assert "Saved" in capsys.readouterr().out
    assert out.read_text(encoding="utf-8").count('stroke="red"') == 2


def test_cli_unknown_pass_gives_clean_error(tiny_model_path, tmp_path, capsys):
    code = main(["--model", str(tiny_model_path), "--output", str(tmp_path / "x.svg"),
                 "--passes", "nope"])

    assert code == 1
    assert "Unknown pass 'nope'" in capsys.readouterr().err


def test_cli_missing_model_gives_clean_error(tmp_path, capsys):
    code = main(["--model", str(tmp_path / "missing.xml"), "--output", str(tmp_path / "x.svg")])

    assert code == 1 and "not found" in capsys.readouterr().err


def test_cli_option_for_unselected_pass_is_rejected(tiny_model_path, tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["--model", str(tiny_model_path), "--output", str(tmp_path / "x.svg"),
              "--pass-option", "highlight-nodes.node_names=mm"])
    assert exc.value.code == 2


def test_unsupported_extension_is_rejected(tmp_path):
    with pytest.raises(ModelLoadError):
        get_parser(tmp_path / "model.onnx")

def test_cli_fast_layout_flag(tiny_model_path, tmp_path):
    out = tmp_path / "f.svg"
    code = main(["--model", str(tiny_model_path), "--output", str(out), "--fast-layout"])

    assert code == 0 and out.exists()

def test_cli_tolerates_spaces_after_commas(tiny_model_path, tmp_path):
    out = tmp_path / "s.svg"
    code = main(["--model", str(tiny_model_path), "--output", str(out),
                 "--passes", "hide-constants, highlight-nodes",
                 "--pass-option", "highlight-nodes.node_names=mm, add"])

    assert code == 0
    assert out.read_text(encoding="utf-8").count('stroke="red"') == 2