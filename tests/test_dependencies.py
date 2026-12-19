"""Keep the plugin's DSM ordered: entry point, then independent implementations."""

import ast
import csv
import sys
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

import flide_ascend


def dependency_graph():
    root = Path(flide_ascend.__file__).parent
    allowed = {
        "flide_ascend.backbones.segments": {"flide_ascend.backbones.tree_attention"},
        "flide_ascend.runtime.prefill": {"flide_ascend.runtime.replay"},
        "flide_ascend.runtime.audio_windows": {"flide_ascend.runtime.replay"},
        "flide_ascend.runtime.flat_graph": {"flide_ascend.runtime.replay"},
        "flide_ascend.kernels.packed_ops": {
            "flide_ascend.kernels.pointwise",
            "flide_ascend.kernels.attention_math",
        },
        "flide_ascend.kernels.attention": {"flide_ascend.kernels.packed_ops"},
        "flide_ascend.kernels.extra_ops": {"flide_ascend.kernels.pointwise"},
        "flide_ascend.kernels.delta": {"flide_ascend.kernels.extra_ops"},
        "flide_ascend.kernels.products": {"flide_ascend.kernels.extra_ops"},
        "flide_ascend.kernels.perf_ops": {
            "flide_ascend.kernels.pointwise",
            "flide_ascend.kernels.attention_math",
        },
        "flide_ascend.backbones.vision": {
            "flide_ascend.kernels.attention",
            "flide_ascend.kernels.extra_ops",
            "flide_ascend.kernels.perf_ops",
        },
        "flide_ascend.backbones.fused": {
            "flide_ascend.kernels.perf_ops",
            "flide_ascend.kernels.attention",
            "flide_ascend.kernels.pointwise",
        },
        "flide_ascend.backbones.gdn": {
            "flide_ascend.backbones.projections",
            "flide_ascend.kernels.extra_ops",
            "flide_ascend.kernels.perf_ops",
            "flide_ascend.kernels.pointwise",
            "flide_ascend.kernels.delta",
        },
        "flide_ascend.kernels.gemma_ops": {"flide_ascend.kernels.pointwise"},
        "flide_ascend.formats.audio": {"flide_ascend.precision"},
        "flide_ascend.precision": {"flide_ascend.backbones.gdn"},
        "flide_ascend.backbones.dense": {
            "flide_ascend.backbones.segments",
            "flide_ascend.backbones.gemma_flat",
            "flide_ascend.backbones.projections",
            "flide_ascend.backbones.fused",
            "flide_ascend.runtime.flat_graph",
            "flide_ascend.runtime.prefill",
            "flide_ascend.kernels.gemma_ops",
            "flide_ascend.runtime.execution",
            "flide_ascend.runtime.sessions",
        },
        "flide_ascend.backbones.gemma_flat": {
            "flide_ascend.backbones.projections", "flide_ascend.backbones.segments",
        },
        "flide_ascend.backbones.flat": {
            "flide_ascend.backbones.gdn", "flide_ascend.kernels.attention",
            "flide_ascend.backbones.projections", "flide_ascend.backbones.segments",
        },
        "flide_ascend.backbones.onejev": {
            "flide_ascend.backbones.segments",
            "flide_ascend.backbones.projections",
            "flide_ascend.backbones.flat",
            "flide_ascend.backbones.vision",
            "flide_ascend.backbones.fused",
            "flide_ascend.runtime.execution",
            "flide_ascend.runtime.sessions",
            "flide_ascend.backbones.gdn",
            "flide_ascend.runtime.flat_graph",
            "flide_ascend.runtime.prefill",
        },
        "flide_ascend.backbones.audio_jev_tiny": {
            "flide_ascend.backbones.projections",
            "flide_ascend.backbones.flat",
            "flide_ascend.runtime.audio_windows",
            "flide_ascend.backbones.fused",
            "flide_ascend.runtime.execution",
            "flide_ascend.backbones.gdn",
            "flide_ascend.runtime.flat_graph",
            "flide_ascend.runtime.prefill",
        },
        "flide_ascend.platform": {
            "flide_ascend.kernels.products",
            "flide_ascend.device",
            "flide_ascend.backbones.dense",
            "flide_ascend.backbones.audio_jev_tiny",
            "flide_ascend.backbones.onejev",
        },
    }
    graph = {}
    for source in sorted(root.rglob("*.py")):
        parts = source.relative_to(root).with_suffix("").parts
        module = ".".join(("flide_ascend", *parts))
        package = module.rpartition(".")[0]
        imports = set()
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = resolve_name("." * node.level + (node.module or ""), package)
                if node.module:
                    imports.add(base)
                else:
                    imports.update(f"{base}.{alias.name}" for alias in node.names)
        internal = {name for name in imports if name.split(".")[0] == "flide_ascend"}
        graph[module] = internal
        assert internal <= allowed.get(module, set()), (module, internal)
        if module != "flide_ascend.device":
            assert "torch_npu" not in imports, module
        else:
            assert not any(name.startswith("flide") for name in imports), module

    return graph


def test_plugin_dependency_direction():
    graph = dependency_graph()
    # Independent of the allowlist. Even explicitly allowed edges must remain acyclic.
    order = tuple(TopologicalSorter(graph).static_order())
    assert set(order) == set(graph)


if __name__ == "__main__":
    graph = dependency_graph()
    sorter = TopologicalSorter()
    for node, deps in graph.items():
        sorter.add(node, *sorted(deps))
    order = list(sorter.static_order())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["importer", *order])
    for node in order:
        writer.writerow([node, *(int(target in graph[node]) for target in order)])
