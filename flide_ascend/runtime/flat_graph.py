"""Per-decoder, per-stream graph cache for a single packed token axis."""

import os
from threading import Lock

import torch

from .replay import discard_on_error


def plan(segments, rows, *, dynamic_tree=True):
    """Bucket independent streams by tokens and trees by document capacity."""
    n = segments.ends[-1]
    if not 0 < rows <= 512 or n > 65536:
        return None
    reads = max(8, 1 << (rows - 1).bit_length())
    if segments.parents:
        capacity = segments.tree_capacity() if dynamic_tree else None
        if capacity:
            return capacity.tokens, reads, capacity
        return n, reads, (tuple(segments.lengths), tuple(segments.parents))
    if segments.roots > 128 or max(segments.lengths) > 1024:
        return None
    # CANN needs positive sizes and a fixed number of states. Reserve one or
    # more isolated dummy sequences rather than extending the last real row.
    step = 128 if n <= 1024 else 512 if n <= 4096 else 1024
    required = n + segments.slots - segments.roots
    width = (required + step - 1) // step * step
    return (width, reads, ()) if width <= 32768 else None


class FlatGraph:
    def __init__(self, decoder):
        self.decoder = decoder
        self.enabled = os.getenv("FLIDE_ASCEND_FLAT_GRAPH") == "1"
        self.dynamic_tree = os.getenv("FLIDE_ASCEND_DYNAMIC_TREE") == "1"
        self.tree_replays = self.tree_updates = self.tree_metadata_bytes = 0
        self.capacity = (
            int(os.getenv("FLIDE_ASCEND_FLAT_GRAPH_CAPACITY", "4"))
            if self.enabled
            else 4
        )
        if not 1 <= self.capacity <= 32:
            raise ValueError("flat graph capacity must be between 1 and 32")
        self.graphs = {}
        self.lock = Lock()
        self.fallbacks = self.replays = self.pad_tokens = 0

    def __call__(self, fn, x, segments, reads):
        if not self.enabled:
            return fn(x, segments, reads)
        shape = plan(segments, len(reads), dynamic_tree=self.dynamic_tree)
        if (
            shape is None
            or self.decoder.training
            or not torch.is_inference_mode_enabled()
            or x.device.type != "npu"
        ):
            self.fallbacks += 1
            return fn(x, segments, reads)
        api = torch.npu
        with self.lock, api.device(x.device):
            stream = api.current_stream(x.device)
            return self._run(
                fn,
                x,
                segments,
                reads,
                shape,
                stream.npu_stream,
                lambda run: self._capture(api, stream, x.device, run),
            )

    @staticmethod
    def _capture(api, stream, device, run):
        side = api.Stream(device=device)
        side.wait_stream(stream)
        with api.stream(side):
            for _ in range(2):
                run()
        side.synchronize()
        graph = api.NPUGraph()
        with api.graph(graph, stream=side):
            result = run()

        def replay():
            graph.replay()
            return result

        return replay

    def _run(self, fn, x, segments, reads, shape, stream, capture):
        key = (x.device, stream, x.dtype, x.shape[1:], shape, segments.slots)
        entry = self.graphs.get(key)
        if entry is None and len(self.graphs) >= self.capacity:
            self.fallbacks += 1
            return fn(x, segments, reads)
        width, rows, tree = shape
        dynamic = hasattr(tree, "tokens")
        signature = (tuple(segments.lengths), tuple(segments.parents))
        changed = entry is None
        if entry is None:
            static = x.new_zeros((width, *x.shape[1:]))
            indices = reads.new_zeros(rows)
            if dynamic:
                layout = segments.tree_bucket(tree)
            elif tree:
                layout = segments
            else:
                layout = segments.bucket(width)
            layout.staged_signature = signature
        else:
            static, indices, layout, replay = entry
            changed = layout.staged_signature != signature
            if changed:
                with discard_on_error(self.graphs, key):
                    if dynamic:
                        layout.clear_stale(static, segments)
                        layout.load(segments)
                    else:
                        layout.stage(segments)
                    layout.staged_signature = signature
        if dynamic:
            layout.copy_inputs(static, x, segments)
            reads = layout.mapping.index_select(0, reads)
        else:
            static[: len(x)].copy_(x)
            static[len(x) :].zero_()
        indices[: len(reads)].copy_(reads)
        indices[len(reads) :].zero_()
        if entry is None:

            def run():
                # Warmup-derived offsets and masks must not survive capture.
                if dynamic or not tree:
                    layout.offsets.clear()
                layout.masks.clear()
                return fn(static, layout, indices)

            replay = capture(run)
        with discard_on_error(self.graphs, key):
            out = replay()[: len(reads)].clone()
        if entry is None:
            self.graphs[key] = static, indices, layout, replay
        if dynamic and changed:
            self.tree_updates += 1
            self.tree_metadata_bytes += layout.storage.nbytes + layout.sizes.nbytes
        self.tree_replays += int(dynamic)
        self.replays += 1
        self.pad_tokens += width - len(x)
        return out
