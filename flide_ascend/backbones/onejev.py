"""OneJev text inference with Qwen3.5."""
from __future__ import annotations

import os
from copy import copy, deepcopy
from inspect import signature

import torch
from flide.backbones.base import Backbone
from flide.formats.base import FINAL
from packaging.version import Version
from transformers import __version__ as transformers_version

from ..runtime.execution import Execution, wide_plan
from ..runtime.flat_graph import FlatGraph
from ..runtime.prefill import Prefill
from ..runtime.sessions import PagedText
from .flat import fits_flat, flat_forward
from .fused import install as install_fused
from .gdn import ChunkGatedDelta, enable_prefill, keep_float_residuals, native_flat
from .projections import prepare
from .segments import fits_tree, plain_jobs
from .vision import ImageTower, forward_images, positions


def branch_groups(prefix, lengths, adaptive=False):
    """Choose bounded suffix batches and their execution order on the host."""
    n = len(lengths)
    width = max(lengths)
    size = max(1, min(16, 2**20 // max(1, width * (prefix + width))))
    fixed = [(i, min(i + size, n)) for i in range(0, n, size)]
    if adaptive == "wide":
        order, groups = wide_plan(prefix, lengths, limit_padding=True)
        # Short requests already fit large batches. Avoid splitting them
        # solely for less padding, but never exceed the larger KV budget.
        if len(groups) > len(fixed) and min(n, size) * (prefix + width) <= 32768:
            return None, fixed
        return order, groups
    if not adaptive or len(fixed) == 1:
        return None, fixed
    # Longest first: later branches can raise neither the padded width nor
    # the capacity of a batch. Limit extra padding to 1/8 of useful tokens.
    order = sorted(range(n), key=lengths.__getitem__, reverse=True)
    groups = []
    start = 0
    while start < n:
        width = lengths[order[start]]
        end, useful = start + 1, width
        while end < min(n, start + 16):
            count = end + 1 - start
            tokens = count * (prefix + width)
            useful += lengths[order[end]]
            if tokens > 16384 or width * tokens > 2**20 or 8 * count * width > 9 * useful:
                break
            end += 1
        groups.append((start, end))
        start = end
    if len(groups) >= len(fixed):
        return None, fixed
    return order, groups


def fork_prefix(prefix, count, device, *, terminal):
    """Share immutable KV storage. Give every branch its own recurrent state."""
    from transformers.cache_utils import DynamicLayer, LinearAttentionLayer

    if count < 1:
        raise ValueError("expected at least one branch")
    child = copy(prefix)
    child.layers = []
    index = torch.zeros(count, device=device, dtype=torch.long) if count > 1 else None
    for layer in prefix.layers:
        if type(layer) is DynamicLayer:
            state = copy(layer)
            # Standard DynamicLayer.update replaces K/V via cat. Fused
            # terminal attention reads just row zero and never appends.
            if not terminal and layer.is_initialized:
                state.keys = layer.keys.expand(count, -1, -1, -1)
                state.values = layer.values.expand(count, -1, -1, -1)
        elif type(layer) is LinearAttentionLayer and count > 1:
            # Reorder into owned storage once, avoiding an intermediate
            # clone of every large recurrent tensor.
            memo = {
                id(x): x.index_select(0, index)
                for states in (layer.conv_states, layer.recurrent_states)
                for x in states.values() if x is not None
            }
            state = deepcopy(layer, memo)
        else:
            state = deepcopy(layer)
            if count > 1:
                state.reorder_cache(index)
        child.layers.append(state)
    if terminal:
        child._ascend_terminal = {}
    return child


class Qwen35(PagedText, Backbone):
    """Batch short branches and fork the cached prefix for longer requests."""


    @classmethod
    def load(cls, model_dir: str, device: str, dtype: str = "bfloat16"):
        from flide.backbones.load import build, load_into
        from transformers import AutoConfig, Qwen3_5ForCausalLM

        source = AutoConfig.from_pretrained(model_dir, local_files_only=True)
        config = source.get_text_config()
        config._attn_implementation = "eager"
        # Read safetensors on the host, then move only the text decoder and its tied output head to Ascend.
        cpu = torch.device("cpu")
        bare = source.architectures in (["Qwen3_5TextModel"], ["Qwen3_5Model"])
        if bare:
            from transformers import Qwen3_5TextModel
        model = build(Qwen3_5TextModel if bare else Qwen3_5ForCausalLM, config, cpu, getattr(torch, dtype))
        # Text-only decision checkpoints may save the bare decoder (no model. prefix).
        rules = ([(r"^(?:model\.)?(?:language_model\.)", ""), (r"^model\.", "")] if bare else [(r"^model\.language_model\.", "model.")])
        load_into(model, model_dir, cpu, key_map=rules,
                  skip=("model.visual.", "visual.", "mtp."))
        backend = cls(model.to(device).eval())
        if getattr(source, "vision_config", None) is not None and hasattr(source, "image_token_id"):
            backend.images = ImageTower(model_dir, source, backend.device, backend.dtype)
        return backend

    def __init__(self, model):
        self.images = None
        self.model = model
        self.lm = getattr(model, "model", model)
        enable_prefill(self.lm)
        self.fused = install_fused(self.lm)
        keep_float_residuals(self.lm)
        self.flat_triton = os.getenv("FLIDE_ASCEND_PACKED_TRITON") == "1"
        self.flat_graph = FlatGraph(self.lm)
        self.prefill = Prefill(self.lm)
        auto = "1" if native_flat(self.lm) and not self.fused else "0"
        self.documents = os.getenv("FLIDE_ASCEND_DOCUMENT_BATCH", auto) == "1"
        self.flat = os.getenv("FLIDE_ASCEND_TEXT_FLAT", auto) == "1"
        if self.flat or self.documents:
            prepare(self.lm)
        # Keep the same routing while regression temporarily disables replay.
        self._fork_short_prefixes = self.fused and not self.prefill.enabled
        self._cache_arg = "cache" if "cache" in signature(self.lm.forward).parameters else "past_key_values"
        first = next(model.parameters())
        # Older Qwen3.5 implementations only advance cached convolution state
        # correctly for one token at a time.
        self._multi_token = Version(transformers_version) >= Version("5.20.2")
        self.direct_single_limit = 0
        mode = os.getenv("FLIDE_ASCEND_ADAPTIVE_FORKS")
        self.adaptive_forks = "wide" if mode == "wide" else mode == "1"
        self.session_states = self._multi_token
        chunk = os.getenv("FLIDE_ASCEND_CHUNK_PREFILL")
        self.chunk_prefill = self._multi_token and (
            chunk == "1" or (chunk == "auto" and any(
                isinstance(getattr(block, "linear_attn", None), ChunkGatedDelta)
                for block in self.lm.layers
            ))
        )
        self.device, self.dtype = first.device, first.dtype
        self.num_layers = self.lm.config.num_hidden_layers

    def shared_decoder(self, private):
        """Clone module state for an eager offline pass, sharing immutable weights."""
        if self.prefill.enabled or self.flat_graph.enabled or self.model.training:
            raise ValueError("requires eager inference")
        memo = {id(p): p for p in self.model.parameters() if id(p) not in private}
        other = copy(self)
        other.model = deepcopy(self.model, memo)
        other.lm = getattr(other.model, "model", other.model)
        other.prefill = Prefill(other.lm)
        other.flat_graph = FlatGraph(other.lm)
        return other

    def vision_positions(self, ids, vision):
        if self.images is None:
            raise ValueError("this checkpoint has no image tower")
        return positions(list(ids), vision, self.images.cfg.spatial_merge_size, self.images.image_id)

    def output_head(self):
        head = self.model.get_output_embeddings()
        if head is None:
            raise ValueError("bare Qwen3.5 decoder requires a separate decision head")
        return head.weight, head.bias

    def branch_cache(self, prefix, count, last):
        from transformers.cache_utils import DynamicCache

        if self.fused or (type(prefix) is DynamicCache and not getattr(prefix, "offloading", False)):
            return fork_prefix(prefix, count, self.device, terminal=self.fused)
        cache = prefix if last else deepcopy(prefix)
        if count > 1:
            cache.reorder_cache(torch.zeros(count, device=self.device, dtype=torch.long))
        return cache

    def _sequence(self, ids, cache=None):
        result = self.lm(input_ids=ids[None], use_cache=True, **{self._cache_arg: cache})
        return result.last_hidden_state[0], result.get("cache", result.get("past_key_values"))

    def _prefix(self, ids, consume, width=1024):
        # Keep only the cache and requested rows between causal chunks.
        cache = None
        chunks = ids.split(width) if self.chunk_prefill and len(ids) > width else (ids,)
        for index, chunk in enumerate(chunks):
            if index and cache is None:
                raise RuntimeError("missing GDN cache between prefix chunks")
            hidden, cache = self._sequence(chunk, cache)
            consume(hidden)
            del hidden
        return cache

    @torch.inference_mode()
    def forward(self, batch, pad_to: int | None = None) -> dict:
        if not batch.reads:
            return {}
        if set(batch.reads) != {FINAL}:
            raise ValueError("Ascend Qwen3.5 reads the decoder's final normalized states")
        if batch.vision:
            return {FINAL: forward_images(self, batch, Execution(batch))}
        if (batch.media or batch.embeds is not None or batch.pos3 is not None
                or any(job.offset or job.blocks or job.prefix_two_way or job.segments for job in batch.jobs)):
            raise ValueError("Ascend Qwen3.5 currently takes text-only requests")

        layout = Execution(batch)
        if batch.ctx is not None:
            return {FINAL: self.session_forward(batch, layout)}
        # No cache boundary or padding for an independent next-token decision.
        if (batch.n_jobs == batch.n_branches == 1
                and batch.n_tokens <= max(512, self.direct_single_limit)):
            return {FINAL: self.prefill(batch.input_ids[None], reads=batch.reads[FINAL])}
        short = (self.flat and plain_jobs(batch) and fits_flat(batch, 512)
                 and all(len(j.suffixes) <= 4 or len(j.prefix)<128 for j in batch.jobs))
        if short or (self.documents and fits_tree(batch)):
            embeds = self.lm.get_input_embeddings()(batch.input_ids)
            return {FINAL: flat_forward(self.lm, layout, embeds, tree=not short, use_triton=self.flat_triton, graph=self.flat_graph)}
        output_rows = layout.readout()
        for j, job in enumerate(batch.jobs):
            (lo, hi), = layout.prefix[j]
            branches = layout.branches(j, batch.input_ids)
            # For short prompts a single batched prefill costs fewer launches than
            # splitting the prefix and materializing a cache for every question.
            count = len(job.suffixes)
            prefix_ids = batch.input_ids[lo:hi]
            share_prefix = self._fork_short_prefixes and count > 1 and hi - lo >= 128
            if not share_prefix and 0 < count <= 4 and hi - lo + max(map(len, job.suffixes)) <= 512:
                rows = [torch.cat((prefix_ids, ids)) for ids in branches]
                ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
                states = self.prefill(ids)
                output_rows.prefix(states[0, :hi - lo])
                output_rows.suffixes(h[hi - lo:len(row)] for h, row in zip(states, rows))
                del states
                continue
            prefix_cache = self._prefix(prefix_ids, lambda h: output_rows.prefix(h, chunk=True))
            if self._multi_token and count > 1 and hasattr(prefix_cache, "reorder_cache"):
                # Share immutable prefix KV and copy convolution and recurrent
                # states. Right padding cannot affect earlier causal outputs.
                order, groups = branch_groups(hi - lo, list(map(len, job.suffixes)), self.adaptive_forks)
                if order is not None:
                    output_rows.reorder_suffixes(order)
                    branches = [branches[i] for i in order]
                for start, stop in groups:
                    rows = branches[start:stop]
                    cache = self.branch_cache(prefix_cache, len(rows), stop == count)
                    ids = rows[0][None] if len(rows) == 1 else torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
                    states = self.lm(input_ids=ids, use_cache=True,
                                     **{self._cache_arg: cache}).last_hidden_state
                    output_rows.suffixes(h[:len(row)] for h, row in zip(states, rows))
                    del states, cache
                del prefix_cache
                continue
            for index, ids in enumerate(branches):
                cache = prefix_cache if index == count - 1 else deepcopy(prefix_cache)
                for piece in (ids,) if self._multi_token else ids.split(1):
                    hidden, cache = self._sequence(piece, cache)
                    output_rows.suffix(hidden, chunk=True)
                    del hidden
                del cache
            del prefix_cache
        return {FINAL: output_rows.finish()}
