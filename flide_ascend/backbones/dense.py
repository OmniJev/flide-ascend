"""Causal text-only reference path for dense Qwen, Llama and Gemma."""
import os
from copy import copy, deepcopy
from inspect import signature
from typing import ClassVar

import torch
from flide.backbones.base import Backbone
from flide.backbones.load import build, load_into
from flide.formats.base import FINAL

from ..runtime.execution import Execution, wide_plan
from ..runtime.flat_graph import FlatGraph
from ..runtime.prefill import Prefill
from ..runtime.sessions import PagedText
from .fused import gemma_masks
from .fused import install as install_fused
from .gemma_flat import gemma_flat
from .projections import prepare
from .segments import fits_tree


def fork_cache(cache, batch_size, device, last, *, terminal=False, views=None):
    """Dynamic layers append by concatenation. Share the read-only prefix views."""
    from transformers import cache_utils
    from transformers.cache_utils import (
        DynamicCache,
        DynamicLayer,
        DynamicSlidingWindowLayer,
    )
    dummy = getattr(cache_utils, "DummyLayer", None)

    if (type(cache) is DynamicCache and not getattr(cache, 'offloading', False)
            and all(type(layer) is dummy or type(layer) in (DynamicLayer, DynamicSlidingWindowLayer)
                    and (not layer.is_initialized or layer.keys.shape[0] == 1)
                    and isinstance(getattr(layer, 'cumulative_length', 0), int)
                    for layer in cache.layers)):
        branch = copy(cache)
        if terminal:
            # DecoderAttention reads row zero without calling cache.update.
            # Shared KV lookups live on the branch, never on the source cache.
            branch._ascend_terminal = {}
            return branch
        if views is not None and batch_size in views:
            branch.layers = [copy(layer) for layer in views[batch_size]]
            return branch
        branch.layers = [copy(layer) for layer in cache.layers]
        for layer in branch.layers:
            if type(layer) is dummy or not layer.is_initialized:  # Gemma shared-KV layers own no tensors.
                continue
            layer.keys = layer.keys.expand(batch_size, -1, -1, -1)
            layer.values = layer.values.expand(batch_size, -1, -1, -1)
        if views is not None:
            # Preserve unmodified metadata. DynamicLayer.update replaces K/V.
            views[batch_size] = [copy(layer) for layer in branch.layers]
        return branch
    branch = cache if last else deepcopy(cache)
    if batch_size > 1:
        branch.reorder_cache(torch.zeros(batch_size, device=device, dtype=torch.long))
    if terminal:
        branch._ascend_terminal = {}
    return branch


def suffix_groups(prefix, lengths, *, fork, wide=False):
    """Keep request order. Bound replicated KV tokens and padded attention scores."""
    if not wide or not fork:
        longest = max(lengths)
        width = prefix + longest
        queries = longest if fork else width
        size = max(1, min(8, 2**20 // (queries * width), 16384 // width))
        for first in range(0, len(lengths), size):
            yield first, min(first + size, len(lengths))
        return
    # A long outlier should constrain only its own batch. Count the cache
    # once per branch even when a terminal attention implementation shares it.
    first = 0
    while first < len(lengths):
        longest = 0
        stop = first
        while stop < min(len(lengths), first + 8):
            width = max(longest, lengths[stop])
            tokens = (stop - first + 1) * (prefix + width)
            if stop > first and (tokens > 32768 or width * tokens > 2**22):
                break
            longest = width
            stop += 1
        yield first, stop
        first = stop


class DenseText(PagedText, Backbone):
    architectures: ClassVar[dict[str, str]] = {
        'llama': 'LlamaForCausalLM',
        'gemma3': 'Gemma3ForCausalLM',
        'gemma3_text': 'Gemma3ForCausalLM',
        'qwen2': 'Qwen2ForCausalLM',
        'qwen3': 'Qwen3ForCausalLM',
        'gemma4': 'Gemma4ForCausalLM',
        'gemma4_text': 'Gemma4ForCausalLM',
    }

    @classmethod
    def load(cls, model_dir, device, dtype='bfloat16'):
        import transformers

        config = transformers.AutoConfig.from_pretrained(model_dir, local_files_only=True)
        arch = getattr(transformers, cls.architectures[config.model_type])
        text = config.get_text_config()
        if getattr(text, 'enable_moe_block', False) or getattr(text, 'use_bidirectional_attention', None) == 'all':
            raise ValueError('DenseText requires a dense causal decoder')
        gemma = text.model_type == 'gemma4_text'
        text._attn_implementation = 'sdpa' if gemma and os.getenv('FLIDE_ASCEND_GEMMA_SDPA', '0' if os.getenv('FLIDE_ASCEND_POINTWISE') == '1' else '1') == '1' else 'eager'
        cpu = torch.device('cpu')
        model = build(arch, text, cpu, getattr(torch, dtype))
        load_into(model, model_dir, cpu, key_map=[(r'^model\.language_model\.', 'model.')],
                  skip=('model.vision_tower.', 'model.audio_tower.', 'model.embed_vision.',
                        'model.embed_audio.', 'model.vision_embedder.', 'model.audio_embedder.',
                        'model.multi_modal_projector.'))
        return cls(model.to(device).eval())

    def __init__(self, model):
        self.model = model
        self.config = model.config
        self.num_layers = self.config.num_hidden_layers
        self.device, self.dtype = model.device, model.dtype
        self.cache_arg = 'cache' if 'cache' in signature(model.model.forward).parameters else 'past_key_values'
        self.min_prefix = 128
        self.gemma = self.config.model_type == 'gemma4_text'
        self.wide_forks = self.gemma and os.getenv('FLIDE_ASCEND_GEMMA_WIDE_FORKS') == '1'
        self.fused = self.gemma and install_fused(model.model, gemma=True)
        self.packed_gemma = (self.gemma and self.fused and not self.wide_forks
                             and os.getenv('FLIDE_ASCEND_PACKED_TRITON') == '1'
                             and os.getenv('FLIDE_ASCEND_FORK_TRITON') != '1')
        auto = "1" if (self.gemma and self.device.type == "npu"
                       and self.dtype in (torch.float16, torch.bfloat16)
                       and not self.wide_forks
                       and torch.npu.get_device_name(self.device.index).startswith("Ascend910B")) else "0"
        self.documents = self.gemma and os.getenv("FLIDE_ASCEND_DOCUMENT_BATCH", auto) == "1"
        self.flat = self.gemma and not self.fused and os.getenv("FLIDE_ASCEND_TEXT_FLAT", auto) == "1"
        self.flat_graph = FlatGraph(model.model)
        self.prefill = Prefill(model.model)
        self.prefill.enabled &= self.gemma
        self.gemma_triton = self.gemma and os.getenv('FLIDE_ASCEND_GEMMA_TRITON') == '1'
        if self.gemma_triton:
            from ..kernels.gemma_ops import install
            install(model.model)
        self.documents = self.documents and not self.fused and not self.gemma_triton
        if self.documents:
            prepare(self.model.model)
        self.logit_softcap = getattr(self.config, 'final_logit_softcapping', None)

    def _sequence(self, ids, cache=None):
        result = self.model.model(input_ids=ids[None], use_cache=True, **{self.cache_arg: cache})
        return result.last_hidden_state[0], result.get('cache', result.get('past_key_values'))

    def output_head(self):
        head = self.model.get_output_embeddings()
        return head.weight, head.bias

    @torch.inference_mode()
    def forward(self, batch, pad_to=None):
        if not batch.reads:
            return {}
        if (set(batch.reads) != {FINAL} or batch.vision or batch.media or batch.embeds is not None
                or batch.pos3 is not None
                or any(j.offset or j.blocks or j.prefix_two_way or j.segments for j in batch.jobs)):
            raise ValueError('DenseText handles final reads of causal text')
        layout = Execution(batch)
        if batch.ctx is not None:
            return {FINAL: self.session_forward(batch, layout)}
        if batch.n_jobs == batch.n_branches == 1:
            # The packed stream is already a single contiguous sequence.
            return {FINAL: self.prefill(batch.input_ids[None], reads=batch.reads[FINAL])}
        # Dense SDPA uses quadratic masks. Bound the physical stream, including
        # all branches, and keep the existing long-prefix and session routes.
        short_flat = (self.flat and batch.n_jobs > 1 and batch.n_tokens <= 1024
                      and not batch.marks and not batch.resumes and len(batch.levels) == 1
                      and all(len(job.prefix) < self.min_prefix or len(job.suffixes) == 1
                              for job in batch.jobs))
        # A single dense mask avoids per-document SDPA launches for short
        # low-precision prompts. Keep graph replay and long documents on the tree.
        dense_short = short_flat and self.dtype in (torch.bfloat16, torch.float16) and not self.flat_graph.enabled
        if self.documents and not dense_short and fits_tree(batch):
            return {FINAL: gemma_flat(self.model.model, batch, self.flat_graph)}
        if self.packed_gemma or short_flat:
            # Same physical token layout and per-branch rotary positions as
            # Flide Gemma4.forward. Session reads use their own KV store above.
            masks = gemma_masks(batch, self.config.sliding_window)
            if not self.packed_gemma:
                masks = {name: mask.additive(batch.n_tokens, self.dtype) for name, mask in masks.items()}
            output = self.model.model(input_ids=batch.input_ids[None], position_ids=batch.positions[None],
                                      attention_mask=masks, use_cache=False)
            return {FINAL: output.last_hidden_state[0].index_select(0, batch.reads[FINAL].long())}
        output_rows = layout.readout()
        for j, job in enumerate(batch.jobs):
            (lo, hi), = layout.prefix[j]
            branches = layout.branches(j, batch.input_ids)
            prefix = batch.input_ids[lo:hi]
            # Share long prefixes only. Short prompts avoid a separate decoder launch.
            fork = len(job.suffixes) > 1 and hi - lo >= self.min_prefix
            cache = None
            if fork:
                output = self.model.model(input_ids=prefix[None], use_cache=True)
                cache = output.get('cache', output.get('past_key_values'))
                if cache is None or not hasattr(cache, 'reorder_cache'):
                    fork = False
                else:
                    output_rows.prefix(output.last_hidden_state[0])
                del output
            lengths = [len(s) for s in job.suffixes]
            if fork and self.wide_forks:
                order, groups = wide_plan(hi - lo, lengths)
                output_rows.reorder_suffixes(order)
                branches = [branches[i] for i in order]
            else:
                groups = suffix_groups(hi - lo, lengths, fork=fork)
            # Scope shared views to this prefix, including sliding-window lengths.
            views = {} if fork and self.wide_forks and len(groups) > 1 else None
            for start, stop in groups:
                rows = branches[start:stop]
                if not fork:
                    rows = [torch.cat((prefix, suffix)) for suffix in rows]
                ids = rows[0][None] if len(rows) == 1 else torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
                # Right padding is never read. Every group starts from an unmodified prefix.
                if fork:
                    branch_cache = fork_cache(
                        cache, len(rows), ids.device, stop == len(branches), terminal=self.fused, views=views
                    )
                    states = self.model.model(input_ids=ids, use_cache=True,
                                              **{self.cache_arg: branch_cache}).last_hidden_state
                    output_rows.suffixes(h[:len(row)] for h, row in zip(states, rows))
                    del branch_cache
                else:
                    states = self.prefill(ids)
                    if start == 0:
                        output_rows.prefix(states[0, :hi - lo])
                    output_rows.suffixes(h[hi - lo:len(row)] for h, row in zip(states, rows))
                del states
            del cache, views
        return {FINAL: output_rows.finish()}
