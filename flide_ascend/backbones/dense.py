"""Causal text-only reference path for dense Qwen, Llama and Gemma."""
import os
from copy import copy, deepcopy
from inspect import signature

import torch

from flide.backbones.base import Backbone
from flide.backbones.load import build, load_into
from flide.formats.base import FINAL

from ..runtime.execution import Execution
from .fused import gemma_masks, install as install_fused
from ..runtime.sessions import PagedText
from ..runtime.prefill import Prefill


def fork_cache(cache, batch_size, device, last):
    """Dynamic layers append by concatenation. Share the read-only prefix views."""
    from transformers import cache_utils
    from transformers.cache_utils import DynamicCache, DynamicLayer, DynamicSlidingWindowLayer
    dummy = getattr(cache_utils, "DummyLayer", None)

    if (type(cache) is DynamicCache and not getattr(cache, 'offloading', False)
            and all(type(layer) is dummy or type(layer) in (DynamicLayer, DynamicSlidingWindowLayer)
                    and (not layer.is_initialized or layer.keys.shape[0] == 1)
                    and isinstance(getattr(layer, 'cumulative_length', 0), int)
                    for layer in cache.layers)):
        branch = copy(cache)
        branch.layers = [copy(layer) for layer in cache.layers]
        for layer in branch.layers:
            if type(layer) is dummy or not layer.is_initialized:  # Gemma shared-KV layers own no tensors.
                continue
            layer.keys = layer.keys.expand(batch_size, -1, -1, -1)
            layer.values = layer.values.expand(batch_size, -1, -1, -1)
        return branch
    branch = cache if last else deepcopy(cache)
    if batch_size > 1:
        branch.reorder_cache(torch.zeros(batch_size, device=device, dtype=torch.long))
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


def wide_plan(prefix, lengths):
    """Minimize launches, then padding, for length-ordered terminal branches."""
    n = len(lengths)
    order = sorted(range(n), key=lengths.__getitem__, reverse=True)
    best = [(0, 0, n)] * (n + 1)
    for start in range(n - 1, -1, -1):
        width = lengths[order[start]]
        choices = []
        for stop in range(start + 1, min(start + 8, n) + 1):
            size = stop - start
            tokens = size * (prefix + width)
            if size > 1 and (tokens > 32768 or width * tokens > 2**22):
                break
            calls, cost, _ = best[stop]
            choices.append((calls + 1, cost + size * width, stop))
        best[start] = min(choices)
    groups = []
    start = 0
    while start < n:
        stop = best[start][2]
        groups.append((start, stop))
        start = stop
    return order, groups


class DenseText(PagedText, Backbone):
    architectures = {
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
        text._attn_implementation = 'sdpa' if gemma and os.getenv('FLIDE_ASCEND_GEMMA_SDPA') == '1' else 'eager'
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
        self.prefill = Prefill(model.model)
        self.prefill.enabled &= self.gemma
        self.gemma_triton = self.gemma and os.getenv('FLIDE_ASCEND_GEMMA_TRITON') == '1'
        if self.gemma_triton:
            from ..kernels.gemma_ops import install
            install(model.model)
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
        if self.packed_gemma:
            # Same physical token layout and per-branch rotary positions as
            # Flide Gemma4.forward. Session reads use their own KV store above.
            masks = gemma_masks(batch, self.config.sliding_window)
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
            for start, stop in groups:
                rows = branches[start:stop]
                if not fork:
                    rows = [torch.cat((prefix, suffix)) for suffix in rows]
                ids = rows[0][None] if len(rows) == 1 else torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
                # Right padding is never read. Every group starts from an unmodified prefix.
                if fork:
                    branch_cache = fork_cache(cache, len(rows), ids.device, start + len(rows) == len(job.suffixes))
                    if self.fused:
                        branch_cache._ascend_terminal = {}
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
            del cache
        return {FINAL: output_rows.finish()}
