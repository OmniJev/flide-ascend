"""Bounded graph replay for causal, cache-free prefill."""
import os
from threading import Lock

import torch

from .replay import discard_on_error


def bucket_length(length):
    """Round the time axis only. Long sequences stay eager."""
    if not 1 <= length <= 512:
        return None
    step = 16 if length <= 64 else 32 if length <= 256 else 64
    return ((length + step - 1) // step) * step


class Prefill:
    def __init__(self, decoder, *, embeds=False):
        self.decoder = decoder
        self.input_key = "inputs_embeds" if embeds else "input_ids"
        self.enabled = os.getenv("FLIDE_ASCEND_GRAPH", "0") == "1"
        # BF16 reductions can round differently after changing the GEMM shape.
        self.bucketed = os.getenv('FLIDE_ASCEND_GRAPH_BUCKETS', '0') == '1'
        self.capacity = int(os.getenv("FLIDE_ASCEND_GRAPH_CAPACITY", "4")) if self.enabled else 4
        if not 1 <= self.capacity <= 32:
            raise ValueError("graph capacity must be between 1 and 32")
        self.batch_buckets = embeds and os.getenv("FLIDE_ASCEND_GRAPH_ROWS") == "1"
        self.graphs = {}
        self.lock = Lock()
        self.replays = self.pad_tokens = self.fallbacks = 0

    def eager(self, x):
        return self.decoder(**{self.input_key: x}, use_cache=False).last_hidden_state

    @staticmethod
    def stage(static, x):
        static[:, :x.shape[1]].copy_(x)
        if static.shape[1] > x.shape[1]:
            static[:, x.shape[1]:].zero_()

    def masks(self, width, device):
        dtype = next(self.decoder.parameters()).dtype
        blocked = torch.finfo(dtype).min
        mask = torch.full((width, width), blocked, dtype=dtype, device=device).triu_(1)
        config = getattr(self.decoder, 'config', None)
        if getattr(config, 'model_type', None) == 'gemma4_text':
            window = config.sliding_window
            sliding = mask + torch.full_like(mask, blocked).tril_(-window)
            return {'full_attention': mask[None, None], 'sliding_attention': sliding[None, None]}
        return {"full_attention": mask[None, None], "linear_attention": None}

    def _capture(self, api, stream, x, width):
        static = x.new_empty((len(x), width, *x.shape[2:]))
        self.stage(static, x)
        masks = self.masks(width, x.device)

        def run():
            return self.decoder(**{self.input_key: static}, attention_mask=masks,
                                use_cache=False).last_hidden_state

        side = api.Stream(device=x.device)
        side.wait_stream(stream)
        with api.stream(side):
            for _ in range(2):
                run()
        side.synchronize()
        graph = api.CUDAGraph() if x.is_cuda else api.NPUGraph()
        with api.graph(graph, stream=side):
            result = run()
        return graph, static, result, masks

    @staticmethod
    def _output(hidden, reads, *, static):
        # A graph owns its output buffer until the next replay. Gather the
        # requested positions into independent storage before releasing the lock.
        if reads is not None:
            return hidden[0].index_select(0, reads)
        return hidden.clone() if static else hidden

    def __call__(self, x, *, reads=None):
        if reads is not None and (len(x) != 1 or reads.ndim != 1):
            raise ValueError("indexed prefill requires a single sequence and a vector of positions")
        width = bucket_length(x.shape[1])
        if (not self.enabled or x.device.type not in ('cuda', 'npu') or width is None
                or not torch.is_inference_mode_enabled() or self.decoder.training):
            return self._output(self.eager(x), reads, static=False)
        rows = len(x)
        original = x
        if self.batch_buckets:
            if rows < 4 or rows > 64:
                self.fallbacks += 1
                return self._output(self.eager(x), reads, static=False)
            size = 1 << (rows - 1).bit_length()
            if size > rows:
                x = torch.cat((x, x.new_zeros((size - rows, *x.shape[1:]))))
        if not self.bucketed:
            width = x.shape[1]
        api = torch.cuda if x.is_cuda else torch.npu
        stream = api.current_stream(x.device)
        handle = stream.cuda_stream if x.is_cuda else stream.npu_stream
        key = (x.device, handle, len(x), width, x.shape[2:], x.dtype)
        with self.lock, api.device(x.device):
            if key not in self.graphs:
                if len(self.graphs) >= self.capacity:
                    self.fallbacks += 1
                    return self._output(self.eager(original), reads, static=False)
                self.graphs[key] = self._capture(api, stream, x, width)
            else:
                self.stage(self.graphs[key][1], x)
            graph, _, result, _ = self.graphs[key]
            with discard_on_error(self.graphs, key):
                graph.replay()
                output = self._output(result[:rows, :x.shape[1]], reads, static=True)
            self.replays += 1
            self.pad_tokens += len(x) * width - rows * x.shape[1]
            return output
