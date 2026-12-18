"""Text session snapshots backed by Flide's physical KV pages."""
from copy import deepcopy
from math import prod

from flide.states import KVArena, PAGE


class PagedText:
    session_states = True

    def kv_arena(self, nbytes):
        layers = {}
        costs = {}
        hybrid = False
        for i, block in enumerate(getattr(self.model, "model", self.model).layers):
            attn = getattr(block, 'self_attn', None)
            if attn is None:
                hybrid = True
                continue
            # The fused adapter owns the original attention and its cache layout.
            attn = getattr(attn, "layer", attn)
            if getattr(attn, 'is_kv_shared_layer', False):
                continue
            d = attn.head_dim
            shape = (attn.k_proj.out_features // d, d)
            kind = 'sliding' if getattr(attn, 'sliding_window', None) else 'full'
            layers[i] = kind, shape, shape
            costs[kind] = costs.get(kind, 0) + 2 * prod(shape) * self.dtype.itemsize
        if not layers:
            raise ValueError('no KV layers available for paged sessions')
        self._kinds = tuple(costs)
        # The core counts the private convolution and recurrent tensors against
        # the store capacity. Leave their worst-case extra allocation outside KV.
        budget = nbytes // 2 if hybrid else nbytes
        total = sum(costs.values())
        usable = budget - PAGE * total  # KVArena reserves a padding page per kind
        if usable < PAGE * total:
            raise ValueError('session budget too small for a KV page and its padding page')
        return KVArena(layers, usable, self.device, self.dtype, {k: v / total for k, v in costs.items()})

    def session_rows(self, mark):
        return {kind: min(mark, self.model.config.sliding_window - 1) if kind == 'sliding' else mark
                for kind in self._kinds}

    @staticmethod
    def _save(cache, mark, saved):
        rows = saved['kv']
        metadata = {}
        for i, layer in enumerate(cache.layers):
            # Do not retain a hidden reference to the per-request KV tensors.
            attrs = {k: v for k, v in vars(layer).items() if k not in ('keys', 'values')}
            metadata[i] = (getattr(layer, 'keys', None) is not None, deepcopy(attrs))
            if getattr(layer, 'keys', None) is None:
                continue
            k, v = (x[0].transpose(0, 1) for x in (layer.keys, layer.values))
            if hasattr(rows, 'write'):
                rows.write(i, k, v)
            else:
                rows[i] = k.clone(), v.clone()
        saved['states'] = {mark: metadata}

    def _restore(self, job):
        from transformers.cache_utils import DynamicCache

        cache = DynamicCache(config=self.model.config)
        metadata = job.resume.states[job.start]
        for i, layer in enumerate(cache.layers):
            has_kv, attrs = metadata[i]
            vars(layer).update(deepcopy(attrs))
            if has_kv:
                k, v = job.resume.kv[i]
                layer.keys, layer.values = (x.transpose(0, 1).unsqueeze(0) for x in (k, v))
        return cache

    def session_forward(self, batch, layout):
        output_rows = layout.readout()
        for j, job in enumerate(batch.jobs):
            cache = self._restore(job) if job.start else None
            end = job.start
            save = max(batch.marks.get(j, ()), default=None)
            for a, b in layout.prefix[j]:
                hidden, cache = self._sequence(batch.input_ids[a:b], cache)
                output_rows.prefix(hidden, chunk=True)
                del hidden
                end += b - a
                if end == save:
                    self._save(cache, end, batch.saved.setdefault(j, {'kv': {}}))
            for index, ids in enumerate(layout.branches(j, batch.input_ids)):
                local = cache if index + 1 == len(job.suffixes) else deepcopy(cache)
                hidden, _ = self._sequence(ids, local)
                output_rows.suffix(hidden)
                del hidden
        return output_rows.finish()
