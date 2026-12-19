"""One physical stream of independent sequences or roots followed by their leaves."""

from functools import cached_property
from itertools import accumulate
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F


def plain_jobs(batch):
    return (
        batch.n_jobs > 1
        and not batch.marks
        and not batch.resumes
        and len(batch.levels) == 1
        and all(not j.start and j.suffixes for j in batch.jobs)
    )


def fits_tree(batch):
    return (
        plain_jobs(batch)
        and batch.n_tokens <= 65536
        and all(
            len(j.prefix) > 0 and all(0 < len(s) <= 1024 for s in j.suffixes)
            for j in batch.jobs
        )
    )


class Segments:
    def __init__(self, lengths, device, parents=()):
        roots = len(lengths) - len(parents)
        if not lengths or min(lengths) < 1 or roots < 1:
            raise ValueError("flat sequences must be nonempty")
        if parents and (
            list(parents) != sorted(parents)
            or min(parents) < 0
            or max(parents) >= roots
        ):
            raise ValueError("invalid branch parent order")
        self.lengths = lengths
        self.ends = list(accumulate(lengths))
        self.parents = list(parents)
        self.roots = roots
        self.cut = self.ends[roots - 1]
        self.device = device
        self.batch_short = False
        self.offsets = {}
        self.masks = {}

    @cached_property
    def sizes(self):
        return torch.tensor(self.lengths, device=self.device, dtype=torch.int32)

    @cached_property
    def parent_index(self):
        return torch.tensor(self.parents, device=self.device, dtype=torch.long)

    @cached_property
    def ids(self):
        return torch.repeat_interleave(
            torch.arange(len(self.lengths), device=self.device),
            self.sizes,
            output_size=self.ends[-1],
        )

    @cached_property
    def positions(self):
        starts = (self.sizes.cumsum(0, dtype=torch.int32) - self.sizes).index_select(
            0, self.ids
        )
        index = torch.arange(self.ends[-1], device=self.device, dtype=torch.int32)
        result = (index - starts).long()[None]
        if self.parents:
            offsets = [0] * self.roots + [self.lengths[p] for p in self.parents]
            result += torch.tensor(offsets, device=self.device).index_select(
                0, self.ids
            )
        return result

    @cached_property
    def bounds(self):
        index = torch.arange(self.ends[-1], device=self.device, dtype=torch.int32)
        starts = (self.sizes.cumsum(0, dtype=torch.int32) - self.sizes).index_select(
            0, self.ids
        )
        zero = torch.zeros_like(index)
        return torch.stack((starts, index + 1, zero, zero))

    @classmethod
    def tree(cls, batch):
        return cls(
            [len(j.prefix) for j in batch.jobs]
            + [len(t) for j in batch.jobs for t in j.suffixes],
            batch.input_ids.device,
            [i for i, j in enumerate(batch.jobs) for _ in j.suffixes],
        )

    @property
    def slots(self):
        return 17 if self.roots <= 16 else 65 if self.roots <= 64 else 129

    @cached_property
    def tile_groups(self):
        return TreeBucket.tiles(self)

    def tree_capacity(self):
        return TreeBucket.capacity_for(self)

    def tree_bucket(self, capacity):
        return TreeBucket(self, capacity)

    def bucket(self, width):
        slots = self.slots
        if self.parents or self.roots >= slots or width - self.cut < slots - self.roots:
            raise ValueError("invalid flat bucket")
        result = BucketSegments([1] * (slots - 1) + [width - slots + 1], self.device)
        result.stage(self)
        return result

    def convolve(self, conv, projected):
        # A leaf inherits just the last K-1 *pre-convolution* rows of its parent.
        gap = conv.kernel_size[0] - 1
        if gap not in self.offsets:
            idx = (
                torch.arange(projected.size(-1), device=projected.device)
                + self.ids * gap
            )
            src, dst = [], []
            for leaf, p in enumerate(self.parents, self.roots):
                n = min(gap, self.lengths[p])
                end = self.ends[leaf - 1] + leaf * gap
                src.extend(range(self.ends[p] - n, self.ends[p]))
                dst.extend(range(end - n, end))
            self.offsets[gap] = (
                idx,
                torch.tensor(src, device=idx.device, dtype=torch.long),
                torch.tensor(dst, device=idx.device, dtype=torch.long),
            )
        idx, src, dst = self.offsets[gap]
        padded = projected.new_zeros(
            1, projected.size(1), len(idx) + gap * (len(self.lengths) - 1)
        )
        padded.index_copy_(2, idx, projected)
        if src.numel():
            padded.index_copy_(2, dst, projected.index_select(2, src))
        return conv(padded).index_select(2, idx)

    def _groups(self, window):
        # Bound mask memory. One copy of parent KV per group, not per question.
        for end, n in zip(self.ends[: self.roots], self.lengths[: self.roots]):
            start = end - n
            if not window or n <= window:
                yield start, end, None, None
            else:
                for i in range(start, end, 1024):
                    yield i, min(i + 1024, end), None, start
        i = self.roots
        while i < len(self.lengths):
            p = self.parents[i - self.roots]
            start = self.ends[i - 1]
            end = self.ends[i]
            i += 1
            while (
                i < len(self.lengths)
                and self.parents[i - self.roots] == p
                and self.ends[i] - start <= 1024
            ):
                end = self.ends[i]
                i += 1
            yield start, end, p, None

    @cached_property
    def _short_batches(self):
        """Gather right-padded independent sequences and restore their token order."""
        buckets = {}
        for end, length in zip(self.ends, self.lengths, strict=True):
            width = ((length + 31) // 32) * 32
            buckets.setdefault(width, []).append((end - length, length))
        # Padding repeats only the row's last token. Causal queries cannot see
        # those extra keys. No materialized attention mask or device readback.
        gather = []
        spans = []
        restore = np.empty(self.ends[-1], dtype=np.int64)
        for width, rows in buckets.items():
            cap = min(32, 4096 // width)
            for i in range(0, len(rows), cap):
                start = len(gather)
                for offset, size in rows[i:i + cap]:
                    restore[offset:offset + size] = np.arange(len(gather), len(gather) + size)
                    gather.extend(range(offset, offset + size))
                    gather.extend([offset + size - 1] * (width - size))
                spans.append((start, len(gather), width))
        index = torch.from_numpy(np.concatenate((gather, restore))).to(self.device)
        return [(index[a:b], w) for a, b, w in spans], index[len(gather):]

    def _batched_attention(self, q, k, v, scale):
        batches, restore = self._short_batches
        outputs = []
        for indices, width in batches:
            def pack(t, indices=indices, width=width):
                return t[0].index_select(1, indices).unflatten(1, (-1, width)).transpose(0, 1)

            out = F.scaled_dot_product_attention(
                pack(q), pack(k), pack(v), scale=scale, is_causal=True,
                enable_gqa=q.size(1) != k.size(1),
            )
            outputs.append(out.transpose(1, 2).flatten(0, 1))
        return torch.cat(outputs).index_select(0, restore)[None]

    def attend(self, q, k, v, scale, window=None):
        outputs = []
        if q.device.type == "npu" and q.size(1) != k.size(1):
            repeats = q.size(1) // k.size(1)
            k, v = (t.repeat_interleave(repeats, dim=1) for t in (k, v))
        if (self.batch_short and not self.parents and len(self.lengths) > 1
                and max(self.lengths) <= 512 and (not window or window >= max(self.lengths))):
            return self._batched_attention(q, k, v, scale)
        for lo, hi, parent, root_start in self._groups(window):
            mask = None
            if parent is not None:
                end = self.ends[parent]
                start = end - self.lengths[parent]
                if window:
                    start = max(start, end - window + 1)
                keys, values = (
                    torch.cat((t[:, :, start:end], t[:, :, lo:hi]), 2) for t in (k, v)
                )
                key = (lo, hi, window)
                if key not in self.masks:
                    pos = self.positions[0, lo:hi]
                    ids = self.ids[lo:hi]
                    valid = (ids[:, None] == ids[None, :]) & (
                        pos[:, None] >= pos[None, :]
                    )
                    if window:
                        valid &= pos[:, None] - pos[None, :] < window
                        pref = pos[:, None] - self.positions[:, start:end] < window
                        mask = torch.cat((pref, valid), 1)
                    else:
                        mask = F.pad(valid, (end - start, 0), value=True)
                    self.masks[key] = mask
                mask = self.masks[key]
            elif root_start is not None:
                start = max(root_start, lo - window + 1)
                keys, values = k[:, :, start:hi], v[:, :, start:hi]
                key = (lo, hi, window)
                if key not in self.masks:
                    distance = (
                        self.positions[0, lo:hi, None] - self.positions[:, start:hi]
                    )
                    self.masks[key] = (distance >= 0) & (distance < window)
                mask = self.masks[key]
            else:
                keys, values = k[:, :, lo:hi], v[:, :, lo:hi]
            outputs.append(
                F.scaled_dot_product_attention(
                    q[:, :, lo:hi],
                    keys,
                    values,
                    attn_mask=mask,
                    is_causal=mask is None,
                    scale=scale,
                    enable_gqa=q.size(1) != keys.size(1),
                )
            )
        return torch.cat(outputs, dim=2).transpose(1, 2)


class BucketSegments(Segments):
    """Replay-safe independent sequences with mutable device-side boundaries."""

    def stage(self, source):
        n = source.ends[-1]
        extra = self.roots - source.roots
        if source.parents or extra < 1 or self.cut - n < extra:
            raise ValueError("incompatible flat segments")
        self.lengths = [*source.lengths, *([1] * (extra - 1)), self.cut - n - extra + 1]
        self.ends = list(accumulate(self.lengths))
        self.sizes[: source.roots].copy_(source.sizes)
        self.sizes[source.roots : -1].fill_(1)
        self.sizes[-1:].fill_(self.lengths[-1])
        self.positions[:, :n].copy_(source.positions)
        self.positions[:, n:].zero_()
        self.ids[:n].copy_(source.ids)
        dummy = torch.arange(self.cut - n, device=self.ids.device)
        self.ids[n:].copy_(dummy.clamp_max(extra - 1) + source.roots)
        self.bounds[:, :n].copy_(source.bounds)
        self.bounds[0, n:].copy_(dummy + n)
        self.bounds[1, n:].copy_(dummy + n + 1)
        self.bounds[2:, n:].zero_()

    def convolve(self, conv, projected):
        gap = conv.kernel_size[0] - 1
        if gap not in self.offsets:
            self.offsets[gap] = (
                torch.arange(self.cut, device=self.ids.device) + self.ids * gap
            )
        idx = self.offsets[gap]
        padded = projected.new_zeros(
            1, projected.size(1), self.cut + gap * (self.roots - 1)
        )
        padded.index_copy_(2, idx, projected)
        return conv(padded).index_select(2, idx)

    def attend(self, q, k, v, scale, window=None):
        # Schedule up to eight bands per SDPA call. The left margin is
        # bounded by the longest allowed independent sequence (1024).
        if self.cut <= 512 or self.cut % 256:
            if "short" not in self.masks:
                col = torch.arange(self.cut, device=q.device)
                self.masks["short"] = (col >= self.bounds[0, :, None]) & (
                    col < self.bounds[1, :, None]
                )
            if q.device.type == "npu" and q.size(1) != k.size(1):
                k, v = (
                    t.repeat_interleave(q.size(1) // t.size(1), dim=1) for t in (k, v)
                )
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=self.masks["short"],
                scale=scale,
                enable_gqa=q.size(1) != k.size(1),
            ).transpose(1, 2)
        outputs = []
        for lo in range(0, self.cut, 2048):
            hi = min(lo + 2048, self.cut)
            if lo not in self.masks:
                starts = torch.arange(lo, hi, 256, device=q.device)
                cols = starts[:, None] + torch.arange(-1023, 256, device=q.device)
                upper = self.bounds[1, lo:hi].view(-1, 256, 1)
                lower = self.bounds[0, lo:hi].view(-1, 256, 1)
                valid = (cols[:, None, :] >= lower) & (cols[:, None, :] < upper)
                self.masks[lo] = cols.clamp_min(0).flatten(), valid[:, None]
            index, mask = self.masks[lo]
            query = q[0, :, lo:hi].unflatten(1, (-1, 256)).transpose(0, 1)

            def gather(t, index=index):
                rows = (
                    t[0].index_select(1, index).unflatten(1, (-1, 1279)).transpose(0, 1)
                )
                if q.device.type == "npu" and q.size(1) != t.size(1):
                    rows = rows.repeat_interleave(q.size(1) // t.size(1), dim=1)
                return rows

            keys, values = gather(k), gather(v)
            out = F.scaled_dot_product_attention(
                query,
                keys,
                values,
                attn_mask=mask,
                scale=scale,
                enable_gqa=query.size(1) != keys.size(1),
            )
            outputs.append(out.transpose(1, 2).flatten(0, 1))
        return torch.cat(outputs).unsqueeze(0)


class TreeCapacity(NamedTuple):
    docs: int
    width: int
    tails: int
    slots: int
    tile: int
    bank: int

    @property
    def tokens(self):
        return self.docs * self.width + self.bank


class TreeBucket(Segments):
    """Reserve a dummy segment after each root, and share a single tail bank."""

    @staticmethod
    def counts(source):
        counts = [0] * source.roots
        for parent, n in zip(
            source.parents, source.lengths[source.roots :], strict=True
        ):
            counts[parent] += n
        return counts

    @staticmethod
    def tiles(source):
        groups = [[] for _ in range(source.roots)]
        for lo, hi, parent, _ in source._groups(None):
            if parent is not None:
                groups[parent].append((lo - source.cut, hi - lo))
        return groups

    @classmethod
    def capacity_for(cls, source):
        def rounded(n):
            step = 8 if n <= 64 else 32 if n <= 512 else 128 if n <= 1024 else 512
            return (n + step - 1) // step * step

        counts = cls.counts(source)
        docs = source.roots
        width = rounded(max(source.lengths[:docs]) + 1)
        slots = rounded(len(source.parents) + 1)
        groups = source.tile_groups
        tile = rounded(max(n for group in groups for _, n in group))
        tails = tile * max(map(len, groups))
        bank = rounded(sum(counts) + slots - len(source.parents))
        cap = TreeCapacity(docs, width, tails, slots, tile, bank)
        if (
            not min(counts)
            or slots > 256
            or cap.tokens > 65536
            or cap.tokens > max(128, source.ends[-1] * 1.5)
            or docs * tails > max(128, 2 * sum(counts))
            or docs * width * width
            > 2 * sum(n * n for n in source.lengths[:docs]) + 4096
        ):
            return None
        return cap

    def __init__(self, source, capacity):
        self.capacity = capacity
        self.load(source, first=True)

    def load(self, source, *, first=False):
        """Write dynamic indices together, preserving all captured pointers."""
        docs, width, tails, slots, tile, bank = self.capacity
        lengths = []
        for n in source.lengths[:docs]:
            lengths.extend((n, width - n))
        count = slots - len(source.parents)
        lengths.extend(source.lengths[docs:])
        lengths.extend([1] * (count - 1))
        real = source.ends[-1] - source.cut
        lengths.append(bank - real - count + 1)
        parents = [2 * i for i in source.parents] + [2 * docs - 1] * count
        if first:
            super().__init__(lengths, source.device, parents)
        else:
            self.lengths, self.ends, self.parents = (
                lengths,
                list(accumulate(lengths)),
                parents,
            )

        steps = tails // tile
        total = self.capacity.tokens
        # CANN takes int32 lengths. Keep indices together in one int64
        # transfer without a device-side dtype reinterpretation.
        extent = (
            slots,
            total,
            total,
            docs * tails,
            bank,
            steps * docs * (width + tile),
            total,
        )
        data = np.empty(sum(extent), dtype=np.int64)
        parent, ids, pos, gather, restore, kv, mapping = np.split(
            data, np.cumsum(extent[:-1])
        )
        parent[:] = parents
        ids[:] = np.repeat(np.arange(len(lengths)), lengths)
        base = np.cumsum(lengths) - lengths
        base[self.roots :] -= np.asarray(lengths)[parent]
        pos[:] = np.arange(total) - base[ids]
        cursor = 0
        for i, n in enumerate(source.lengths[:docs]):
            mapping[cursor : cursor + n] = np.arange(n) + i * width
            cursor += n
        mapping[cursor : cursor + real] = np.arange(real) + self.cut
        mapping[cursor + real :] = 0

        gather.fill(bank - 1)
        restore.fill(0)
        kv.fill(total - 1)
        table = kv.reshape(steps, docs, width + tile)
        offsets = np.arange(max(width, tile))
        for doc, groups in enumerate(source.tile_groups):
            n = lengths[2 * doc]
            table[:, doc, :n] = offsets[:n] + doc * width
            for part, (start, size) in enumerate(groups):
                dst = doc * tails + part * tile
                gather[dst : dst + size] = offsets[:size] + start
                restore[start : start + size] = offsets[:size] + dst
                table[part, doc, n : n + size] = offsets[:size] + self.cut + start
        if first:
            self.storage = torch.empty(len(data), device=self.device, dtype=torch.long)
            (
                self.parent_index,
                self.ids,
                pos,
                self.gather,
                self.restore,
                kv,
                self._mapping,
            ) = self.storage.split(extent)
            self.sizes = torch.empty(
                len(lengths), device=self.device, dtype=torch.int32
            )
            self.positions = pos[None]
            self.kv = kv.view(steps, docs, width + tile)
        self.sizes.copy_(torch.from_numpy(np.asarray(lengths, dtype=np.int32)))
        self.storage.copy_(torch.from_numpy(data))
        self.mapping = self._mapping[: cursor + real]

    def clear_stale(self, static, source):
        # Each root occupies a fixed slot. All suffixes share one contiguous
        # bank, so only its final boundary matters when requests change.
        for i, n in enumerate(source.lengths[: source.roots]):
            old = self.lengths[2 * i]
            if n < old:
                start = i * self.capacity.width
                static[start + n : start + old].zero_()
        old_tail = len(self.mapping) - sum(self.lengths[: self.roots : 2])
        tail = source.ends[-1] - source.cut
        if tail < old_tail:
            static[self.cut + tail : self.cut + old_tail].zero_()

    def copy_inputs(self, static, values, source):
        # Every live row has exactly one destination. The padding is disjoint.
        cursor = 0
        for i, n in enumerate(source.lengths[: source.roots]):
            start = i * self.capacity.width
            static[start : start + n].copy_(values[cursor : cursor + n])
            cursor += n
        static[self.cut : self.cut + len(values) - cursor].copy_(values[cursor:])

    def convolve(self, conv, projected):
        gap = conv.kernel_size[0] - 1
        if gap not in self.offsets:
            idx = torch.arange(self.ends[-1], device=self.ids.device) + self.ids * gap
            # Gather K-1 history rows even when a parent has fewer than K-1
            # tokens. Invalid slots must be zero, not rows from another root.
            sizes = self.sizes.long()
            ends = sizes.cumsum(0)
            back = torch.arange(gap, 0, -1, device=idx.device)
            src = ends.index_select(0, self.parent_index)[:, None] - back
            valid = back <= sizes.index_select(0, self.parent_index)[:, None]
            starts = ends[self.roots - 1 : -1]
            shift = torch.arange(self.roots, len(self.lengths), device=idx.device) * gap
            dst = (starts + shift)[:, None] - back
            self.offsets[gap] = (
                idx,
                src.clamp_min(0).flatten(),
                valid.flatten(),
                dst.flatten(),
            )
        idx, src, valid, dst = self.offsets[gap]
        padded = projected.new_zeros(
            1, projected.size(1), len(idx) + gap * (len(self.lengths) - 1)
        )
        padded.index_copy_(2, idx, projected)
        history = projected.index_select(2, src).masked_fill(~valid, 0)
        padded.index_copy_(2, dst, history)
        return conv(padded).index_select(2, idx)

    def attend(self, q, k, v, scale, window=None):
        from .tree_attention import attend

        return attend(self, q, k, v, scale, window)
