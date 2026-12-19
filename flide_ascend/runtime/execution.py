"""Bridge Flide's packed stream and per-job Transformers forwards."""

import torch


def wide_plan(prefix, lengths, *, limit_padding=False):
    """Minimize launches, then padding, for length-ordered terminal branches."""
    if prefix < 0 or not lengths or min(lengths) <= 0:
        raise ValueError("expected nonempty branches and a nonnegative prefix")
    n = len(lengths)
    order = sorted(range(n), key=lengths.__getitem__, reverse=True)
    best = [(0, 0, n)] * (n + 1)
    for start in range(n - 1, -1, -1):
        width = lengths[order[start]]
        choices = []
        useful = 0
        for stop in range(start + 1, min(start + 8, n) + 1):
            size = stop - start
            tokens = size * (prefix + width)
            if size > 1 and (tokens > 32768 or width * tokens > 2**22):
                break
            useful += lengths[order[stop - 1]]
            if limit_padding and 8 * size * width > 9 * useful:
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


class Execution:
    def __init__(self, batch):
        self.batch = batch
        self.suffix = batch.cu_suffix_cpu.tolist()
        self.prefix = [[] for _ in batch.jobs]
        sizes = [len(s) for job in batch.jobs for s in job.suffixes]
        if (
            batch.n_jobs != len(batch.jobs)
            or batch.n_branches != len(sizes)
            or len(self.suffix) != len(sizes) + 1
            or self.suffix[0] != 0
            or any(b - a != size for a, b, size in zip(self.suffix, self.suffix[1:], sizes))
            or batch.n_prefix_tokens + self.suffix[-1] != batch.n_tokens
            or sum(job.tokens for job in batch.jobs) != batch.n_tokens
        ):
            raise ValueError("scheduled token or branch count differs from packed stream")
        self.branch_offsets = [0]
        for job in batch.jobs:
            self.branch_offsets.append(self.branch_offsets[-1] + len(job.suffixes))
        # Marks interleave successive chunks of different jobs. cu_prefix_cpu is
        # only populated for a single level. Keep the absolute offsets for reads.
        # An exhausted arena can cancel a save in batch.marks after packing.
        # Job marks still describe the immutable physical layout.
        cuts = [sorted({m for m in job.marks if job.start < m < len(job.prefix)}) for job in batch.jobs]
        cursor = 0
        if len(batch.levels) == 1 and batch.cu_prefix_cpu.tolist() != batch.levels[0]["cu_list"]:
            raise ValueError("prefix offsets differ from packed stream")
        for depth, level in enumerate(batch.levels):
            cu = level["cu_list"]
            owners = [j for j in range(batch.n_jobs) if len(cuts[j]) >= depth]
            if (
                level["jobs_list"] != owners
                or not cu
                or level["lo"] != cursor
                or cu[0] != 0
                or len(cu) != len(level["jobs_list"]) + 1
                or level["lo"] + cu[-1] != level["hi"]
            ):
                raise ValueError("invalid prefix level")
            for j, a, b in zip(level["jobs_list"], cu, cu[1:]):
                job = batch.jobs[j]
                marks = cuts[j]
                start = marks[depth - 1] if depth else job.start
                end = marks[depth] if depth < len(marks) else len(job.prefix)
                if b < a or b - a != end - start:
                    raise ValueError("prefix segment length differs from scheduler")
                self.prefix[j].append((cursor + a, cursor + b))
            cursor = level["hi"]
        if cursor != batch.n_prefix_tokens or any(
            sum(b - a for a, b in spans) != len(job.prefix) - job.start
            for spans, job in zip(self.prefix, batch.jobs)
        ):
            raise ValueError("scheduled prefix length differs from packed stream")

    def branches(self, job_index, source):
        """Views of one job's suffixes in a packed token or embedding tensor."""
        first, end = self.branch_offsets[job_index : job_index + 2]
        base = self.batch.n_prefix_tokens
        return [source[base + self.suffix[i] : base + self.suffix[i + 1]] for i in range(first, end)]

    def readout(self):
        return Readout(self.batch)


class Readout:
    """Copy only requested rows while each decoder output is live.

    Flide already groups reads on the host by head and branch. Following the
    owners avoids synchronizing device indices and works across prefix levels.
    """

    def __init__(self, batch):
        self.result = None
        (reads,) = batch.reads.values()
        self.count = len(reads)
        branches = [(j, i) for j, job in enumerate(batch.jobs) for i in range(len(job.suffixes))]
        self.lengths = [len(job.prefix) - job.start for job in batch.jobs]
        self.lengths.extend(len(batch.jobs[j].suffixes[i]) for j, i in branches)
        self.rows = [[] for _ in self.lengths]
        self.prefix_index, self.suffix_index = 0, batch.n_jobs
        self.jobs = batch.n_jobs
        self.prefix_offset = self.suffix_offset = 0
        dest = 0
        for group in batch.groups:
            if group.start != dest:
                raise ValueError("noncontiguous read groups")
            for branch, ri, size in group.owners:
                j, i = branches[branch]
                job = batch.jobs[j]
                positions = job.reads[i][ri].positions
                if size != len(positions):
                    raise ValueError("read count differs from scheduler")
                length = len(job.prefix) + len(job.suffixes[i])
                for pos in positions:
                    pos = pos + length if pos < 0 else pos
                    if not job.start <= pos < length:
                        raise ValueError("read outside executed tokens")
                    if pos < len(job.prefix):
                        self.rows[j].append((pos - job.start, dest))
                    else:
                        self.rows[batch.n_jobs + branch].append((pos - len(job.prefix), dest))
                    dest += 1
            if dest != group.end:
                raise ValueError("invalid read group length")
        if dest != self.count:
            raise ValueError("read count differs from packed stream")

    def _write(self, index, hidden, offset=0):
        end = offset + len(hidden)
        if self.result is None:
            self.result = hidden.new_empty((self.count, *hidden.shape[1:]))
        if hidden.shape[1:] != self.result.shape[1:] or hidden.dtype != self.result.dtype:
            raise ValueError("inconsistent decoder outputs")
        # Most decisions read just the final row. Basic slicing needs no index tensor.
        rows = self.rows[index]
        if offset or end != self.lengths[index]:
            rows = [(r, d) for r, d in rows if offset <= r < end]
        if len(rows) <= 8:
            for row, dest in rows:
                self.result[dest].copy_(hidden[row - offset])
        else:
            indices = torch.tensor(rows, dtype=torch.long, device=hidden.device)
            selected = hidden.index_select(0, indices[:, 0].contiguous() - offset)
            self.result.index_copy_(0, indices[:, 1].contiguous(), selected)

    def _consume(self, hidden, index, offset, limit, chunk):
        end = offset + len(hidden)
        if index >= limit or end > self.lengths[index] or (not chunk and end != self.lengths[index]):
            raise ValueError("executed token count differs from scheduler")
        self._write(index, hidden, offset)
        return (index + 1, 0) if end == self.lengths[index] else (index, end)

    def prefix(self, hidden, *, chunk=False):
        self.prefix_index, self.prefix_offset = self._consume(
            hidden, self.prefix_index, self.prefix_offset, self.jobs, chunk
        )

    def suffix(self, hidden, *, chunk=False):
        self.suffix_index, self.suffix_offset = self._consume(
            hidden, self.suffix_index, self.suffix_offset, len(self.lengths), chunk
        )

    def _reorder(self, order, start, limit, offset, kind):
        stop = start + len(order)
        if offset or stop > limit or sorted(order) != list(range(len(order))):
            raise ValueError(f"expected a permutation of whole pending {kind}")
        for items in (self.lengths, self.rows):
            items[start:stop] = [items[start + i] for i in order]

    def reorder_prefixes(self, order):
        """Match prefix reads to the first branch of each reordered job."""
        self._reorder(order, self.prefix_index, self.jobs, self.prefix_offset, "prefixes")

    def reorder_suffixes(self, order):
        """Move only pending read metadata. Destinations keep the original request order."""
        self._reorder(order, self.suffix_index, len(self.lengths), self.suffix_offset, "suffixes")

    def suffixes(self, rows):
        for hidden in rows:
            self.suffix(hidden)

    def finish(self):
        if self.prefix_index != self.jobs or self.suffix_index != len(self.lengths):
            raise ValueError("executed job or branch count differs from scheduler")
        return self.result
