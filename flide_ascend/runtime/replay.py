"""Keep failed graph replays out of a locked decoder or encoder cache."""

from contextlib import contextmanager


@contextmanager
def discard_on_error(graphs, key):
    try:
        yield
    except Exception:
        graphs.pop(key, None)
        raise
