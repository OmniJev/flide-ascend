"""Gemma 4 dense text with shared KV and segmented causal/sliding attention."""

from .projections import feed_forward, project
from .segments import Segments


def gemma_flat(decoder, batch, graph=None):

    segments = Segments.tree(batch)
    reads = next(iter(batch.reads.values())).long()

    def run(ids, layout, indices):
        return decode(decoder, ids, layout, indices)

    if graph is not None:
        return graph(run, batch.input_ids, segments, reads)
    return run(batch.input_ids, segments, reads)


def decode(decoder, tokens, segments, reads):
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    ids = tokens[None]
    x = decoder.embed_tokens(ids)
    extra = None
    if decoder.hidden_size_per_layer_input:
        extra = decoder.project_per_layer_inputs(
            x, decoder.get_per_layer_inputs(ids, x)
        )
    rotary = {
        kind: decoder.rotary_emb(x, segments.positions, kind)
        for kind in decoder.unique_layer_types
    }
    shared = {}
    for i, block in enumerate(decoder.layers):
        layer = block.self_attn
        y = block.input_layernorm(x)
        shape = (1, y.size(1), -1, layer.head_dim)
        cos, sin = rotary[layer.layer_type]
        if layer.is_kv_shared_layer:
            q = layer.q_proj(y)
            k, v = shared[layer.layer_type]
        else:
            if layer.v_proj is None:
                q, k = layer.q_proj(y), layer.k_proj(y)
                v = k
            else:
                q, k, v = project(layer, y, "q_proj", "k_proj", "v_proj")
            k = apply_rotary_pos_emb(
                layer.k_norm(k.reshape(shape)), cos, sin, unsqueeze_dim=2
            ).transpose(1, 2)
            v = layer.v_norm(v.reshape(shape)).transpose(1, 2)
            if layer.store_full_length_kv:
                shared[layer.layer_type] = (k, v)
        q = apply_rotary_pos_emb(
            layer.q_norm(q.reshape(shape)), cos, sin, unsqueeze_dim=2
        ).transpose(1, 2)
        out = segments.attend(q, k, v, layer.scaling, layer.sliding_window)
        x = x + block.post_attention_layernorm(layer.o_proj(out.flatten(2)))
        per = extra[:, :, i] if extra is not None else None
        if i == len(decoder.layers) - 1:
            x = x.index_select(1, reads)
            if per is not None:
                per = per.index_select(1, reads)
        x = x + block.post_feedforward_layernorm(
            feed_forward(block.mlp, block.pre_feedforward_layernorm(x))
        )
        if per is not None:
            gate = block.act_fn(block.per_layer_input_gate(x))
            x = x + block.post_per_layer_input_norm(
                block.per_layer_projection(gate * per)
            )
        x = x * block.layer_scalar
    return decoder.norm(x)[0]
