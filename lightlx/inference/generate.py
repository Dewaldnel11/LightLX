"""UI-independent text generation."""

from __future__ import annotations


def _ids_from_template(enc, tok):
    if isinstance(enc, dict):
        ids = enc.get("input_ids")
        if ids is not None and ids and isinstance(ids[0], list):
            ids = ids[0]
        return list(ids) if ids is not None else []
    if isinstance(enc, str):
        encode = getattr(tok, "encode", None)
        return list(encode(enc, add_special_tokens=False)) if encode else []
    if hasattr(enc, "tolist"):
        return list(enc.tolist())
    return list(enc)


def _encode(tok, messages, think, tools=None):
    kw = {"add_generation_prompt": True}
    if tools:
        kw["tools"] = tools
    attempts = (
        dict(kw, return_dict=True, enable_thinking=think),
        dict(kw, return_dict=True),
        dict(kw, enable_thinking=think),
        dict(kw),
    )
    last = None
    for a in attempts:
        try:
            enc = tok.apply_chat_template(messages, **a)
            ids = _ids_from_template(enc, tok)
            if ids:
                return ids
        except TypeError as e:
            last = e
            continue
        except Exception as e:
            last = e
            continue
    if tools:
        return _encode(tok, messages, think, tools=None)
    if last:
        raise last
    return []


def _trim_prompt(tok, messages, think, max_tokens, ctx_limit, tools=None):
    msgs = list(messages)
    ids = _encode(tok, msgs, think, tools=tools)
    while len(ids) + max_tokens > ctx_limit and len(msgs) > 1:
        msgs = msgs[2:] if len(msgs) > 2 else msgs[-1:]
        ids = _encode(tok, msgs, think, tools=tools)
    return msgs, ids


def _check_cancel(cancel):
    if cancel is not None:
        cancel.raise_if_cancelled()


def _generate_resident(model, tok, messages, max_tokens, think, ctx_limit, on_token, tools=None, cancel=None):
    from mlx_lm.generate import stream_generate

    from lightlx.sampler import make_mlx_sampler

    inner = getattr(model, "model", model)
    mlx_tok = getattr(model, "tokenizer", None) or tok
    gen_cfg = getattr(model, "gen_cfg", None) or {}
    sampler, processors = make_mlx_sampler(gen_cfg)

    pieces = []
    n = 0
    _, ids = _trim_prompt(mlx_tok, messages, think, max_tokens, ctx_limit, tools=tools)
    if not ids:
        raise RuntimeError("chat template produced an empty prompt")
    _check_cancel(cancel)
    cache = model.make_cache()
    kw = {"max_tokens": max_tokens, "sampler": sampler, "prompt_cache": cache}
    if processors:
        kw["logits_processors"] = processors
    for response in stream_generate(inner, mlx_tok, ids, **kw):
        _check_cancel(cancel)
        piece = getattr(response, "text", None) or ""
        if piece:
            pieces.append(piece)
            if on_token:
                on_token(piece)
        n = int(getattr(response, "generation_tokens", n) or n)
        if not getattr(response, "generation_tokens", None) and piece:
            n += 1
    return "".join(pieces).strip()


def _generate_streaming(
    model, tok, eos, messages, max_tokens, think, ctx_limit, on_token, on_layer, cancel=None,
):
    import mlx.core as mx

    # Streaming path historically did not pass tools into the chat template.
    _, ids = _trim_prompt(tok, messages, think, max_tokens, ctx_limit, tools=None)
    _check_cancel(cancel)
    cache = model.make_cache()

    def layer_hook(done, total, gb_read, elapsed):
        _check_cancel(cancel)
        if on_layer is not None:
            on_layer(done, total, gb_read, elapsed)

    gen_ids = []
    logits = model(mx.array([ids]), cache, on_layer=layer_hook)
    for _ in range(max_tokens):
        _check_cancel(cancel)
        nxt = int(mx.argmax(logits[0, -1]))
        if nxt in eos:
            break
        piece = tok.decode([nxt])
        if on_token:
            on_token(piece)
        gen_ids.append(nxt)
        logits = model(mx.array([[nxt]]), cache, on_layer=layer_hook)
    return tok.decode(gen_ids).strip() if gen_ids else ""


def generate(
    model,
    tok,
    eos,
    messages,
    max_tokens,
    *,
    think=False,
    ctx_limit=8192,
    on_token=None,
    on_layer=None,
    tools=None,
    cancel=None,
) -> str:
    """Generate a reply. Host owns UX — no StatusLine or prints here."""
    streaming = getattr(model, "streaming", True)
    if not streaming:
        return _generate_resident(
            model, tok, messages, max_tokens, think, ctx_limit, on_token,
            tools=tools, cancel=cancel,
        )
    return _generate_streaming(
        model, tok, eos, messages, max_tokens, think, ctx_limit, on_token, on_layer,
        cancel=cancel,
    )
