"""UI-independent text generation with prefix KV-cache reuse, vendor sampling,
cooperative cancellation, and optional speculative decoding."""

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


def _cache_is_reusable(cache) -> bool:
    if not isinstance(cache, list) or not cache:
        return False
    for c in cache:
        if not isinstance(getattr(c, "offset", None), int):
            return False
        if not callable(getattr(c, "trim", None)):
            return False
        is_trim = getattr(c, "is_trimmable", None)
        if callable(is_trim) and not is_trim():
            return False
    return True


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    limit = min(len(a), len(b))
    k = 0
    while k < limit and a[k] == b[k]:
        k += 1
    return k


def _prepare_prompt_cache(model, ids: list[int], kv_state: dict | None):
    """Reuse and trim an existing KV cache when a token prefix matches.

    Returns ``(cache, suffix_ids, reused_prefix_len)``. Guarantees
    ``len(suffix_ids) >= 1`` whenever ``ids`` is non-empty.
    """
    if kv_state is None or not ids:
        return model.make_cache(), list(ids), 0

    cache = kv_state.get("cache")
    prev_tokens = kv_state.get("tokens") or []
    if not _cache_is_reusable(cache) or not prev_tokens or cache[0].offset != len(prev_tokens):
        fresh = model.make_cache()
        kv_state["cache"] = fresh
        kv_state["tokens"] = []
        return fresh, list(ids), 0

    k = _common_prefix_len(prev_tokens, ids)
    keep = min(k, max(len(ids) - 1, 0))
    if keep <= 0:
        fresh = model.make_cache()
        kv_state["cache"] = fresh
        kv_state["tokens"] = []
        return fresh, list(ids), 0

    excess = len(prev_tokens) - keep
    if excess > 0:
        for c in cache:
            c.trim(excess)
    if cache[0].offset != keep:
        fresh = model.make_cache()
        kv_state["cache"] = fresh
        kv_state["tokens"] = []
        return fresh, list(ids), 0

    return cache, list(ids[keep:]), keep


def _sync_kv_state(kv_state: dict | None, cache, fed_tokens: list[int]) -> None:
    if kv_state is None:
        return
    if _cache_is_reusable(cache):
        actual = int(cache[0].offset)
        if 0 <= actual <= len(fed_tokens):
            kv_state["cache"] = cache
            kv_state["tokens"] = list(fed_tokens[:actual])
            return
    kv_state["cache"] = None
    kv_state["tokens"] = []


def _sample_from_logits(logits_2d, mx, sampler=None, processors=None, history_tokens=None) -> int:
    """Sample next token ID from 2D logits ``[1, vocab]`` using sampler/processors or greedy."""
    logits = logits_2d
    if processors:
        tok_arr = mx.array(history_tokens or [], dtype=mx.int32)
        for proc in processors:
            logits = proc(tok_arr, logits)
    if sampler is not None:
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        sampled = sampler(logprobs)
        return int(sampled.item() if hasattr(sampled, "item") else sampled)
    return int(mx.argmax(logits[0]))


def _build_streaming_sampler(model):
    gen_cfg = getattr(model, "gen_cfg", None) or {}
    if not gen_cfg or gen_cfg.get("do_sample") is False:
        return None, []
    temp = gen_cfg.get("temperature")
    if temp is not None and float(temp) <= 0.0 and not gen_cfg.get("repetition_penalty"):
        return None, []
    try:
        from lightlx.sampler import make_mlx_sampler

        return make_mlx_sampler(gen_cfg)
    except Exception:
        return None, []


def _generate_resident(
    model,
    tok,
    messages,
    max_tokens,
    think,
    ctx_limit,
    on_token,
    tools=None,
    cancel=None,
    kv_state=None,
    draft_model=None,
    num_draft_tokens=4,
):
    from mlx_lm.generate import stream_generate

    from lightlx.sampler import make_mlx_sampler

    inner = getattr(model, "model", model)
    mlx_tok = getattr(model, "tokenizer", None) or tok
    gen_cfg = getattr(model, "gen_cfg", None) or {}
    sampler, processors = make_mlx_sampler(gen_cfg)

    pieces = []
    gen_tokens: list[int] = []
    n = 0
    _, ids = _trim_prompt(mlx_tok, messages, think, max_tokens, ctx_limit, tools=tools)
    if not ids:
        raise RuntimeError("chat template produced an empty prompt")
    _check_cancel(cancel)

    draft = draft_model or getattr(model, "draft_model", None)
    # Speculative decoding manages its own dual cache inside mlx_lm; bypass single cache reuse when drafting.
    if draft is not None:
        cache = model.make_cache()
        prompt_ids = ids
        effective_kv = None
    else:
        cache, prompt_ids, _ = _prepare_prompt_cache(model, ids, kv_state)
        effective_kv = kv_state

    kw = {"max_tokens": max_tokens, "sampler": sampler, "prompt_cache": cache}
    if processors:
        kw["logits_processors"] = processors
    if draft is not None:
        kw["draft_model"] = getattr(draft, "model", draft)
        kw["num_draft_tokens"] = int(num_draft_tokens or 4)

    try:
        for response in stream_generate(inner, mlx_tok, prompt_ids, **kw):
            _check_cancel(cancel)
            tok_id = getattr(response, "token", None)
            if isinstance(tok_id, int):
                gen_tokens.append(tok_id)
            piece = getattr(response, "text", None) or ""
            if piece:
                pieces.append(piece)
                if on_token:
                    on_token(piece)
            n = int(getattr(response, "generation_tokens", n) or n)
            if not getattr(response, "generation_tokens", None) and piece:
                n += 1
    finally:
        _sync_kv_state(effective_kv, cache, ids + gen_tokens)
    return "".join(pieces).strip()


def _trim_cache_tail(cache, n: int) -> None:
    if n <= 0 or not _cache_is_reusable(cache):
        return
    for c in cache:
        c.trim(n)


def _generate_streaming_speculative(
    model,
    draft,
    tok,
    eos,
    ids,
    prompt_ids,
    cache,
    max_tokens,
    on_token,
    layer_hook,
    cancel,
    num_draft_tokens,
    sampler,
    processors,
    mx,
):
    """Draft K tokens with a tiny resident draft model and verify them in ONE
    batched streaming forward pass of the target model."""
    draft_inner = getattr(draft, "model", draft)
    draft_cache = draft.make_cache() if hasattr(draft, "make_cache") else model.make_cache()

    gen_ids: list[int] = []
    history = list(ids)

    # Prefill target model and draft model
    logits = model(mx.array([prompt_ids]), cache, on_layer=layer_hook)
    _check_cancel(cancel)
    draft_logits = draft_inner(mx.array([ids]), draft_cache)
    nxt = _sample_from_logits(logits[:, -1, :], mx, sampler, processors, history)
    if nxt in eos:
        return gen_ids
    gen_ids.append(nxt)
    history.append(nxt)
    if on_token:
        on_token(tok.decode([nxt]))
    if len(gen_ids) >= max_tokens:
        return gen_ids

    cur_tok = nxt
    k_draft = max(int(num_draft_tokens or 4), 1)
    while len(gen_ids) < max_tokens:
        _check_cancel(cancel)
        remaining = max_tokens - len(gen_ids)
        step_k = min(k_draft, remaining)

        # Draft step_k tokens rapidly on resident draft model
        draft_toks: list[int] = []
        d_in = cur_tok
        for _ in range(step_k):
            draft_logits = draft_inner(mx.array([[d_in]]), draft_cache)
            d_tok = int(mx.argmax(draft_logits[0, -1]))
            draft_toks.append(d_tok)
            d_in = d_tok
            if d_tok in eos:
                break

        # Verify [cur_tok, *draft_toks] in ONE streaming pass of the large model
        verify_seq = [cur_tok] + draft_toks
        v_logits = model(mx.array([verify_seq]), cache, on_layer=layer_hook)
        _check_cancel(cancel)

        accepted = 0
        stop = False
        bonus_tok = None
        for idx, d_tok in enumerate(draft_toks):
            target_tok = _sample_from_logits(v_logits[:, idx, :], mx, sampler, processors, history)
            if target_tok == d_tok:
                accepted += 1
                if target_tok in eos:
                    stop = True
                    break
                gen_ids.append(target_tok)
                history.append(target_tok)
                if on_token:
                    on_token(tok.decode([target_tok]))
                if len(gen_ids) >= max_tokens:
                    stop = True
                    break
            else:
                bonus_tok = target_tok
                break

        if not stop and bonus_tok is None and len(gen_ids) < max_tokens:
            # All draft tokens matched -> take the bonus token from the final verify position
            bonus_tok = _sample_from_logits(
                v_logits[:, len(draft_toks), :], mx, sampler, processors, history
            )

        # Rewind unaccepted tail entries from target and draft KV caches
        unaccepted = len(draft_toks) - accepted
        if unaccepted > 0:
            _trim_cache_tail(cache, unaccepted)
            _trim_cache_tail(draft_cache, unaccepted)

        if stop or bonus_tok is None:
            break
        if bonus_tok in eos:
            break
        gen_ids.append(bonus_tok)
        history.append(bonus_tok)
        if on_token:
            on_token(tok.decode([bonus_tok]))
        if accepted == len(draft_toks) and draft_toks:
            # Feed the last accepted draft token into draft cache before bonus_tok
            draft_inner(mx.array([[draft_toks[-1]]]), draft_cache)
        cur_tok = bonus_tok

    return gen_ids


def _generate_streaming(
    model,
    tok,
    eos,
    messages,
    max_tokens,
    think,
    ctx_limit,
    on_token,
    on_layer,
    cancel=None,
    kv_state=None,
    draft_model=None,
    num_draft_tokens=4,
):
    import mlx.core as mx

    # Streaming path historically did not pass tools into the chat template.
    _, ids = _trim_prompt(tok, messages, think, max_tokens, ctx_limit, tools=None)
    _check_cancel(cancel)

    cache, prompt_ids, _ = _prepare_prompt_cache(model, ids, kv_state)
    sampler, processors = _build_streaming_sampler(model)

    def layer_hook(done, total, gb_read, elapsed):
        _check_cancel(cancel)
        if on_layer is not None:
            on_layer(done, total, gb_read, elapsed)

    gen_ids: list[int] = []
    draft = draft_model or getattr(model, "draft_model", None)
    try:
        if draft is not None:
            gen_ids = _generate_streaming_speculative(
                model,
                draft,
                tok,
                eos,
                ids,
                prompt_ids,
                cache,
                max_tokens,
                on_token,
                layer_hook,
                cancel,
                num_draft_tokens,
                sampler,
                processors,
                mx,
            )
        else:
            history = list(ids)
            logits = model(mx.array([prompt_ids]), cache, on_layer=layer_hook)
            for _ in range(max_tokens):
                _check_cancel(cancel)
                nxt = _sample_from_logits(logits[:, -1, :], mx, sampler, processors, history)
                if nxt in eos:
                    break
                piece = tok.decode([nxt])
                if on_token:
                    on_token(piece)
                gen_ids.append(nxt)
                history.append(nxt)
                logits = model(mx.array([[nxt]]), cache, on_layer=layer_hook)
    finally:
        _sync_kv_state(kv_state, cache, ids + gen_ids)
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
    kv_state=None,
    draft_model=None,
    num_draft_tokens=4,
) -> str:
    """Generate a reply. Host owns UX — no StatusLine or prints here."""
    streaming = getattr(model, "streaming", True)
    if not streaming:
        return _generate_resident(
            model,
            tok,
            messages,
            max_tokens,
            think,
            ctx_limit,
            on_token,
            tools=tools,
            cancel=cancel,
            kv_state=kv_state,
            draft_model=draft_model,
            num_draft_tokens=num_draft_tokens,
        )
    return _generate_streaming(
        model,
        tok,
        eos,
        messages,
        max_tokens,
        think,
        ctx_limit,
        on_token,
        on_layer,
        cancel=cancel,
        kv_state=kv_state,
        draft_model=draft_model,
        num_draft_tokens=num_draft_tokens,
    )
