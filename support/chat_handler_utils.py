"""Shared helpers for custom MTMD and Jinja2 text chat handlers."""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union


def merge_stop_tokens(stop: Optional[Union[str, List[str]]], token: str) -> List[str]:
    """Append ``token`` to ``stop`` sequences without duplicates."""
    if stop is None:
        items: List[str] = []
    elif isinstance(stop, str):
        items = [stop] if stop else []
    else:
        items = list(stop)
    if token and token not in items:
        items.append(token)
    return items


def redact_response_thinking(
    response: Any,
    text_redactor: Callable[[Any], Any],
) -> Any:
    """Redact thinking content in place from a dict-shaped chat completion response.

    Non-dict or streamed responses are returned unchanged. ``reasoning_content`` is
    cleared on every message so hidden reasoning cannot leak through.
    """
    if not isinstance(response, dict):
        return response
    for choice in response.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        for key in ("message", "delta"):
            message = choice.get(key)
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = text_redactor(content)
            elif isinstance(content, list):
                message["content"] = [
                    text_redactor(part) if isinstance(part, str) else part
                    for part in content
                ]
            for reasoning_key in ("reasoning_content", "reasoning"):
                if reasoning_key in message:
                    message[reasoning_key] = None
    return response


def resolve_mtmd_base_handler(*preferred_names: str) -> Any:
    """Resolve the best available MTMD chat handler base class from ``llama_cpp``."""
    modules = []
    for mod_path in ("llama_cpp.llama_chat_format", "llama_cpp.llama_multimodal"):
        try:
            modules.append(__import__(mod_path, fromlist=["*"]))
        except Exception:
            continue
    # Preferred names win across all modules before falling back to Generic/MTMD.
    for name in (*preferred_names, "GenericMTMDChatHandler", "MTMDChatHandler"):
        for mod in modules:
            cls = getattr(mod, name, None)
            if cls is not None:
                return cls
    return object


def _resolve_llama_tokens(llama: Any, default_eos_token: str) -> Tuple[str, str, Optional[List[int]], Dict[str, str]]:
    """Extract eos/bos strings, stop_token_ids, and special_tokens_map from a Llama instance."""
    eos_id = llama.token_eos() if hasattr(llama, "token_eos") else -1
    bos_id = llama.token_bos() if hasattr(llama, "token_bos") else -1
    eos_token = default_eos_token
    bos_token = ""
    special_tokens_map: Dict[str, str] = {}

    model = getattr(llama, "_model", None)
    if model is not None:
        if eos_id != -1:
            eos_token = model.token_get_text(eos_id) or default_eos_token
        if bos_id != -1:
            bos_token = model.token_get_text(bos_id) or ""
        token_getters = {
            "eot_token": "token_eot",
            "sep_token": "token_sep",
            "nl_token": "token_nl",
            "pad_token": "token_pad",
            "mask_token": "token_mask",
        }
        for key, method in token_getters.items():
            getter = getattr(llama, method, None)
            if callable(getter):
                tid = getter()
                if tid != -1:
                    text = model.token_get_text(tid)
                    if text:
                        special_tokens_map[key] = text

    stop_token_ids = [tid for tid in (eos_id,) if tid != -1] or None
    return eos_token, bos_token, stop_token_ids, special_tokens_map


def build_jinja_text_chat_handler(
    fallback_template: str,
    default_eos_token: str,
    prepare_template_kwargs: Callable[[Dict[str, Any]], None],
    response_redactor: Optional[Callable[[Any], Any]] = None,
) -> Optional[Callable[..., Any]]:
    """Build a text-only chat completion handler backed by ``Jinja2ChatFormatter``.

    Returns ``None`` if the installed ``llama_cpp`` lacks ``Jinja2ChatFormatter`` or
    ``chat_formatter_to_chat_completion_handler``.
    """
    try:
        from llama_cpp import llama_chat_format as lcf
    except Exception:
        return None

    if not (hasattr(lcf, "Jinja2ChatFormatter") and hasattr(lcf, "chat_formatter_to_chat_completion_handler")):
        return None

    # Keyed by id(llama); keep a strong ref to the Llama so a freed instance's
    # id cannot be reused by a new Llama and pick up a stale handler.
    cached: Dict[int, Tuple[Any, Any]] = {}

    def _text_chat_handler(*, llama: Any, messages: Any, **kwargs: Any) -> Any:
        cache_key = id(llama)
        cached_entry = cached.get(cache_key)
        inner_handler = cached_entry[1] if cached_entry is not None and cached_entry[0] is llama else None
        if inner_handler is None:
            metadata = getattr(llama, "metadata", None) or {}
            template = metadata.get("tokenizer.chat_template") or fallback_template
            eos_token, bos_token, stop_token_ids, special_tokens_map = _resolve_llama_tokens(
                llama, default_eos_token
            )

            def _make_formatter(tmpl_str: str) -> Any:
                formatter_kwargs: Dict[str, Any] = {
                    "template": tmpl_str,
                    "eos_token": eos_token,
                    "bos_token": bos_token,
                    "stop_token_ids": stop_token_ids,
                }
                if special_tokens_map:
                    try:
                        return lcf.Jinja2ChatFormatter(
                            special_tokens_map=special_tokens_map, **formatter_kwargs
                        )
                    except TypeError:
                        return lcf.Jinja2ChatFormatter(**formatter_kwargs)
                return lcf.Jinja2ChatFormatter(**formatter_kwargs)

            try:
                base_formatter = _make_formatter(template)
            except Exception:
                if template == fallback_template:
                    raise
                base_formatter = _make_formatter(fallback_template)

            def _wrapped_formatter(**fmt_kwargs: Any) -> Any:
                prepare_template_kwargs(fmt_kwargs)
                res = base_formatter(**fmt_kwargs)
                res.stop = merge_stop_tokens(res.stop, default_eos_token)
                return res

            inner_handler = lcf.chat_formatter_to_chat_completion_handler(_wrapped_formatter)
            cached[cache_key] = (llama, inner_handler)

        response = inner_handler(llama=llama, messages=messages, **kwargs)
        if response_redactor is not None:
            response = response_redactor(response)
        return response

    return _text_chat_handler
