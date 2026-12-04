"""Dedicated chat template and chat handler for Thinking Machines Inkling 2 Mini.

Supports both multimodal (MTMD) image chat with ``mmproj`` and text-only chat,
matching the ``thinkingmachines/Inkling-2-Mini`` Jinja2 template and special
tokens while allowing clean toggling of ``reasoning_effort`` between ``"none"``
(default ``Inkling2``) and ``"high"`` (``Inkling2-Thinking``).
"""

import re
from typing import Any, Dict, List, Optional, Union

try:
    from llama_cpp.llama_chat_format import GenericMTMDChatHandler as _BaseMTMDHandler
except Exception:
    try:
        from llama_cpp.llama_multimodal import GenericMTMDChatHandler as _BaseMTMDHandler
    except Exception:
        try:
            from llama_cpp.llama_chat_format import MTMDChatHandler as _BaseMTMDHandler
        except Exception:
            _BaseMTMDHandler = object

INKLING2_EOS_TOKEN = "<|content_model_end_sampling|>"
INKLING2_END_MESSAGE_TOKEN = "<|end_message|>"
INKLING2_IMAGE_TAG = "<|content_image|><|unused_200054|>"
INKLING2_THINKING_START_TOKEN = "<|content_thinking|>"
INKLING2_TEXT_START_TOKEN = "<|content_text|>"

INKLING2_THINK_BLOCK_PATTERN = re.compile(r"<\|content_thinking\|>.*?<\|end_message\|>", re.DOTALL)
INKLING2_THINK_UNCLOSED_PATTERN = re.compile(r"<\|content_thinking\|>.*$", re.DOTALL)
INKLING2_OUTPUT_TOKENS_TO_STRIP = (
    "<|message_model|>",
    "<|content_text|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
)


def is_non_thinking_effort(effort: Any) -> bool:
    """True when ``effort`` selects thinking disabled (``"none"`` / ``0`` / ``0.0``)."""
    if effort is None:
        return False
    if isinstance(effort, str):
        return effort.strip().lower() in ("none", "0", "0.0")
    try:
        return float(effort) == 0.0
    except (TypeError, ValueError):
        return False


def redact_inkling2_thinking_output(text: Any) -> Any:
    """Strip the Inkling 2 thinking block and residual special tokens from output text.

    In the non-thinking flavour the model may still emit a
    ``<|content_thinking|>`` segment inline in the output, so the raw text is cleaned
    back to plain answer text. The input is returned unchanged if it is not a string.
    """
    if not isinstance(text, str) or not text:
        return text
    cleaned = INKLING2_THINK_BLOCK_PATTERN.sub("", text)
    cleaned = INKLING2_THINK_UNCLOSED_PATTERN.sub("", cleaned)
    for tok in INKLING2_OUTPUT_TOKENS_TO_STRIP:
        cleaned = cleaned.replace(tok, "")
    return cleaned.strip()


def redact_response_thinking(response: Any) -> Any:
    """Redact thinking content in place from a non-thinking chat completion response.

    Only dict-shaped, non-streamed responses are processed; anything else is returned
    unchanged. ``reasoning_content`` is cleared so no hidden reasoning leaks through.
    """
    try:
        if not isinstance(response, dict):
            return response
        for choice in response.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if not isinstance(message, dict):
                continue
            if isinstance(message.get("content"), str):
                message["content"] = redact_inkling2_thinking_output(message["content"])
            if "reasoning_content" in message:
                message["reasoning_content"] = None
    except Exception:
        pass
    return response

# Aligned with thinkingmachines/Inkling-2-Mini chat_template.jinja (with HF
# training-only {% generation %} blocks omitted so it compiles on all Jinja2
# sandboxes, while preserving identical inference rendering).
INKLING2_CHAT_TEMPLATE = (
    '{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}\n'
    '{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "tool": "<|message_tool|>"} -%}\n'
    "\n"
    "{%- macro emit_thinking_effort() -%}\n"
    "    {%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}\n"
    "    {%- if eff is string -%}\n"
    "        {%- set key = eff | trim -%}\n"
    "        {%- if key not in effort_map -%}\n"
    '            {{- raise_exception("Unknown reasoning_effort: " ~ eff) -}}\n'
    "        {%- endif -%}\n"
    "        {%- set num = effort_map[key] -%}\n"
    "    {%- else -%}\n"
    "        {%- set num = eff | float -%}\n"
    "    {%- endif -%}\n"
    "    {%- if num < 0.0 or num > 0.99 -%}\n"
    '        {{- raise_exception("reasoning_effort must be in [0.0, 0.99]") -}}\n'
    "    {%- endif -%}\n"
    '    {{- "<|message_system|><|content_text|>Thinking effort level: " -}}\n'
    "    {%- if num == 0.0 -%}0{%- else -%}{{ num }}{%- endif -%}\n"
    '    {{- "<|end_message|>" -}}\n'
    "{%- endmacro -%}\n"
    "\n"
    "{%- if tools -%}\n"
    "    {%- set tool_state = namespace(specs=[]) -%}\n"
    "    {%- for tool in tools -%}\n"
    "        {%- set fn = tool.function if tool.function is defined else tool -%}\n"
    "        {%- set spec = {\n"
    '            "description": (fn.description if fn.description is defined and fn.description else ""),\n'
    '            "name": fn.name,\n'
    '            "parameters": (fn.parameters if fn.parameters is defined and fn.parameters else {}),\n'
    '            "type": (tool.type if tool.type is defined and tool.type else "function"),\n'
    "        } -%}\n"
    "        {%- set tool_state.specs = tool_state.specs + [spec] -%}\n"
    "    {%- endfor -%}\n"
    '    {{- "<|message_system|>tool_declare<|content_xml|>" -}}\n'
    '    {{- tool_state.specs | tojson(sort_keys=true, separators=(",", ":")) -}}\n'
    '    {{- "<|end_message|>" -}}\n'
    "{%- endif -%}\n"
    "\n"
    "{%- set state = namespace(effort_emitted=false) -%}\n"
    "{%- for message in messages -%}\n"
    "    {%- if message.role not in role_token -%}\n"
    '        {{- raise_exception("Unknown message role: " ~ message.role) -}}\n'
    "    {%- endif -%}\n"
    '    {%- if not state.effort_emitted and message.role != "system" -%}\n'
    "        {{- emit_thinking_effort() -}}\n"
    "        {%- set state.effort_emitted = true -%}\n"
    "    {%- endif -%}\n"
    "\n"
    "    {%- set header = namespace(text=role_token[message.role]) -%}\n"
    '    {%- if message.role == "tool" -%}\n'
    "        {%- if message.name is defined and message.name -%}\n"
    "            {%- set header.text = header.text ~ message.name -%}\n"
    "        {%- elif message.tool_call_id is defined and message.tool_call_id -%}\n"
    "            {%- for prev in messages -%}\n"
    '                {%- if prev.role == "assistant" and prev.tool_calls -%}\n'
    "                    {%- for tc in prev.tool_calls -%}\n"
    "                        {%- if tc.id is defined and tc.id == message.tool_call_id and tc.function.name is defined -%}\n"
    "                            {%- set header.text = header.text ~ tc.function.name -%}\n"
    "                        {%- endif -%}\n"
    "                    {%- endfor -%}\n"
    "                {%- endif -%}\n"
    "            {%- endfor -%}\n"
    "        {%- endif -%}\n"
    '    {%- elif message.role == "assistant" and message.name is defined and message.name -%}\n'
    "        {%- set header.text = header.text ~ message.name -%}\n"
    "    {%- endif -%}\n"
    "    {%- set rtok = header.text -%}\n"
    "\n"
    '    {%- if message.role == "assistant" and message.reasoning_content is defined and message.reasoning_content -%}\n'
    '        {{- rtok ~ "<|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}\n'
    "    {%- endif -%}\n"
    "\n"
    '    {%- if message.content is string and (message.content or not (message.role == "assistant" and (message.tool_calls or message.reasoning_content))) -%}\n'
    '        {{- rtok ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}\n'
    "    {%- elif message.content -%}\n"
    "        {%- for part in message.content -%}\n"
    "            {%- if part is string -%}\n"
    '                {{- rtok ~ "<|content_text|>" ~ part ~ "<|end_message|>" -}}\n'
    '            {%- elif part.type is not defined or part.type in ("text", "input_text") -%}\n'
    '                {%- set text_part = (part.text if part.text is defined and part.text is string else "") -%}\n'
    '                {{- rtok ~ "<|content_text|>" ~ text_part ~ "<|end_message|>" -}}\n'
    '            {%- elif part.type in ("image", "input_image", "image_url") -%}\n'
    '                {%- if message.role not in ("user", "tool") -%}\n'
    '                    {{- raise_exception("Image content is only supported for user and tool messages") -}}\n'
    "                {%- endif -%}\n"
    '                {{- rtok ~ "<|content_image|><|unused_200054|><|end_message|>" -}}\n'
    '            {%- elif part.type in ("audio", "input_audio", "audio_url") -%}\n'
    '                {{- raise_exception("Inkling 2 does not accept audio input") -}}\n'
    "            {%- else -%}\n"
    '                {{- raise_exception("Unsupported content part type: " ~ part.type) -}}\n'
    "            {%- endif -%}\n"
    "        {%- endfor -%}\n"
    "    {%- endif -%}\n"
    "\n"
    '    {%- if message.role == "assistant" and message.tool_calls -%}\n'
    "        {%- for tc in message.tool_calls -%}\n"
    "            {%- set fn = tc.function -%}\n"
    "            {%- if fn.name is not defined or fn.name is not string -%}\n"
    '                {{- raise_exception("tool call function name must be a string") -}}\n'
    "            {%- endif -%}\n"
    "            {%- if message.name is defined and message.name and message.name != fn.name -%}\n"
    '                {{- raise_exception("assistant name " ~ message.name ~ " does not match its tool call " ~ fn.name) -}}\n'
    "            {%- endif -%}\n"
    "            {%- set args = fn.arguments if fn.arguments is defined and fn.arguments else {} -%}\n"
    "            {%- if args is string -%}\n"
    '                {{- raise_exception("tool call arguments must be a parsed object, not a JSON string; canonicalize upstream") -}}\n'
    "            {%- endif -%}\n"
    "            {%- if args is not mapping -%}\n"
    '                {{- raise_exception("tool call arguments must be an object") -}}\n'
    "            {%- endif -%}\n"
    '            {{- "<|message_model|>" ~ fn.name ~ "<|content_invoke_tool_json|>" -}}\n'
    '            {{- \'{"name":\' ~ (fn.name | tojson(sort_keys=true, separators=(",", ":"))) ~ \',"args":\' -}}\n'
    '            {{- "{" -}}\n'
    "            {%- for key, value in args | dictsort(case_sensitive=true) -%}\n"
    '                {{- (key | tojson) ~ ":" ~ (value | tojson(separators=(",", ":"))) -}}\n'
    "                {%- if not loop.last -%},{%- endif -%}\n"
    "            {%- endfor -%}\n"
    '            {{- "}}<|end_message|>" -}}\n'
    "        {%- endfor -%}\n"
    "    {%- endif -%}\n"
    "\n"
    '    {%- if message.role == "assistant" -%}\n'
    '        {{- "<|content_model_end_sampling|>" -}}\n'
    "    {%- endif -%}\n"
    "{%- endfor -%}\n"
    "\n"
    "{%- if not state.effort_emitted -%}\n"
    "    {{- emit_thinking_effort() -}}\n"
    "{%- endif -%}\n"
)


def _merge_stop_tokens(stop: Optional[Union[str, List[str]]], token: str) -> List[str]:
    """Append ``token`` to ``stop`` sequences without duplicates."""
    if stop is None:
        items: List[str] = []
    elif isinstance(stop, str):
        items = [stop] if stop else []
    else:
        items = list(stop)
    if token not in items:
        items.append(token)
    return items


class Inkling2ChatHandler(_BaseMTMDHandler):
    """MTMD chat handler for Inkling 2 Mini with explicit template and effort control.

    In the non-thinking flavour, thinking output is redacted from the response content.
    """

    INKLING2_EOS_TOKEN = INKLING2_EOS_TOKEN
    INKLING2_END_MESSAGE_TOKEN = INKLING2_END_MESSAGE_TOKEN
    INKLING2_IMAGE_TAG = INKLING2_IMAGE_TAG
    CHAT_FORMAT = INKLING2_CHAT_TEMPLATE

    _base_media_tags = list(getattr(_BaseMTMDHandler, "KNOWN_MEDIA_TAGS", []))
    KNOWN_MEDIA_TAGS = (
        _base_media_tags
        if INKLING2_IMAGE_TAG in _base_media_tags
        else _base_media_tags + [INKLING2_IMAGE_TAG]
    )

    def __init__(
        self,
        mmproj_path: Optional[str] = None,
        enable_thinking: bool = False,
        reasoning_effort: Optional[Union[str, float]] = None,
        chat_format: Optional[str] = None,
        **kwargs: Any,
    ):
        self.enable_thinking = bool(enable_thinking)
        if reasoning_effort is None:
            reasoning_effort = "high" if self.enable_thinking else "none"
        self.reasoning_effort = reasoning_effort

        extra_args = dict(kwargs.pop("extra_template_arguments", None) or {})
        extra_args.setdefault("reasoning_effort", self.reasoning_effort)
        kwargs["extra_template_arguments"] = extra_args

        if _BaseMTMDHandler is object:
            self.mmproj_path = mmproj_path
            self.chat_format = chat_format if chat_format is not None else self.CHAT_FORMAT
            self.extra_template_arguments = extra_args
            return

        # Only pass chat_format if the parent accepts it (GenericMTMDChatHandler does;
        # plain MTMDChatHandler subclasses use CHAT_FORMAT directly).
        try:
            super().__init__(chat_format=chat_format, mmproj_path=mmproj_path, **kwargs)
        except TypeError:
            super().__init__(mmproj_path=mmproj_path, **kwargs)

    def _change_chat_template(self, new_template: str):
        """Compile Jinja templates with IgnoreGenerationTags and custom tojson support."""
        try:
            from llama_cpp.llama_chat_format import ImmutableSandboxedEnvironment, Jinja2ChatFormatter

            environment = ImmutableSandboxedEnvironment(
                trim_blocks=True,
                lstrip_blocks=True,
                extensions=[Jinja2ChatFormatter.IgnoreGenerationTags, "jinja2.ext.loopcontrols"],
            )
            environment.filters["tojson"] = Jinja2ChatFormatter.tojson
            environment.globals["raise_exception"] = Jinja2ChatFormatter.raise_exception
            environment.globals["strftime_now"] = Jinja2ChatFormatter.strftime_now
            self.chat_template = environment.from_string(new_template)
        except Exception:
            if hasattr(super(), "_change_chat_template"):
                super()._change_chat_template(new_template)

    def __call__(self, **kwargs: Any):
        """Inject Inkling 2 reasoning_effort and stop tokens into the MTMD request."""
        extra_args = getattr(self, "extra_template_arguments", None)
        if isinstance(extra_args, dict):
            extra_args.setdefault("reasoning_effort", self.reasoning_effort)
        kwargs["stop"] = _merge_stop_tokens(kwargs.get("stop"), self.INKLING2_EOS_TOKEN)
        response = super().__call__(**kwargs)
        # Non-thinking flavour: redact any thinking the model still emits inline.
        if is_non_thinking_effort(self.reasoning_effort):
            response = redact_response_thinking(response)
        return response


def create_inkling2_text_chat_handler(
    enable_thinking: bool = False,
    reasoning_effort: Optional[Union[str, float]] = None,
):
    """Create a text-only chat completion handler for Inkling 2 Mini.

    When ``mmproj`` is not loaded, ``Llama.create_chat_completion`` uses the GGUF's
    template without passing ``reasoning_effort``, which causes Inkling 2 Mini to
    default to ``0.9`` (thinking enabled). This handler renders the model's template
    (falling back to ``INKLING2_CHAT_TEMPLATE``) with ``reasoning_effort`` explicitly set.

    Since this handler exists to get plain text output from a system prompt plus user
    input (not a chatbot conversation), a non-thinking flavour (``enable_thinking=False``)
    also redacts any thinking the model still emits inline from the response content.
    """
    try:
        from llama_cpp import llama_chat_format as lcf
    except Exception:
        return None

    if not (hasattr(lcf, "Jinja2ChatFormatter") and hasattr(lcf, "chat_formatter_to_chat_completion_handler")):
        return None

    effort = ("high" if enable_thinking else "none") if reasoning_effort is None else reasoning_effort
    cached: Dict[int, Any] = {}

    def _inkling2_text_chat_handler(*, llama, messages, **kwargs):
        cache_key = id(llama)
        inner_handler = cached.get(cache_key)
        if inner_handler is None:
            metadata = getattr(llama, "metadata", None) or {}
            template = metadata.get("tokenizer.chat_template") or INKLING2_CHAT_TEMPLATE

            eos_id = llama.token_eos() if hasattr(llama, "token_eos") else -1
            bos_id = llama.token_bos() if hasattr(llama, "token_bos") else -1
            eos_token = INKLING2_EOS_TOKEN
            bos_token = ""
            if hasattr(llama, "_model") and llama._model is not None:
                if eos_id != -1:
                    eos_token = llama._model.token_get_text(eos_id) or INKLING2_EOS_TOKEN
                if bos_id != -1:
                    bos_token = llama._model.token_get_text(bos_id) or ""

            stop_token_ids = [tid for tid in (eos_id,) if tid != -1] or None
            base_formatter = lcf.Jinja2ChatFormatter(
                template=template,
                eos_token=eos_token,
                bos_token=bos_token,
                stop_token_ids=stop_token_ids,
            )

            def _formatter_with_effort(**fmt_kwargs):
                fmt_kwargs.setdefault("reasoning_effort", effort)
                res = base_formatter(**fmt_kwargs)
                res.stop = _merge_stop_tokens(res.stop, INKLING2_EOS_TOKEN)
                return res

            inner_handler = lcf.chat_formatter_to_chat_completion_handler(_formatter_with_effort)
            cached[cache_key] = inner_handler

        response = inner_handler(llama=llama, messages=messages, **kwargs)
        # Non-thinking flavour: redact any thinking the model still emits inline.
        if is_non_thinking_effort(effort):
            response = redact_response_thinking(response)
        return response

    return _inkling2_text_chat_handler
