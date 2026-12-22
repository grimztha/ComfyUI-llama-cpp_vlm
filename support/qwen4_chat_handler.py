"""Dedicated chat template and chat handlers for Qwen4 (including Qwen4-35B-A3B).

Supports both multimodal (MTMD) image/video chat with ``mmproj`` and text-only chat
with ``mmproj="None"``. Qwen4 defaults to thinking mode (``reasoning_effort="high"``)
in its GGUF template, so the non-thinking ``Qwen4`` flavour explicitly injects
``enable_thinking=False`` into the template context and redacts any thinking block
or ``reasoning_content`` from the response, while ``Qwen4-Thinking`` sets
``enable_thinking=True`` and preserves thinking output.
"""

import re
from typing import Any, Optional

try:
    from .chat_handler_utils import (
        build_jinja_text_chat_handler,
        merge_stop_tokens,
        redact_response_thinking as _redact_response_dict,
        resolve_mtmd_base_handler,
    )
except ImportError:
    from support.chat_handler_utils import (
        build_jinja_text_chat_handler,
        merge_stop_tokens,
        redact_response_thinking as _redact_response_dict,
        resolve_mtmd_base_handler,
    )

_BaseMTMDHandler = resolve_mtmd_base_handler("Qwen4ChatHandler")

QWEN4_EOS_TOKEN = "<|im_end|>"
QWEN4_PAD_TOKEN = "<|endoftext|>"

QWEN4_THINK_BLOCK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)
QWEN4_THINK_UNCLOSED_PATTERN = re.compile(r"<think>.*$", re.DOTALL)
QWEN4_OUTPUT_TOKENS_TO_STRIP = (
    QWEN4_EOS_TOKEN,
    QWEN4_PAD_TOKEN,
)


def redact_qwen4_thinking_output(text: Any) -> Any:
    """Strip ``<think>`` blocks, unclosed thinking tags, and residual EOS/pad tokens.

    Non-string values are returned unchanged.
    """
    if not isinstance(text, str) or not text:
        return text
    cleaned = QWEN4_THINK_BLOCK_PATTERN.sub("", text)
    cleaned = QWEN4_THINK_UNCLOSED_PATTERN.sub("", cleaned)
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[-1]
    for tok in QWEN4_OUTPUT_TOKENS_TO_STRIP:
        cleaned = cleaned.replace(tok, "")
    return cleaned.strip()


def redact_qwen4_response_thinking(response: Any) -> Any:
    """Redact thinking blocks and ``reasoning_content`` from a non-thinking Qwen4 response."""
    return _redact_response_dict(response, redact_qwen4_thinking_output)


# Fallback Qwen4 ChatML Jinja2 template used when a GGUF omits tokenizer.chat_template.
# Supports enable_thinking, reasoning_effort (xhigh/high/low/off), preserve_thinking,
# multimodal image/video tags (<|vision_start|>...<|vision_end|>), and tool calls.
QWEN4_FALLBACK_CHAT_TEMPLATE = (
    "{%- set eff_enable = enable_thinking if enable_thinking is defined else none -%}\n"
    "{%- set eff_effort = reasoning_effort if reasoning_effort is defined else none -%}\n"
    "{%- if eff_enable is not none and eff_enable is not boolean -%}\n"
    '    {{- raise_exception("Unexpected enable_thinking: " ~ eff_enable) -}}\n'
    "{%- endif -%}\n"
    "{%- if eff_effort is not none and eff_effort not in (\'xhigh\', \'high\', \'low\', \'off\') -%}\n"
    '    {{- raise_exception("Unexpected reasoning_effort: " ~ eff_effort) -}}\n'
    "{%- endif -%}\n"
    "{%- if eff_enable is none -%}\n"
    '    {%- set thinking_on = (eff_effort != \'off\') -%}\n'
    "{%- elif eff_enable -%}\n"
    '    {%- if eff_effort == \'off\' -%}\n'
    '        {{- raise_exception("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off") -}}\n'
    "    {%- endif -%}\n"
    "    {%- set thinking_on = true -%}\n"
    "{%- else -%}\n"
    '    {%- if eff_effort is not none and eff_effort != \'off\' -%}\n'
    '        {{- raise_exception("Conflicting thinking settings: enable_thinking=false with reasoning_effort=" ~ eff_effort) -}}\n'
    "    {%- endif -%}\n"
    "    {%- set thinking_on = false -%}\n"
    "{%- endif -%}\n"
    "{%- macro render_content(content) -%}\n"
    "    {%- if content is string -%}\n"
    "        {{- content -}}\n"
    "    {%- elif content is iterable and content is not mapping -%}\n"
    "        {%- for item in content -%}\n"
    "            {%- if item is string -%}\n"
    "                {{- item -}}\n"
    '            {%- elif item.type is defined and item.type in ("image", "input_image", "image_url") or "image_url" in item or "image" in item -%}\n'
    '                {{- "<|vision_start|><|image_pad|><|vision_end|>" -}}\n'
    '            {%- elif item.type is defined and item.type in ("video", "video_url") or "video_url" in item or "video" in item -%}\n'
    '                {{- "<|vision_start|><|video_pad|><|vision_end|>" -}}\n'
    '            {%- elif "text" in item -%}\n'
    "                {{- item.text -}}\n"
    "            {%- endif -%}\n"
    "        {%- endfor -%}\n"
    "    {%- endif -%}\n"
    "{%- endmacro -%}\n"
    "{%- if tools and tools is iterable and tools is not mapping -%}\n"
    '    {{- "<|im_start|>system\\n" -}}\n'
    '    {%- if messages and messages[0].role == "system" -%}\n'
    "        {{- render_content(messages[0].content) ~ \"\\n\\n\" -}}\n"
    "    {%- endif -%}\n"
    '    {{- "# Tools\\n\\nYou have access to the following functions:\\n\\n<tools>" -}}\n'
    "    {%- for tool in tools -%}\n"
    '        {{- "\\n" ~ (tool | tojson) -}}\n'
    "    {%- endfor -%}\n"
    '    {{- "\\n</tools>\\n\\nIf you choose to call a function ONLY reply in the following format with NO suffix:\\n\\n<tool_call>\\n<function=example_name>\\n<parameter=example_param>\\nvalue\\n</parameter>\\n</function>\\n</tool_call><|im_end|>\\n" -}}\n'
    "{%- elif messages and messages[0].role == \"system\" -%}\n"
    '    {{- "<|im_start|>system\\n" ~ render_content(messages[0].content) ~ "<|im_end|>\\n" -}}\n'
    "{%- endif -%}\n"
    "{%- set ns = namespace(last_query_index=-1) -%}\n"
    "{%- for message in messages -%}\n"
    '    {%- if message.role == "user" -%}\n'
    "        {%- set ns.last_query_index = loop.index0 -%}\n"
    "    {%- endif -%}\n"
    "{%- endfor -%}\n"
    "{%- for message in messages -%}\n"
    '    {%- if loop.first and message.role == "system" -%}\n'
    '    {%- elif message.role in ("user", "system") -%}\n'
    '        {{- "<|im_start|>" ~ message.role ~ "\\n" ~ render_content(message.content) ~ "<|im_end|>\\n" -}}\n'
    '    {%- elif message.role == "assistant" -%}\n'
    "        {%- set body = render_content(message.content) -%}\n"
    '        {%- set rc = (message.reasoning_content if message.reasoning_content is defined and message.reasoning_content else "") | trim -%}\n'
    "        {%- if rc and ((preserve_thinking is defined and preserve_thinking is true) or loop.index0 > ns.last_query_index) -%}\n"
    '            {{- "<|im_start|>assistant\\n<think>\\n" ~ rc ~ "\\n</think>\\n\\n" ~ body -}}\n'
    "        {%- else -%}\n"
    '            {{- "<|im_start|>assistant\\n" ~ body -}}\n'
    "        {%- endif -%}\n"
    "        {%- if message.tool_calls -%}\n"
    "            {%- for tc in message.tool_calls -%}\n"
    "                {%- set fn = tc.function if tc.function is defined else tc -%}\n"
    '                {{- "\\n<tool_call>\\n<function=" ~ fn.name ~ ">\\n" -}}\n'
    "                {%- if fn.arguments is defined and fn.arguments is mapping -%}\n"
    "                    {%- for k, v in fn.arguments | items -%}\n"
    '                        {{- "<parameter=" ~ k ~ ">\\n" ~ (v if v is string else (v | tojson)) ~ "\\n</parameter>\\n" -}}\n'
    "                    {%- endfor -%}\n"
    "                {%- endif -%}\n"
    '                {{- "</function>\\n</tool_call>" -}}\n'
    "            {%- endfor -%}\n"
    "        {%- endif -%}\n"
    '        {{- "<|im_end|>\\n" -}}\n'
    '    {%- elif message.role == "tool" -%}\n'
    '        {%- if loop.previtem is not defined or loop.previtem.role != "tool" -%}\n'
    '            {{- "<|im_start|>user" -}}\n'
    "        {%- endif -%}\n"
    '        {{- "\\n<tool_response>\\n" ~ render_content(message.content) ~ "\\n</tool_response>" -}}\n'
    '        {%- if loop.last or loop.nextitem.role != "tool" -%}\n'
    '            {{- "<|im_end|>\\n" -}}\n'
    "        {%- endif -%}\n"
    "    {%- else -%}\n"
    '        {{- raise_exception("Unexpected message role: " ~ message.role) -}}\n'
    "    {%- endif -%}\n"
    "{%- endfor -%}\n"
    "{%- if add_generation_prompt is not defined or add_generation_prompt -%}\n"
    '    {{- "<|im_start|>assistant\\n" -}}\n'
    "    {%- if not thinking_on -%}\n"
    '        {{- "<think>\\n\\n</think>\\n\\n" -}}\n'
    "    {%- else -%}\n"
    '        {{- "<think>\\n" -}}\n'
    "    {%- endif -%}\n"
    "{%- endif -%}\n"
)


class Qwen4ChatHandler(_BaseMTMDHandler):
    """MTMD chat handler for Qwen4 / Qwen4-35B-A3B with explicit thinking toggle and redaction.

    Uses the GGUF's built-in chat template when ``chat_format=None`` (falling back to
    ``QWEN4_FALLBACK_CHAT_TEMPLATE`` if absent), passes ``enable_thinking`` in
    ``extra_template_arguments``, and redacts any leaked ``<think>`` blocks or
    ``reasoning_content`` when ``enable_thinking=False``.
    """

    QWEN4_EOS_TOKEN = QWEN4_EOS_TOKEN
    CHAT_FORMAT = QWEN4_FALLBACK_CHAT_TEMPLATE

    _base_media_tags = list(getattr(_BaseMTMDHandler, "KNOWN_MEDIA_TAGS", []))
    KNOWN_MEDIA_TAGS = list(_base_media_tags)
    for _tag in ("< |vision_start|>", "< |image_pad|>", "< |video_pad|>", "< |vision_end|>"):
        if _tag not in KNOWN_MEDIA_TAGS:
            KNOWN_MEDIA_TAGS.append(_tag)
    del _base_media_tags, _tag

    def __init__(
        self,
        mmproj_path: Optional[str] = None,
        enable_thinking: bool = False,
        chat_format: Optional[str] = None,
        **kwargs: Any,
    ):
        self.enable_thinking = bool(enable_thinking)
        extra_args = dict(kwargs.pop("extra_template_arguments", None) or {})
        extra_args["enable_thinking"] = self.enable_thinking
        # Avoid Qwen4 template conflict when enable_thinking=False and reasoning_effort is set.
        if not self.enable_thinking:
            extra_args.pop("reasoning_effort", None)
        kwargs["extra_template_arguments"] = extra_args

        if _BaseMTMDHandler is object:
            self.mmproj_path = mmproj_path
            self.chat_format = chat_format if chat_format is not None else self.CHAT_FORMAT
            self.extra_template_arguments = extra_args
            return

        try:
            super().__init__(chat_format=chat_format, mmproj_path=mmproj_path, **kwargs)
        except TypeError:
            super().__init__(mmproj_path=mmproj_path, **kwargs)
        if not isinstance(getattr(self, "extra_template_arguments", None), dict):
            self.extra_template_arguments = extra_args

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
            else:
                raise

    def __call__(self, **kwargs: Any):
        """Inject Qwen4 enable_thinking and stop tokens, redacting thinking when disabled."""
        if _BaseMTMDHandler is object:
            raise RuntimeError("Qwen4ChatHandler requires an MTMD chat handler base from llama_cpp")
        extra_args = getattr(self, "extra_template_arguments", None)
        if isinstance(extra_args, dict):
            extra_args["enable_thinking"] = self.enable_thinking
            if not self.enable_thinking:
                extra_args.pop("reasoning_effort", None)
        kwargs["stop"] = merge_stop_tokens(kwargs.get("stop"), self.QWEN4_EOS_TOKEN)
        response = super().__call__(**kwargs)
        if not self.enable_thinking:
            response = redact_qwen4_response_thinking(response)
        return response


def create_qwen4_text_chat_handler(enable_thinking: bool = False):
    """Create a text-only chat completion handler for Qwen4 / Qwen4-35B-A3B.

    Qwen4's built-in GGUF chat template defaults to thinking enabled
    (``reasoning_effort="high"``). This handler renders the model's template (falling back
    to ``QWEN4_FALLBACK_CHAT_TEMPLATE``) with ``enable_thinking`` explicitly set, and
    redacts any thinking block / ``reasoning_content`` when ``enable_thinking=False``.
    """
    think_flag = bool(enable_thinking)

    def _prepare_kwargs(fmt_kwargs: dict) -> None:
        fmt_kwargs["enable_thinking"] = think_flag
        if not think_flag:
            fmt_kwargs.pop("reasoning_effort", None)

    return build_jinja_text_chat_handler(
        fallback_template=QWEN4_FALLBACK_CHAT_TEMPLATE,
        default_eos_token=QWEN4_EOS_TOKEN,
        prepare_template_kwargs=_prepare_kwargs,
        response_redactor=redact_qwen4_response_thinking if not think_flag else None,
    )
