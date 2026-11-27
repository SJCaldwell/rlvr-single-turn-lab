"""Shared prompt rendering matching the frozen off_reason (thinking off + written plan) baseline."""

from collections.abc import Mapping
from typing import Any

from rlvr_eval.data import prompt_messages

PLAN_SUFFIX = (
    "\n\nBefore the final code block, reason through the problem in prose. "
    "Explain your approach and check the key edge cases. "
    "Then put the complete Python solution in one fenced code block."
)


def render_prompt_tokens(
    tokenizer: Any,
    row: Mapping[str, Any],
    *,
    prompt_suffix: str = PLAN_SUFFIX,
    enable_thinking: bool = False,
) -> list[int]:
    """Render prompt tokens identically across training rollouts and held-out evals."""
    messages = [dict(message) for message in prompt_messages(row)]
    if not messages or messages[-1]["role"] != "user":
        raise ValueError(f"Expected final message role to be 'user' for task {row.get('id')!r}")
    if prompt_suffix:
        messages[-1]["content"] = messages[-1]["content"] + prompt_suffix
    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        return_dict=False,
    )
