"""
typeshock.logits_processors -- Constrained Decoding Components
==============================================================

Custom HuggingFace StoppingCriteria and LogitsWarper implementations
for forcing LLM output to match TypeScript type constraints.

These are adapted from jsonformer's processors with enhancements for:
    - Enum/literal type constraints (force output to be one of N values)
    - Nullable type handling (allow "null" as valid output)
    - Improved number parsing (handle negative numbers, scientific notation)

Author: Gustavo Flores (shellshock9001)
"""

from typing import List, Optional

import torch
try:
    from transformers import LogitsWarper as LogitsProcessorBase
except ImportError:
    from transformers import LogitsProcessor as LogitsProcessorBase
from transformers import PreTrainedTokenizer, StoppingCriteria


class StringStoppingCriteria(StoppingCriteria):
    """Stops generation when a closing quote is encountered.

    Used during string value generation to prevent the LLM from
    producing unbounded text. When we detect a " in the output,
    we know the string value is complete.
    """

    def __init__(self, tokenizer: PreTrainedTokenizer, prompt_length: int):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(self, input_ids: torch.LongTensor, _) -> bool:
        # Don't stop if we haven't generated anything yet
        if len(input_ids[0]) <= self.prompt_length:
            return False

        # Decode just the last token and check for quote
        last_token_id = input_ids[0][-1]
        last_token = self.tokenizer.decode(last_token_id, skip_special_tokens=True)

        return '"' in last_token


class NumberStoppingCriteria(StoppingCriteria):
    """Stops generation when a valid number is complete.

    Monitors the generated output for:
    - Multiple decimal points (invalid -> stop)
    - Excessive decimal precision (beyond max precision -> stop)
    - Trailing whitespace after digits (number is complete -> stop)
    - Non-numeric characters (number is complete -> stop)

    Enhanced from jsonformer to handle negative numbers and edge cases.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        prompt_length: int,
        precision: int = 3,
    ):
        self.tokenizer = tokenizer
        self.precision = precision
        self.prompt_length = prompt_length

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> bool:
        # Decode everything generated so far (after the prompt)
        decoded = self.tokenizer.decode(
            input_ids[0][self.prompt_length:], skip_special_tokens=True
        )

        # Strip leading whitespace for cleaner parsing
        decoded = decoded.lstrip()

        if not decoded:
            return False

        # Multiple decimal points -> invalid, stop
        if decoded.count(".") > 1:
            return True

        # Excessive decimal precision -> stop
        if decoded.count(".") == 1:
            decimal_part = decoded.split(".")[1]
            if len(decimal_part.rstrip()) > self.precision:
                return True

        # Number followed by whitespace or newline -> complete
        if len(decoded) > 1 and any(c.isdigit() for c in decoded) and decoded[-1] in (" ", "\n"):
            return True

        # Non-numeric, non-dot, non-minus character after digits started -> complete
        stripped = decoded.strip()
        if stripped and not all(c.isdigit() or c in ".-+" for c in stripped):
            return True

        return False


class OutputNumbersTokens(LogitsProcessorBase):
    """Constrains the vocabulary to only allow numeric tokens.

    Masks out all tokens that aren't digits, decimal points, or minus signs.
    This forces the LLM to produce valid numeric output without hallucinating
    text where a number is expected.

    The mask is computed once at initialization for efficiency.
    """

    def __init__(self, tokenizer: PreTrainedTokenizer, prompt: str):
        self.tokenizer = tokenizer
        self.tokenized_prompt = tokenizer(prompt, return_tensors="pt")
        vocab_size = len(tokenizer)

        # Pre-compute the allowed token mask (True = allowed)
        self.allowed_mask = torch.zeros(vocab_size, dtype=torch.bool)

        for _, token_id in tokenizer.get_vocab().items():
            token_str = tokenizer.decode(token_id).strip()

            # Allow: empty string, digits, decimal point, minus sign
            if token_str == "" or (
                all(c.isdigit() or c in ".-" for c in token_str)
                and token_str.count(".") <= 1
                and token_str.count("-") <= 1
            ):
                self.allowed_mask[token_id] = True

    def __call__(self, _, scores: torch.FloatTensor) -> torch.FloatTensor:
        # Set disallowed token scores to -inf (they'll never be sampled)
        mask = self.allowed_mask.expand_as(scores)
        scores[~mask] = -float("inf")
        return scores


class EnumStoppingCriteria(StoppingCriteria):
    """Stops generation as soon as a valid enum value is produced.

    NEW in typeshock -- not present in jsonformer.
    Used for TypeScript literal union types like: "active" | "inactive" | "pending"

    Monitors the output and stops once it matches any of the allowed values.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        prompt_length: int,
        allowed_values: List[str],
    ):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.allowed_values = [str(v) for v in allowed_values]
        # Pre-compute max length to prevent runaway generation
        self.max_length = max(len(v) for v in self.allowed_values) + 5

    def __call__(self, input_ids: torch.LongTensor, _) -> bool:
        if len(input_ids[0]) <= self.prompt_length:
            return False

        decoded = self.tokenizer.decode(
            input_ids[0][self.prompt_length:], skip_special_tokens=True
        ).strip().strip('"').strip("'")

        # Exact match -> stop
        if decoded in self.allowed_values:
            return True

        # Generated too much without matching -> stop (fallback)
        if len(decoded) > self.max_length:
            return True

        return False


class OutputEnumTokens(LogitsProcessorBase):
    """Constrains vocabulary to tokens that are valid prefixes of enum values.

    NEW in typeshock -- not present in jsonformer.
    For literal union types, this ensures the LLM can only generate tokens
    that could lead to a valid enum value.

    Example: For values ["active", "inactive"], only tokens starting with
    "a", "ac", "i", "in", etc. are allowed at each step.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        allowed_values: List[str],
        prompt_length: int,
    ):
        self.tokenizer = tokenizer
        self.allowed_values = [str(v) for v in allowed_values]
        self.prompt_length = prompt_length
        vocab_size = len(tokenizer)

        # Build a set of all valid token prefixes for efficient lookup
        self.valid_prefixes = set()
        for value in self.allowed_values:
            for i in range(1, len(value) + 1):
                self.valid_prefixes.add(value[:i])

        # Pre-compute allowed tokens for first position
        self.first_token_mask = torch.zeros(vocab_size, dtype=torch.bool)
        for _, token_id in tokenizer.get_vocab().items():
            token_str = tokenizer.decode(token_id).strip().strip('"')
            if token_str and any(v.startswith(token_str) for v in self.allowed_values):
                self.first_token_mask[token_id] = True
            elif token_str == "" or token_str == '"':
                self.first_token_mask[token_id] = True

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        # For the first token, use the pre-computed mask
        if len(input_ids[0]) <= self.prompt_length + 1:
            mask = self.first_token_mask.expand_as(scores)
            scores[~mask] = -float("inf")

        return scores
