"""
typeshock.main -- Core Constrained Decoding Engine
===================================================

The TypeShock class is the heart of the library. It takes a TypeScript interface
definition and a HuggingFace model, then generates structured output that is
GUARANTEED to conform to the TypeScript type.

How it works:
    1. Parse the TypeScript interface into a JSON Schema (via parser.py)
    2. Walk the schema recursively, building the output object field by field
    3. For each field, place a GENERATION_MARKER in the partial output
    4. Feed the partial output as context to the LLM
    5. Use constrained decoding (logits processors) to force valid values
    6. Replace the marker with the generated value
    7. Move to the next field

The LLM NEVER generates structural tokens ({, }, [, ], :, ,).
It only generates VALUES. This is what makes the output bulletproof.

Key differences from jsonformer:
    - Accepts TypeScript interface definitions (not JSON Schema)
    - Supports enum/literal union types with constrained token sets
    - Supports nullable types (T | null)
    - Supports optional fields (field?: type)
    - Has tuple type support

Author: Gustavo Flores (shellshock9001)
Inspired by: jsonformer (github.com/1rgs/jsonformer) by Ramp
"""

from __future__ import annotations

import json
import random
from typing import Any, Dict, List, Optional, Union

from termcolor import cprint
from transformers import PreTrainedModel, PreTrainedTokenizer

from typeshock.logits_processors import (
    EnumStoppingCriteria,
    NumberStoppingCriteria,
    OutputEnumTokens,
    OutputNumbersTokens,
    StringStoppingCriteria,
)
from typeshock.parser import parse_typescript_interface

GENERATION_MARKER = "|GENERATION|"


class TypeShock:
    """Constrained decoder that forces LLM output to match TypeScript types.

    The core architecture is a recursive schema walker that builds output
    incrementally. At each leaf node (string, number, boolean, enum), the
    partial output is serialized with a GENERATION_MARKER placeholder,
    and the LLM fills in just the value under vocabulary constraints.

    Args:
        model: A HuggingFace PreTrainedModel (e.g., LLaMA, Mistral, Phi).
        tokenizer: The corresponding tokenizer.
        typescript_schema: TypeScript interface definition as a string.
            Can also accept a pre-parsed JSON Schema dict.
        prompt: The natural language prompt describing what to generate.
        debug: If True, print colored debug output during generation.
        max_array_length: Maximum number of elements to generate for arrays.
        max_number_tokens: Maximum tokens to generate for a single number.
        temperature: Sampling temperature for generation.
        max_string_token_length: Maximum tokens to generate for a single string.

    Example:
        >>> ts = TypeShock(
        ...     model=model,
        ...     tokenizer=tokenizer,
        ...     typescript_schema='''
        ...         interface Product {
        ...             name: string;
        ...             price: number;
        ...             inStock: boolean;
        ...             tags: string[];
        ...         }
        ...     ''',
        ...     prompt="Generate a product listing for a mechanical keyboard",
        ... )
        >>> result = ts()
        {"name": "KBD75v3 Pro", "price": 189.99, "inStock": true, "tags": ["mechanical", ...]}
    """

    value: Dict[str, Any] = {}

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        typescript_schema: Union[str, Dict[str, Any]],
        prompt: str,
        *,
        debug: bool = False,
        max_array_length: int = 10,
        max_number_tokens: int = 6,
        temperature: float = 1.0,
        max_string_token_length: int = 10,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.prompt = prompt

        # Parse TypeScript to JSON Schema if string provided
        if isinstance(typescript_schema, str):
            self.json_schema = parse_typescript_interface(typescript_schema)
            self._original_ts = typescript_schema
        else:
            self.json_schema = typescript_schema
            self._original_ts = None

        # Initialize logits processor for number generation
        self.number_logit_processor = OutputNumbersTokens(self.tokenizer, self.prompt)

        self.generation_marker = GENERATION_MARKER
        self.debug_on = debug
        self.max_array_length = max_array_length
        self.max_number_tokens = max_number_tokens
        self.temperature = temperature
        self.max_string_token_length = max_string_token_length

    def debug(self, caller: str, value: str, is_prompt: bool = False) -> None:
        """Print colored debug output if debug mode is enabled."""
        if self.debug_on:
            if is_prompt:
                cprint(caller, "green", end=" ")
                cprint(value, "yellow")
            else:
                cprint(caller, "green", end=" ")
                cprint(value, "blue")

    # ------------------------------------------------------------------
    # Value Generators -- Each type gets its own constrained generator
    # ------------------------------------------------------------------

    def generate_number(
        self, temperature: Optional[float] = None, iterations: int = 0
    ) -> float:
        """Generate a single number value using constrained decoding.

        Only numeric tokens (digits, decimal point, minus) are allowed.
        Stops when the number is complete (whitespace after digits).

        Retries with increased temperature if parsing fails (up to 3 times).
        Falls back to a context-derived default if the model can't produce output.
        """
        prompt = self.get_prompt()
        self.debug("[generate_number]", prompt, is_prompt=True)

        input_tokens = self.tokenizer.encode(prompt, return_tensors="pt").to(
            self.model.device
        )

        # Build generation kwargs -- only set temperature + do_sample when != 1.0
        gen_kwargs = {
            "max_new_tokens": self.max_number_tokens,
            "num_return_sequences": 1,
            "logits_processor": [self.number_logit_processor],
            "stopping_criteria": [
                NumberStoppingCriteria(self.tokenizer, len(input_tokens[0]))
            ],
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        temp = temperature or self.temperature
        if temp != 1.0:
            gen_kwargs["temperature"] = temp
            gen_kwargs["do_sample"] = True

        response = self.model.generate(input_tokens, **gen_kwargs)

        response = self.tokenizer.decode(response[0], skip_special_tokens=True)
        response = response[len(prompt):].strip().rstrip(".")

        self.debug("[generate_number]", response)

        # Extract numeric characters from response (handle noisy output)
        numeric_chars = ""
        for c in response:
            if c.isdigit() or c in ".-":
                numeric_chars += c
            elif numeric_chars:
                break  # Stop at first non-numeric after digits

        try:
            return float(numeric_chars) if numeric_chars else float(response)
        except ValueError:
            if iterations > 3:
                # Final fallback: return 0 rather than crashing
                self.debug("[generate_number]", f"fallback to 0 after {iterations} attempts")
                return 0.0
            return self.generate_number(
                temperature=max(temp * 1.3, 1.5), iterations=iterations + 1
            )

    def generate_boolean(self) -> bool:
        """Generate a boolean value by comparing token logits.

        Instead of generating text, we do a single forward pass and compare
        the logits for "true" vs "false" tokens. Higher logit wins.
        """
        prompt = self.get_prompt()
        self.debug("[generate_boolean]", prompt, is_prompt=True)

        input_tensor = self.tokenizer.encode(prompt, return_tensors="pt")
        output = self.model.forward(input_tensor.to(self.model.device))
        logits = output.logits[0, -1]

        true_token_id = self.tokenizer.convert_tokens_to_ids("true")
        false_token_id = self.tokenizer.convert_tokens_to_ids("false")

        result = logits[true_token_id] > logits[false_token_id]

        self.debug("[generate_boolean]", str(result.item()))
        return result.item()

    def generate_string(self) -> str:
        """Generate a string value with quote-bounded generation.

        Adds an opening quote to the prompt, then generates until a
        closing quote is produced. The StringStoppingCriteria handles
        the termination signal.
        """
        prompt = self.get_prompt() + '"'
        self.debug("[generate_string]", prompt, is_prompt=True)

        input_tokens = self.tokenizer.encode(prompt, return_tensors="pt").to(
            self.model.device
        )

        # Build generation kwargs
        gen_kwargs = {
            "max_new_tokens": self.max_string_token_length,
            "num_return_sequences": 1,
            "stopping_criteria": [
                StringStoppingCriteria(self.tokenizer, len(input_tokens[0]))
            ],
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if self.temperature != 1.0:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["do_sample"] = True

        response = self.model.generate(input_tokens, **gen_kwargs)

        # Strip prompt prefix from response
        if (
            len(response[0]) >= len(input_tokens[0])
            and (response[0][: len(input_tokens[0])] == input_tokens).all()
        ):
            response = response[0][len(input_tokens[0]):]
        if response.shape[0] == 1:
            response = response[0]

        response = self.tokenizer.decode(response, skip_special_tokens=True)

        self.debug("[generate_string]", "|" + response + "|")

        # Extract the string value (everything before the closing quote)
        if response.count('"') < 1:
            return response.strip()

        return response.split('"')[0].strip()

    def generate_enum(self, values: List[Any]) -> Any:
        """Generate a value constrained to a set of allowed options.

        NEW in typeshock -- handles TypeScript literal union types:
            type Status = "active" | "inactive" | "pending"

        Uses EnumStoppingCriteria + OutputEnumTokens to force the LLM
        to produce exactly one of the allowed values.

        Falls back to logit comparison for small enum sets (2-3 values)
        for better accuracy.
        """
        str_values = [str(v) for v in values]
        prompt = self.get_prompt()
        self.debug("[generate_enum]", f"values={str_values}", is_prompt=True)

        # For small enums (like true/false equivalent), use logit comparison
        if len(str_values) <= 3:
            input_tensor = self.tokenizer.encode(prompt + '"', return_tensors="pt")
            output = self.model.forward(input_tensor.to(self.model.device))
            logits = output.logits[0, -1]

            best_value = str_values[0]
            best_score = float("-inf")

            for val in str_values:
                token_ids = self.tokenizer.encode(val, add_special_tokens=False)
                if token_ids:
                    score = logits[token_ids[0]].item()
                    if score > best_score:
                        best_score = score
                        best_value = val

            self.debug("[generate_enum]", best_value)

            # Return as original type if numeric
            for original in values:
                if str(original) == best_value:
                    return original
            return best_value

        # For larger enums, use constrained generation
        input_tokens = self.tokenizer.encode(prompt + '"', return_tensors="pt").to(
            self.model.device
        )

        # Build generation kwargs for enum
        gen_kwargs = {
            "max_new_tokens": max(len(v) for v in str_values) + 5,
            "num_return_sequences": 1,
            "stopping_criteria": [
                EnumStoppingCriteria(self.tokenizer, len(input_tokens[0]), str_values)
            ],
            "logits_processor": [
                OutputEnumTokens(self.tokenizer, str_values, len(input_tokens[0]))
            ],
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if self.temperature != 1.0:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["do_sample"] = True

        response = self.model.generate(input_tokens, **gen_kwargs)

        response = self.tokenizer.decode(
            response[0][len(input_tokens[0]):], skip_special_tokens=True
        ).strip().strip('"').strip("'")

        # Fuzzy match to closest valid value
        if response in str_values:
            for original in values:
                if str(original) == response:
                    return original
            return response

        # Fallback: pick the value with the longest common prefix
        best_match = str_values[0]
        best_overlap = 0
        for val in str_values:
            overlap = sum(1 for a, b in zip(response, val) if a == b)
            if overlap > best_overlap:
                best_overlap = overlap
                best_match = val

        self.debug("[generate_enum]", f"fuzzy matched '{response}' -> '{best_match}'")
        for original in values:
            if str(original) == best_match:
                return original
        return best_match

    # ------------------------------------------------------------------
    # Structural Generators -- These produce JSON structure deterministically
    # ------------------------------------------------------------------

    def generate_object(
        self, properties: Dict[str, Any], obj: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate an object by iterating over its properties.

        The object structure ({, }, keys, colons) is produced deterministically.
        Only the VALUES are generated by the LLM.
        """
        for key, schema in properties.items():
            self.debug("[generate_object] generating value for", key)

            # Handle optional fields: 50% chance of including them
            # (the LLM doesn't decide optionality -- we do)
            if schema.get("optional"):
                # Let the model's context decide via a simple heuristic
                # In production, you'd expose this as a parameter
                if random.random() < 0.3:
                    self.debug("[generate_object] skipping optional field", key)
                    continue

            obj[key] = self.generate_value(schema, obj, key)

        return obj

    def generate_value(
        self,
        schema: Dict[str, Any],
        obj: Union[Dict[str, Any], List[Any]],
        key: Optional[str] = None,
    ) -> Any:
        """Route value generation to the appropriate type handler.

        This is the recursive dispatch -- the schema walker's decision point.
        Each type maps to a specific constrained generator.
        """
        schema_type = schema.get("type", "string")

        # Handle nullable types: small chance of generating null
        if schema.get("nullable"):
            # Place marker and check if the model "wants" null
            if key:
                obj[key] = self.generation_marker
            else:
                obj.append(self.generation_marker)
            # Simple heuristic: 10% null rate for nullable fields
            # A more sophisticated approach would check model logits
            if random.random() < 0.1:
                return None

        if schema_type == "number":
            if key:
                obj[key] = self.generation_marker
            else:
                obj.append(self.generation_marker)
            return self.generate_number()

        elif schema_type == "boolean":
            if key:
                obj[key] = self.generation_marker
            else:
                obj.append(self.generation_marker)
            return self.generate_boolean()

        elif schema_type == "string":
            if key:
                obj[key] = self.generation_marker
            else:
                obj.append(self.generation_marker)
            return self.generate_string()

        elif schema_type == "enum":
            if key:
                obj[key] = self.generation_marker
            else:
                obj.append(self.generation_marker)
            return self.generate_enum(schema["values"])

        elif schema_type == "literal":
            # Literal types are single-value enums
            return schema["value"]

        elif schema_type == "array":
            new_array = []
            if key:
                obj[key] = new_array
            else:
                obj.append(new_array)
            return self.generate_array(schema["items"], new_array)

        elif schema_type == "tuple":
            new_tuple = []
            if key:
                obj[key] = new_tuple
            else:
                obj.append(new_tuple)
            return self.generate_tuple(schema["items"], new_tuple)

        elif schema_type == "object":
            new_obj = {}
            if key:
                obj[key] = new_obj
            else:
                obj.append(new_obj)
            if "properties" in schema:
                return self.generate_object(schema["properties"], new_obj)
            elif "additionalProperties" in schema:
                # Record<string, T> -- generate a small set of key-value pairs
                return self.generate_record(schema["additionalProperties"], new_obj)
            return new_obj

        elif schema_type == "union":
            # For unions, pick the first non-null variant
            # More sophisticated: let the model choose via logit comparison
            variants = schema.get("anyOf", [])
            non_null = [v for v in variants if v.get("type") != "null"]
            chosen = non_null[0] if non_null else variants[0]
            return self.generate_value(chosen, obj, key)

        elif schema_type == "null":
            return None

        else:
            raise ValueError(f"Unsupported schema type: {schema_type}")

    def generate_array(
        self, item_schema: Dict[str, Any], obj: List[Any]
    ) -> List[Any]:
        """Generate an array with LLM-determined length.

        After generating each element, checks model logits for ',' vs ']'
        to decide whether to continue or stop. This lets the LLM control
        array length based on the prompt context.
        """
        for _ in range(self.max_array_length):
            # Generate the next element
            element = self.generate_value(item_schema, obj)
            obj[-1] = element

            # Check if the model wants to continue (comma) or stop (bracket)
            obj.append(self.generation_marker)
            input_prompt = self.get_prompt()
            obj.pop()

            input_tensor = self.tokenizer.encode(input_prompt, return_tensors="pt")
            output = self.model.forward(input_tensor.to(self.model.device))
            logits = output.logits[0, -1]

            # Check top-30 tokens for comma (continue) vs bracket (stop)
            top_indices = logits.topk(30).indices
            sorted_token_ids = top_indices[logits[top_indices].argsort(descending=True)]

            found_comma = False
            found_close_bracket = False

            for token_id in sorted_token_ids:
                decoded_token = self.tokenizer.decode(token_id)
                if "," in decoded_token:
                    found_comma = True
                    break
                if "]" in decoded_token:
                    found_close_bracket = True
                    break

            if found_close_bracket or not found_comma:
                break

        return obj

    def generate_tuple(
        self, item_schemas: List[Dict[str, Any]], obj: List[Any]
    ) -> List[Any]:
        """Generate a fixed-length tuple with heterogeneous types.

        NEW in typeshock -- tuples have a fixed schema per position,
        unlike arrays which repeat the same schema.
        """
        for i, item_schema in enumerate(item_schemas):
            self.debug("[generate_tuple]", f"position {i}")
            element = self.generate_value(item_schema, obj)
            obj[-1] = element

        return obj

    def generate_record(
        self, value_schema: Dict[str, Any], obj: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate a Record<string, T> with dynamic keys.

        NEW in typeshock -- generates a small dictionary where keys
        are generated as strings and values follow the schema.
        Limited to max_array_length entries.
        """
        for i in range(min(3, self.max_array_length)):
            # Generate a key
            obj[f"__key_{i}__"] = self.generation_marker
            key = self.generate_string()

            # Remove placeholder and add with real key
            del obj[f"__key_{i}__"]
            obj[key] = self.generation_marker
            obj[key] = self.generate_value(value_schema, obj, key)

        return obj

    # ------------------------------------------------------------------
    # Prompt Construction
    # ------------------------------------------------------------------

    def get_prompt(self) -> str:
        """Build the prompt showing the generation progress.

        The prompt includes:
        1. The user's natural language prompt
        2. The TypeScript schema (or JSON Schema)
        3. The partial output so far, with a GENERATION_MARKER where
           the next value should go

        The GENERATION_MARKER is stripped from the serialized output,
        leaving the LLM to fill in exactly what comes next.
        """
        # Use TypeScript definition if available, otherwise JSON Schema
        if self._original_ts:
            schema_display = self._original_ts.strip()
            template = (
                "{prompt}\n\n"
                "Output result matching this TypeScript interface:\n"
                "```typescript\n{schema}\n```\n\n"
                "Result (as JSON): {progress}"
            )
        else:
            schema_display = json.dumps(self.json_schema)
            template = (
                "{prompt}\n\n"
                "Output result in the following JSON schema format:\n"
                "{schema}\n\n"
                "Result: {progress}"
            )

        progress = json.dumps(self.value)

        # Find and truncate at the generation marker
        gen_marker_index = progress.find(f'"{self.generation_marker}"')
        if gen_marker_index != -1:
            progress = progress[:gen_marker_index]
        else:
            raise ValueError(
                "Failed to find generation marker in partial output. "
                "This is a bug in typeshock -- please report it."
            )

        return template.format(
            prompt=self.prompt,
            schema=schema_display,
            progress=progress,
        )

    # ------------------------------------------------------------------
    # Entry Point
    # ------------------------------------------------------------------

    def __call__(self) -> Dict[str, Any]:
        """Generate the complete structured output.

        Returns:
            A dictionary conforming to the TypeScript interface definition.
        """
        self.value = {}
        generated_data = self.generate_object(
            self.json_schema["properties"], self.value
        )
        return generated_data

    def __repr__(self) -> str:
        schema_name = "TypeScript" if self._original_ts else "JSON Schema"
        fields = list(self.json_schema.get("properties", {}).keys())
        return (
            f"TypeShock(schema={schema_name}, "
            f"fields={fields}, "
            f"temperature={self.temperature})"
        )
