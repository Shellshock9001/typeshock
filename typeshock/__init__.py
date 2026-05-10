"""
typeshock - A Bulletproof Way to Generate Structured Output from LLMs Using TypeScript Types

Constrained decoding that forces LLM output to conform to TypeScript interface
definitions. The LLM never generates structure -- only fills in values.

Inspired by jsonformer (github.com/1rgs/jsonformer) by Ramp.
Built by Gustavo Flores (shellshock9001).

Usage:
    from typeshock import TypeShock

    ts = TypeShock(
        model=model,
        tokenizer=tokenizer,
        typescript_schema=\"\"\"
            interface User {
                name: string;
                age: number;
                active: boolean;
            }
        \"\"\",
        prompt="Generate a user profile for a software engineer",
    )
    result = ts()
    # {"name": "Alice Chen", "age": 28, "active": true}
"""

from typeshock.main import TypeShock
from typeshock.parser import parse_typescript_interface

__all__ = ["TypeShock", "parse_typescript_interface"]
__version__ = "0.1.0"
__author__ = "Gustavo Flores <shellshock9001@gmail.com>"
