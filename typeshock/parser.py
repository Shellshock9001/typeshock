"""
typeshock.parser -- TypeScript Interface Definition Parser
==========================================================

Parses TypeScript interface definitions into an internal schema representation
that the constrained decoder can walk. This is the bridge between TypeScript's
type system and jsonformer-style structured generation.

Supported TypeScript types:
    - string                 -> {"type": "string"}
    - number                 -> {"type": "number"}
    - boolean                -> {"type": "boolean"}
    - string[]               -> {"type": "array", "items": {"type": "string"}}
    - Array<string>          -> {"type": "array", "items": {"type": "string"}}
    - { nested: string }     -> {"type": "object", "properties": {...}}
    - Inline nested objects  -> recursively parsed
    - Optional fields (?)    -> {"type": "...", "optional": true}
    - string | null          -> {"type": "string", "nullable": true}
    - Union types            -> {"type": "union", "anyOf": [...]}
    - Literal types          -> {"type": "enum", "values": [...]}
    - Enum references        -> {"type": "enum", "values": [...]}
    - Tuple types            -> {"type": "tuple", "items": [...]}

Author: Gustavo Flores (shellshock9001)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union


# ---------------------------------------------------------------------------
# Internal Schema Representation
# ---------------------------------------------------------------------------

@dataclass
class TSField:
    """Represents a single field in a TypeScript interface."""
    name: str
    type_info: Dict[str, Any]
    optional: bool = False
    doc: Optional[str] = None


@dataclass
class TSInterface:
    """Represents a parsed TypeScript interface."""
    name: str
    fields: List[TSField] = field(default_factory=list)
    doc: Optional[str] = None

    def to_json_schema(self) -> Dict[str, Any]:
        """Convert to JSON Schema-compatible dict for the constrained decoder.

        This is the format the TypeShock engine consumes. It mirrors jsonformer's
        expected schema shape so the same recursive generation logic applies.
        """
        properties = {}
        required = []

        for f in self.fields:
            properties[f.name] = f.type_info
            if not f.optional:
                required.append(f.name)

        schema = {
            "type": "object",
            "properties": properties,
        }
        if required:
            schema["required"] = required

        return schema


# ---------------------------------------------------------------------------
# Tokenizer -- Splits TS source into tokens for the parser
# ---------------------------------------------------------------------------

# Token patterns for the TypeScript subset we support
_TOKEN_PATTERNS = [
    ("COMMENT_LINE", r"//[^\n]*"),
    ("COMMENT_BLOCK", r"/\*[\s\S]*?\*/"),
    ("KEYWORD", r"\b(interface|type|enum|export|extends|readonly)\b"),
    ("IDENT", r"[A-Za-z_$][A-Za-z0-9_$]*"),
    ("NUMBER_LIT", r"-?\d+(?:\.\d+)?"),
    ("STRING_LIT", r"""(?:"[^"]*"|'[^']*')"""),
    ("LBRACE", r"\{"),
    ("RBRACE", r"\}"),
    ("LBRACKET", r"\["),
    ("RBRACKET", r"\]"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("LANGLE", r"<"),
    ("RANGLE", r">"),
    ("SEMICOLON", r";"),
    ("COLON", r":"),
    ("COMMA", r","),
    ("PIPE", r"\|"),
    ("QUESTION", r"\?"),
    ("EQUALS", r"="),
    ("ELLIPSIS", r"\.\.\."),
    ("DOT", r"\."),
    ("NEWLINE", r"\n"),
    ("WS", r"[ \t\r]+"),
]

_TOKEN_RE = re.compile("|".join(f"(?P<{name}>{pattern})" for name, pattern in _TOKEN_PATTERNS))


@dataclass
class Token:
    kind: str
    value: str
    pos: int


def tokenize(source: str) -> List[Token]:
    """Tokenize a TypeScript interface definition string.

    Strips comments and whitespace, returning only meaningful tokens.
    This is intentionally a SUBSET parser -- we're not building a full
    TypeScript compiler, just enough to parse interface declarations.
    """
    tokens = []
    for match in _TOKEN_RE.finditer(source):
        kind = match.lastgroup
        value = match.group()

        # Skip whitespace, newlines, and comments -- they're noise
        if kind in ("WS", "NEWLINE", "COMMENT_LINE", "COMMENT_BLOCK"):
            continue

        tokens.append(Token(kind=kind, value=value, pos=match.start()))

    return tokens


# ---------------------------------------------------------------------------
# Recursive Descent Parser
# ---------------------------------------------------------------------------

class _Parser:
    """Recursive descent parser for TypeScript interface definitions.

    Grammar (simplified):
        program        -> (interface | type_alias | enum)*
        interface      -> 'interface' IDENT '{' field_list '}'
        field_list     -> (field ';'|',')*
        field          -> IDENT '?'? ':' type_expr
        type_expr      -> union_type
        union_type     -> primary_type ('|' primary_type)*
        primary_type   -> array_type
        array_type     -> base_type ('[]')*
        base_type      -> 'string' | 'number' | 'boolean'
                        | 'null' | 'undefined'
                        | string_literal | number_literal
                        | generic_type
                        | object_type
                        | tuple_type
                        | IDENT  (reference to another interface/type)
        generic_type   -> 'Array' '<' type_expr '>'
                        | 'Record' '<' type_expr ',' type_expr '>'
        object_type    -> '{' field_list '}'
        tuple_type     -> '[' type_expr (',' type_expr)* ']'
    """

    def __init__(self, tokens: List[Token], enums: Optional[Dict[str, List[Any]]] = None):
        self.tokens = tokens
        self.pos = 0
        self.enums = enums or {}
        self.interfaces: Dict[str, TSInterface] = {}

    # -- Utility methods --

    def peek(self) -> Optional[Token]:
        """Look at the current token without consuming it."""
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def advance(self) -> Token:
        """Consume and return the current token."""
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def expect(self, kind: str) -> Token:
        """Consume a token of the expected kind, or raise an error."""
        token = self.peek()
        if token is None:
            raise SyntaxError(f"Unexpected end of input, expected {kind}")
        if token.kind != kind:
            raise SyntaxError(
                f"Expected {kind} but got {token.kind} ('{token.value}') at position {token.pos}"
            )
        return self.advance()

    def match(self, kind: str, value: Optional[str] = None) -> bool:
        """Check if the current token matches kind (and optionally value)."""
        token = self.peek()
        if token is None:
            return False
        if token.kind != kind:
            return False
        if value is not None and token.value != value:
            return False
        return True

    # -- Top-level parsing --

    def parse_program(self) -> Dict[str, TSInterface]:
        """Parse one or more interface/type/enum declarations."""
        while self.peek() is not None:
            # Skip 'export' keyword if present
            if self.match("KEYWORD", "export"):
                self.advance()

            if self.match("KEYWORD", "interface"):
                iface = self.parse_interface()
                self.interfaces[iface.name] = iface
            elif self.match("KEYWORD", "enum"):
                self.parse_enum()
            elif self.match("KEYWORD", "type"):
                self.parse_type_alias()
            else:
                # Skip unknown tokens gracefully
                self.advance()

        return self.interfaces

    def parse_interface(self) -> TSInterface:
        """Parse: interface Name { field; field; ... }"""
        self.expect("KEYWORD")  # 'interface'
        name_token = self.expect("IDENT")

        # Handle 'extends' clause (skip the parent name, we inline)
        if self.match("KEYWORD", "extends"):
            self.advance()
            self.expect("IDENT")  # parent interface name (TODO: merge fields)

        self.expect("LBRACE")
        fields = self.parse_field_list()
        self.expect("RBRACE")

        return TSInterface(name=name_token.value, fields=fields)

    def parse_enum(self) -> None:
        """Parse: enum Name { A = 'val', B = 'val', ... }

        Stores enum values in self.enums for reference in type expressions.
        """
        self.expect("KEYWORD")  # 'enum'
        name_token = self.expect("IDENT")
        self.expect("LBRACE")

        values = []
        while not self.match("RBRACE"):
            member = self.expect("IDENT")

            if self.match("EQUALS"):
                self.advance()
                val_token = self.advance()
                # Strip quotes from string literals
                val = val_token.value.strip("'\"")
                values.append(val)
            else:
                # Numeric enum -- use the member name as value
                values.append(member.value)

            # Skip comma separator
            if self.match("COMMA"):
                self.advance()

        self.expect("RBRACE")
        self.enums[name_token.value] = values

    def parse_type_alias(self) -> None:
        """Parse: type Name = type_expr;

        Treats simple type aliases as single-field interfaces for now.
        Complex union types are stored as enums if all members are literals.
        """
        self.expect("KEYWORD")  # 'type'
        name_token = self.expect("IDENT")
        self.expect("EQUALS")

        type_info = self.parse_type_expr()

        # If it's a union of string literals, store as enum
        if type_info.get("type") == "enum":
            self.enums[name_token.value] = type_info["values"]

        # Skip trailing semicolon
        if self.match("SEMICOLON"):
            self.advance()

    # -- Field parsing --

    def parse_field_list(self) -> List[TSField]:
        """Parse a sequence of fields inside { ... }."""
        fields = []

        while not self.match("RBRACE"):
            if self.peek() is None:
                raise SyntaxError("Unexpected end of input inside interface body")

            # Handle 'readonly' modifier
            if self.match("KEYWORD", "readonly"):
                self.advance()

            # In TypeScript, keywords like 'type', 'export', 'readonly' are
            # valid field names inside object/interface bodies. Real-world APIs
            # (Stripe, GitHub, OpenAI, K8s) all use 'type' as a field name.
            # We must accept both IDENT and KEYWORD tokens here.
            token = self.peek()
            if token is not None and token.kind in ("IDENT", "KEYWORD"):
                name_token = self.advance()
            else:
                name_token = self.expect("IDENT")  # will raise a clear error

            # Check for optional marker '?'
            optional = False
            if self.match("QUESTION"):
                self.advance()
                optional = True

            self.expect("COLON")
            type_info = self.parse_type_expr()

            if optional:
                type_info["optional"] = True

            fields.append(TSField(name=name_token.value, type_info=type_info, optional=optional))

            # Skip semicolons and commas between fields
            while self.match("SEMICOLON") or self.match("COMMA"):
                self.advance()

        return fields

    # -- Type expression parsing --

    def parse_type_expr(self) -> Dict[str, Any]:
        """Parse a type expression, handling unions (A | B | C)."""
        left = self.parse_primary_type()

        # Check for union: type1 | type2 | ...
        if self.match("PIPE"):
            variants = [left]
            while self.match("PIPE"):
                self.advance()
                variants.append(self.parse_primary_type())

            # Special case: T | null -> mark as nullable
            non_null = [v for v in variants if v.get("type") != "null"]
            has_null = any(v.get("type") == "null" for v in variants)

            if has_null and len(non_null) == 1:
                result = non_null[0].copy()
                result["nullable"] = True
                return result

            # Special case: all string literals -> enum
            if all(v.get("type") == "literal" for v in variants):
                return {"type": "enum", "values": [v["value"] for v in variants]}

            # General union
            return {"type": "union", "anyOf": variants}

        return left

    def parse_primary_type(self) -> Dict[str, Any]:
        """Parse a primary type, handling array suffixes (type[])."""
        base = self.parse_base_type()

        # Handle array suffix: string[] or string[][]
        while self.match("LBRACKET"):
            self.advance()
            self.expect("RBRACKET")
            base = {"type": "array", "items": base}

        return base

    def parse_base_type(self) -> Dict[str, Any]:
        """Parse a base (non-array, non-union) type expression."""
        token = self.peek()

        if token is None:
            raise SyntaxError("Unexpected end of input in type expression")

        # -- Primitive types --
        if token.kind == "IDENT":
            if token.value == "string":
                self.advance()
                return {"type": "string"}
            elif token.value == "number":
                self.advance()
                return {"type": "number"}
            elif token.value == "boolean":
                self.advance()
                return {"type": "boolean"}
            elif token.value in ("null", "undefined"):
                self.advance()
                return {"type": "null"}

            # -- Generic types: Array<T>, Record<K,V> --
            elif token.value == "Array":
                self.advance()
                self.expect("LANGLE")
                item_type = self.parse_type_expr()
                self.expect("RANGLE")
                return {"type": "array", "items": item_type}

            elif token.value == "Record":
                self.advance()
                self.expect("LANGLE")
                _key_type = self.parse_type_expr()  # Key type (usually string)
                self.expect("COMMA")
                value_type = self.parse_type_expr()
                self.expect("RANGLE")
                return {"type": "object", "additionalProperties": value_type}

            # -- Enum reference --
            elif token.value in self.enums:
                self.advance()
                return {"type": "enum", "values": self.enums[token.value]}

            # -- Reference to another interface --
            elif token.value in self.interfaces:
                self.advance()
                return self.interfaces[token.value].to_json_schema()

            # -- Unknown identifier: treat as string (graceful degradation) --
            else:
                self.advance()
                return {"type": "string", "_ref": token.value}

        # -- String literal type: "active" | "inactive" --
        elif token.kind == "STRING_LIT":
            self.advance()
            return {"type": "literal", "value": token.value.strip("'\"'"), "base": "string"}

        # -- Number literal type: 0 | 1 | 2 --
        elif token.kind == "NUMBER_LIT":
            self.advance()
            val = float(token.value) if "." in token.value else int(token.value)
            return {"type": "literal", "value": val, "base": "number"}

        # -- Inline object type: { key: type; ... } --
        elif token.kind == "LBRACE":
            self.advance()
            fields = self.parse_field_list()
            self.expect("RBRACE")
            iface = TSInterface(name="__inline__", fields=fields)
            return iface.to_json_schema()

        # -- Tuple type: [string, number] --
        elif token.kind == "LBRACKET":
            self.advance()
            items = [self.parse_type_expr()]
            while self.match("COMMA"):
                self.advance()
                items.append(self.parse_type_expr())
            self.expect("RBRACKET")
            return {"type": "tuple", "items": items}

        # -- Parenthesized type: (string | number) --
        elif token.kind == "LPAREN":
            self.advance()
            inner = self.parse_type_expr()
            self.expect("RPAREN")
            return inner

        else:
            raise SyntaxError(
                f"Unexpected token {token.kind} ('{token.value}') at position {token.pos}"
            )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_typescript_interface(source: str) -> Dict[str, Any]:
    """Parse a TypeScript interface definition and return a JSON Schema-compatible dict.

    This is the main entry point for converting TypeScript types to the schema
    format that TypeShock's constrained decoder consumes.

    Args:
        source: TypeScript source containing one or more interface definitions.

    Returns:
        JSON Schema-compatible dict. If multiple interfaces are defined,
        returns the schema for the LAST one (assumed to be the root type).

    Example:
        >>> schema = parse_typescript_interface('''
        ...     interface User {
        ...         name: string;
        ...         age: number;
        ...         hobbies: string[];
        ...     }
        ... ''')
        >>> schema
        {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "number"},
                "hobbies": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["name", "age", "hobbies"]
        }
    """
    tokens = tokenize(source)
    parser = _Parser(tokens)
    interfaces = parser.parse_program()

    if not interfaces:
        raise ValueError("No interface definitions found in the provided TypeScript source")

    # Return the last interface's schema (root type convention)
    last_interface = list(interfaces.values())[-1]
    return last_interface.to_json_schema()
