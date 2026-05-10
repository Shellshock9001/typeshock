"""
Tests for typeshock.parser -- TypeScript Interface Parser
==========================================================

Comprehensive test suite covering all supported TypeScript type constructs.
These tests verify the parser without requiring a model -- pure unit tests.

Author: Gustavo Flores (shellshock9001)
"""

import pytest

from typeshock.parser import parse_typescript_interface, tokenize, _Parser, TSInterface


# ---------------------------------------------------------------------------
# Tokenizer Tests
# ---------------------------------------------------------------------------

class TestTokenizer:
    """Verify the lexer produces correct token streams."""

    def test_simple_interface(self):
        tokens = tokenize("interface User { name: string; }")
        kinds = [t.kind for t in tokens]
        assert kinds == ["KEYWORD", "IDENT", "LBRACE", "IDENT", "COLON", "IDENT", "SEMICOLON", "RBRACE"]

    def test_strips_comments(self):
        source = """
        // This is a comment
        interface User {
            /* block comment */
            name: string;
        }
        """
        tokens = tokenize(source)
        kinds = [t.kind for t in tokens]
        assert "COMMENT_LINE" not in kinds
        assert "COMMENT_BLOCK" not in kinds

    def test_optional_field(self):
        tokens = tokenize("age?: number")
        kinds = [t.kind for t in tokens]
        assert "QUESTION" in kinds

    def test_array_brackets(self):
        tokens = tokenize("tags: string[]")
        kinds = [t.kind for t in tokens]
        assert "LBRACKET" in kinds
        assert "RBRACKET" in kinds

    def test_generic_angle_brackets(self):
        tokens = tokenize("items: Array<string>")
        kinds = [t.kind for t in tokens]
        assert "LANGLE" in kinds
        assert "RANGLE" in kinds

    def test_union_pipe(self):
        tokens = tokenize("status: 'active' | 'inactive'")
        kinds = [t.kind for t in tokens]
        assert "PIPE" in kinds

    def test_string_literals(self):
        tokens = tokenize("""type Status = "active" | "inactive";""")
        string_tokens = [t for t in tokens if t.kind == "STRING_LIT"]
        assert len(string_tokens) == 2
        assert string_tokens[0].value == '"active"'
        assert string_tokens[1].value == '"inactive"'


# ---------------------------------------------------------------------------
# Parser Tests -- Primitive Types
# ---------------------------------------------------------------------------

class TestPrimitiveTypes:
    """Verify parsing of basic TypeScript primitives."""

    def test_string_field(self):
        schema = parse_typescript_interface("interface T { name: string; }")
        assert schema["properties"]["name"] == {"type": "string"}

    def test_number_field(self):
        schema = parse_typescript_interface("interface T { age: number; }")
        assert schema["properties"]["age"] == {"type": "number"}

    def test_boolean_field(self):
        schema = parse_typescript_interface("interface T { active: boolean; }")
        assert schema["properties"]["active"] == {"type": "boolean"}

    def test_multiple_fields(self):
        schema = parse_typescript_interface("""
            interface User {
                name: string;
                age: number;
                active: boolean;
            }
        """)
        assert len(schema["properties"]) == 3
        assert schema["properties"]["name"]["type"] == "string"
        assert schema["properties"]["age"]["type"] == "number"
        assert schema["properties"]["active"]["type"] == "boolean"

    def test_required_fields(self):
        schema = parse_typescript_interface("""
            interface User {
                name: string;
                age: number;
            }
        """)
        assert "required" in schema
        assert "name" in schema["required"]
        assert "age" in schema["required"]


# ---------------------------------------------------------------------------
# Parser Tests -- Optional Fields
# ---------------------------------------------------------------------------

class TestOptionalFields:
    """Verify TypeScript optional field (?) handling."""

    def test_optional_field(self):
        schema = parse_typescript_interface("""
            interface User {
                name: string;
                nickname?: string;
            }
        """)
        assert schema["properties"]["nickname"]["optional"] is True
        assert "nickname" not in schema.get("required", [])

    def test_mixed_optional_required(self):
        schema = parse_typescript_interface("""
            interface Config {
                host: string;
                port: number;
                ssl?: boolean;
                timeout?: number;
            }
        """)
        assert "host" in schema["required"]
        assert "port" in schema["required"]
        assert "ssl" not in schema["required"]
        assert "timeout" not in schema["required"]


# ---------------------------------------------------------------------------
# Parser Tests -- Arrays
# ---------------------------------------------------------------------------

class TestArrayTypes:
    """Verify array type parsing (both syntaxes)."""

    def test_bracket_syntax(self):
        schema = parse_typescript_interface("interface T { tags: string[]; }")
        assert schema["properties"]["tags"] == {
            "type": "array",
            "items": {"type": "string"},
        }

    def test_generic_syntax(self):
        schema = parse_typescript_interface("interface T { items: Array<number>; }")
        assert schema["properties"]["items"] == {
            "type": "array",
            "items": {"type": "number"},
        }

    def test_nested_array(self):
        """string[][] -> array of array of string"""
        schema = parse_typescript_interface("interface T { matrix: string[][]; }")
        prop = schema["properties"]["matrix"]
        assert prop["type"] == "array"
        assert prop["items"]["type"] == "array"
        assert prop["items"]["items"]["type"] == "string"


# ---------------------------------------------------------------------------
# Parser Tests -- Nested Objects
# ---------------------------------------------------------------------------

class TestNestedObjects:
    """Verify inline object type parsing."""

    def test_inline_object(self):
        schema = parse_typescript_interface("""
            interface User {
                name: string;
                address: {
                    street: string;
                    city: string;
                    zip: string;
                };
            }
        """)
        addr = schema["properties"]["address"]
        assert addr["type"] == "object"
        assert "street" in addr["properties"]
        assert "city" in addr["properties"]
        assert addr["properties"]["street"]["type"] == "string"

    def test_deeply_nested(self):
        schema = parse_typescript_interface("""
            interface Company {
                name: string;
                hq: {
                    address: {
                        city: string;
                        country: string;
                    };
                };
            }
        """)
        hq = schema["properties"]["hq"]
        assert hq["type"] == "object"
        addr = hq["properties"]["address"]
        assert addr["type"] == "object"
        assert addr["properties"]["city"]["type"] == "string"


# ---------------------------------------------------------------------------
# Parser Tests -- Union Types
# ---------------------------------------------------------------------------

class TestUnionTypes:
    """Verify TypeScript union type parsing."""

    def test_nullable_type(self):
        schema = parse_typescript_interface("""
            interface T {
                value: string | null;
            }
        """)
        prop = schema["properties"]["value"]
        assert prop["type"] == "string"
        assert prop["nullable"] is True

    def test_string_literal_union(self):
        schema = parse_typescript_interface("""
            interface T {
                status: "active" | "inactive" | "pending";
            }
        """)
        prop = schema["properties"]["status"]
        assert prop["type"] == "enum"
        assert set(prop["values"]) == {"active", "inactive", "pending"}


# ---------------------------------------------------------------------------
# Parser Tests -- Enums
# ---------------------------------------------------------------------------

class TestEnumTypes:
    """Verify TypeScript enum parsing."""

    def test_string_enum(self):
        schema = parse_typescript_interface("""
            enum Color {
                Red = "red",
                Green = "green",
                Blue = "blue"
            }
            interface T {
                color: Color;
            }
        """)
        prop = schema["properties"]["color"]
        assert prop["type"] == "enum"
        assert set(prop["values"]) == {"red", "green", "blue"}

    def test_type_alias_enum(self):
        schema = parse_typescript_interface("""
            type Direction = "north" | "south" | "east" | "west";
            interface T {
                heading: Direction;
            }
        """)
        # Direction should be resolved to the enum values
        # (the type alias parser stores it, and the field parser references it)
        # Note: this requires the parser to resolve type alias references
        prop = schema["properties"]["heading"]
        assert prop["type"] == "enum" or prop.get("_ref") == "Direction"


# ---------------------------------------------------------------------------
# Parser Tests -- Tuple Types
# ---------------------------------------------------------------------------

class TestTupleTypes:
    """Verify TypeScript tuple type parsing."""

    def test_simple_tuple(self):
        schema = parse_typescript_interface("""
            interface T {
                coords: [number, number];
            }
        """)
        prop = schema["properties"]["coords"]
        assert prop["type"] == "tuple"
        assert len(prop["items"]) == 2
        assert prop["items"][0]["type"] == "number"
        assert prop["items"][1]["type"] == "number"

    def test_heterogeneous_tuple(self):
        schema = parse_typescript_interface("""
            interface T {
                entry: [string, number, boolean];
            }
        """)
        prop = schema["properties"]["entry"]
        assert prop["type"] == "tuple"
        assert prop["items"][0]["type"] == "string"
        assert prop["items"][1]["type"] == "number"
        assert prop["items"][2]["type"] == "boolean"


# ---------------------------------------------------------------------------
# Parser Tests -- Complex Real-World Interfaces
# ---------------------------------------------------------------------------

class TestRealWorldInterfaces:
    """Test with complex, production-like TypeScript interfaces."""

    def test_api_response(self):
        schema = parse_typescript_interface("""
            interface ApiResponse {
                status: number;
                message: string;
                data: {
                    users: {
                        id: number;
                        name: string;
                        email: string;
                        role: "admin" | "user" | "moderator";
                    }[];
                    total: number;
                    page: number;
                };
                errors?: string[];
            }
        """)
        assert schema["type"] == "object"
        assert "status" in schema["properties"]
        assert "data" in schema["properties"]

        data = schema["properties"]["data"]
        assert data["type"] == "object"
        assert "users" in data["properties"]

        users = data["properties"]["users"]
        assert users["type"] == "array"
        assert users["items"]["type"] == "object"
        assert "role" in users["items"]["properties"]

    def test_product_catalog(self):
        schema = parse_typescript_interface("""
            interface Product {
                id: string;
                name: string;
                description: string;
                price: number;
                currency: "USD" | "EUR" | "GBP";
                inStock: boolean;
                tags: string[];
                dimensions?: {
                    width: number;
                    height: number;
                    depth: number;
                    unit: "cm" | "in";
                };
            }
        """)
        assert len(schema["properties"]) == 8
        assert "dimensions" not in schema["required"]
        assert "id" in schema["required"]

        currency = schema["properties"]["currency"]
        assert currency["type"] == "enum"
        assert "USD" in currency["values"]

    def test_export_keyword(self):
        """export interface should work the same as interface."""
        schema = parse_typescript_interface("""
            export interface Config {
                debug: boolean;
                logLevel: "info" | "warn" | "error";
            }
        """)
        assert len(schema["properties"]) == 2

    def test_readonly_modifier(self):
        """readonly fields should parse normally (we don't enforce readonly)."""
        schema = parse_typescript_interface("""
            interface Immutable {
                readonly id: string;
                readonly name: string;
            }
        """)
        assert schema["properties"]["id"]["type"] == "string"
        assert schema["properties"]["name"]["type"] == "string"


# ---------------------------------------------------------------------------
# Parser Tests -- Edge Cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Verify graceful handling of edge cases."""

    def test_empty_interface(self):
        schema = parse_typescript_interface("interface Empty { }")
        assert schema["type"] == "object"
        assert schema["properties"] == {}

    def test_comma_separated_fields(self):
        """Some TS styles use commas instead of semicolons."""
        schema = parse_typescript_interface("""
            interface T {
                name: string,
                age: number,
            }
        """)
        assert len(schema["properties"]) == 2

    def test_no_trailing_semicolons(self):
        """Fields without trailing semicolons (valid TS in some contexts)."""
        schema = parse_typescript_interface("""
            interface T {
                name: string
                age: number
            }
        """)
        assert len(schema["properties"]) == 2

    def test_no_interface_raises(self):
        with pytest.raises(ValueError, match="No interface definitions found"):
            parse_typescript_interface("const x = 5;")

    def test_multiple_interfaces_returns_last(self):
        schema = parse_typescript_interface("""
            interface Address {
                city: string;
            }
            interface User {
                name: string;
                address: Address;
            }
        """)
        # Should return User (the last interface)
        assert "name" in schema["properties"]
        assert "address" in schema["properties"]
