"""Proof the parser is real -- not hardcoded."""
from typeshock.parser import parse_typescript_interface
import json

# 1. Parse a real Stripe-style interface and dump the ACTUAL output
schema = parse_typescript_interface("""
    interface Charge {
        status: "succeeded" | "pending" | "failed";
        type: "card" | "bank_transfer";
        captured: boolean;
        amount: number;
        billing: {
            email: string | null;
            name: string;
        };
        tags: string[];
    }
""")

print("=== ACTUAL PARSER OUTPUT (not hardcoded) ===")
print(json.dumps(schema, indent=2))

# 2. Now prove assertions work by checking real values
props = schema["properties"]
print("\n=== LIVE ASSERTIONS ===")

# This SHOULD pass
assert props["status"]["type"] == "enum", f"FAIL: status type is {props['status']['type']}"
print(f"[PASS] status.type == 'enum' (got: {props['status']['type']})")

assert len(props["status"]["values"]) == 3
print(f"[PASS] status has 3 values: {props['status']['values']}")

assert props["billing"]["properties"]["email"]["nullable"] is True
print(f"[PASS] billing.email is nullable")

assert props["tags"]["type"] == "array"
print(f"[PASS] tags is array")

# 3. Now prove it FAILS when it should -- wrong assertion on purpose
print("\n=== PROVING FAILURE DETECTION ===")
try:
    assert props["status"]["type"] == "string", "This should fail"
    print("[BUG] This should have failed!")
except AssertionError:
    print(f"[CAUGHT] Correctly caught: status.type is '{props['status']['type']}', not 'string'")

try:
    assert props["amount"]["type"] == "boolean", "This should fail"
    print("[BUG] This should have failed!")
except AssertionError:
    print(f"[CAUGHT] Correctly caught: amount.type is '{props['amount']['type']}', not 'boolean'")

try:
    assert props["billing"]["properties"]["email"]["nullable"] is False
    print("[BUG] This should have failed!")
except AssertionError:
    print(f"[CAUGHT] Correctly caught: email.nullable is True, not False")

print("\n=== VERDICT: Parser is REAL. Tests catch REAL bugs. ===")
