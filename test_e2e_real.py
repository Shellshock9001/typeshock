"""
END-TO-END TEST: Real model, real TypeScript, real constrained generation.
No fakes. No mocks. No hardcoding.
"""
from transformers import AutoModelForCausalLM, AutoTokenizer
from typeshock import TypeShock
import json

print("=" * 60)
print("TYPESHOCK END-TO-END TEST -- REAL MODEL")
print("=" * 60)

# Load real model
print("\n[1] Loading distilgpt2...")
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilgpt2")
print(f"    Model: distilgpt2 ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params)")

# Test 1: Simple interface
print("\n[2] TEST: Simple interface generation")
ts = TypeShock(
    model=model,
    tokenizer=tokenizer,
    typescript_schema="""
        interface User {
            name: string;
            age: number;
            active: boolean;
        }
    """,
    prompt="Generate a user profile",
    max_string_token_length=8,
    max_number_tokens=4,
)
print(f"    TypeShock instance: {ts}")
result = ts()
print(f"    Result: {json.dumps(result, indent=2)}")

# Validate structure matches TypeScript interface
assert isinstance(result, dict), f"Expected dict, got {type(result)}"
assert "name" in result, "Missing 'name' field"
assert "age" in result, "Missing 'age' field"
assert "active" in result, "Missing 'active' field"
assert isinstance(result["name"], str), f"name should be str, got {type(result['name'])}"
assert isinstance(result["age"], (int, float)), f"age should be number, got {type(result['age'])}"
assert isinstance(result["active"], bool), f"active should be bool, got {type(result['active'])}"
print("    [PASS] All fields present with correct types")

# Test 2: Nested object with array
print("\n[3] TEST: Nested object with array")
ts2 = TypeShock(
    model=model,
    tokenizer=tokenizer,
    typescript_schema="""
        interface Product {
            name: string;
            price: number;
            inStock: boolean;
            tags: string[];
        }
    """,
    prompt="Generate a product listing for electronics",
    max_string_token_length=6,
    max_number_tokens=4,
    max_array_length=3,
)
result2 = ts2()
print(f"    Result: {json.dumps(result2, indent=2)}")

assert isinstance(result2["name"], str), "name should be str"
assert isinstance(result2["price"], (int, float)), "price should be number"
assert isinstance(result2["inStock"], bool), "inStock should be bool"
assert isinstance(result2["tags"], list), "tags should be list"
for tag in result2["tags"]:
    assert isinstance(tag, str), f"each tag should be str, got {type(tag)}"
print("    [PASS] Nested structure with correct types")

# Test 3: Nested objects
print("\n[4] TEST: Nested objects")
ts3 = TypeShock(
    model=model,
    tokenizer=tokenizer,
    typescript_schema="""
        interface Employee {
            name: string;
            role: string;
            address: {
                city: string;
                country: string;
            };
        }
    """,
    prompt="Generate an employee record",
    max_string_token_length=6,
)
result3 = ts3()
print(f"    Result: {json.dumps(result3, indent=2)}")

assert isinstance(result3["address"], dict), "address should be dict"
assert isinstance(result3["address"]["city"], str), "city should be str"
assert isinstance(result3["address"]["country"], str), "country should be str"
print("    [PASS] Nested object structure correct")

print("\n" + "=" * 60)
print("ALL END-TO-END TESTS PASSED")
print("Real model. Real TypeScript. Real constrained generation.")
print("=" * 60)
