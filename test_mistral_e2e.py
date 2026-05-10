"""
TYPESHOCK x MISTRAL API -- Production E2E Test (Raw HTTP)
==========================================================

Uses Mistral API directly via httpx (no SDK issues).
Parses TypeScript -> JSON Schema with our parser, sends to Mistral,
validates the output matches the schema.
"""
import json
import httpx
from typeshock.parser import parse_typescript_interface

# --- Config ---
import os
API_KEY = os.environ.get("MISTRAL_API_KEY", "")
if not API_KEY:
    raise RuntimeError("Set MISTRAL_API_KEY environment variable before running E2E tests")
MODEL = "mistral-small-latest"
API_URL = "https://api.mistral.ai/v1/chat/completions"


def call_mistral(system_prompt: str, user_prompt: str) -> str:
    """Call Mistral API directly via HTTP."""
    response = httpx.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        },
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def validate_against_schema(data, schema: dict, path: str = "") -> list[str]:
    """Recursively validate generated data against parsed TypeScript schema."""
    errors = []

    if schema.get("type") == "object":
        if not isinstance(data, dict):
            return [f"{path}: expected object, got {type(data).__name__}"]
        for req in schema.get("required", []):
            if req not in data:
                errors.append(f"{path}.{req}: MISSING required field")
        for key, prop_schema in schema.get("properties", {}).items():
            if key in data:
                errors.extend(validate_against_schema(data[key], prop_schema, f"{path}.{key}"))

    elif schema.get("type") == "array":
        if not isinstance(data, list):
            return [f"{path}: expected array, got {type(data).__name__}"]
        for i, item in enumerate(data):
            errors.extend(validate_against_schema(item, schema["items"], f"{path}[{i}]"))

    elif schema.get("type") == "string":
        if not isinstance(data, str):
            errors.append(f"{path}: expected string, got {type(data).__name__}")

    elif schema.get("type") == "number":
        if not isinstance(data, (int, float)):
            errors.append(f"{path}: expected number, got {type(data).__name__}")

    elif schema.get("type") == "boolean":
        if not isinstance(data, bool):
            errors.append(f"{path}: expected boolean, got {type(data).__name__}")

    elif schema.get("type") == "enum":
        if str(data) not in [str(v) for v in schema["values"]]:
            errors.append(f"{path}: '{data}' not in enum {schema['values']}")

    elif schema.get("type") == "literal":
        if str(data) != str(schema["value"]):
            errors.append(f"{path}: expected literal '{schema['value']}', got '{data}'")

    return errors


def test_with_mistral(name: str, typescript: str, prompt: str) -> bool:
    """Parse TypeScript, call Mistral, validate output against schema."""
    print(f"\n{'='*60}")
    print(f"TEST: {name}")
    print(f"{'='*60}")

    # Step 1: Parse TypeScript to JSON Schema
    schema = parse_typescript_interface(typescript)
    fields = list(schema.get("properties", {}).keys())
    print(f"\n[PARSER] Fields: {fields}")
    print(f"[PARSER] Required: {schema.get('required', [])}")

    # Step 2: Call Mistral API
    system_prompt = (
        f"You are a data generator. Output ONLY valid JSON matching this TypeScript interface.\n"
        f"```typescript\n{typescript.strip()}\n```\n"
        f"Rules:\n"
        f"- Output ONLY the JSON object, no explanation\n"
        f"- All required fields must be present\n"
        f"- Use realistic values"
    )

    print(f"\n[MISTRAL] Calling {MODEL}...")
    try:
        raw = call_mistral(system_prompt, prompt)
    except Exception as e:
        print(f"\n[ERROR] API call failed: {e}")
        return False

    # Step 3: Parse JSON
    data = json.loads(raw)
    print(f"\n[OUTPUT]:")
    formatted = json.dumps(data, indent=2)
    print(formatted[:800])
    if len(formatted) > 800:
        print(f"  ... ({len(formatted)} total chars)")

    # Step 4: Validate
    errors = validate_against_schema(data, schema)

    if errors:
        print(f"\n[VALIDATION] {len(errors)} errors:")
        for e in errors:
            print(f"  x {e}")
        return False
    else:
        print(f"\n[VALIDATION] PASSED - Output matches TypeScript schema")
        return True


# ======================================================================
# Test Suite
# ======================================================================

print("=" * 60)
print("TYPESHOCK x MISTRAL API -- Production E2E")
print(f"Model: {MODEL}")
print("=" * 60)

results = []
test_names = []

# --- Test 1: Stripe PaymentIntent ---
test_names.append("Stripe PaymentIntent")
results.append(test_with_mistral(
    test_names[-1],
    """
    interface PaymentIntent {
        id: string;
        amount: number;
        currency: string;
        status: "requires_payment_method" | "requires_confirmation" | "succeeded" | "canceled";
        customer: string | null;
        metadata: {
            order_id: string;
            product_name: string;
        };
    }
    """,
    "Generate a PaymentIntent for a $99.99 keyboard purchase that succeeded"
))

# --- Test 2: GitHub Pull Request ---
test_names.append("GitHub Pull Request")
results.append(test_with_mistral(
    test_names[-1],
    """
    interface PullRequest {
        number: number;
        title: string;
        state: "open" | "closed" | "merged";
        draft: boolean;
        user: {
            login: string;
            avatar_url: string;
        };
        labels: string[];
        requested_reviewers: string[];
    }
    """,
    "Generate a PR for adding dark mode to a React app"
))

# --- Test 3: OpenAI ChatCompletion ---
test_names.append("OpenAI ChatCompletion")
results.append(test_with_mistral(
    test_names[-1],
    """
    interface ChatCompletion {
        id: string;
        object: "chat.completion";
        created: number;
        model: string;
        choices: {
            index: number;
            message: {
                role: "assistant";
                content: string;
            };
            finish_reason: "stop" | "length" | "content_filter";
        }[];
        usage: {
            prompt_tokens: number;
            completion_tokens: number;
            total_tokens: number;
        };
    }
    """,
    "Generate a chat completion response about TypeScript"
))

# --- Test 4: Kubernetes Pod ---
test_names.append("Kubernetes Pod")
results.append(test_with_mistral(
    test_names[-1],
    """
    interface Pod {
        apiVersion: string;
        kind: "Pod";
        metadata: {
            name: string;
            namespace: string;
            labels: {
                app: string;
                version: string;
            };
        };
        spec: {
            containers: {
                name: string;
                image: string;
                ports: {
                    containerPort: number;
                    protocol: "TCP" | "UDP";
                }[];
            }[];
            restartPolicy: "Always" | "OnFailure" | "Never";
        };
    }
    """,
    "Generate a Pod spec for an nginx web server"
))

# --- Test 5: E-Commerce Order ---
test_names.append("E-Commerce Order")
results.append(test_with_mistral(
    test_names[-1],
    """
    interface Order {
        orderId: string;
        customer: {
            name: string;
            email: string;
        };
        items: {
            productId: string;
            name: string;
            quantity: number;
            unitPrice: number;
        }[];
        shipping: {
            method: "standard" | "express" | "overnight";
            address: {
                city: string;
                country: string;
            };
        };
        totalAmount: number;
        status: "pending" | "processing" | "shipped" | "delivered";
    }
    """,
    "Generate an order for 2 tech products shipped express to Berlin"
))

# ======================================================================
# Summary
# ======================================================================
print(f"\n\n{'='*60}")
print(f"RESULTS")
print(f"{'='*60}")
passed = sum(1 for r in results if r)
total = len(results)
for name, result in zip(test_names, results):
    icon = "PASS" if result else "FAIL"
    print(f"  [{icon}] {name}")

print(f"\n  {passed}/{total} passed")
if passed == total:
    print(f"\n  ALL TESTS PASSED - TypeShock validates production Mistral output")
