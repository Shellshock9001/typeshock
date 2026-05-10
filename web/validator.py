"""
TypeShock Validator — Deep Schema Contract Enforcement
======================================================
Validates LLM output against parsed JSON Schema, producing a
per-field trace with type checks, enum compliance, array structure,
nullable handling, and nested object recursion.
"""

from typing import Any, Dict, List, Optional, Tuple


def _js_type(val: Any) -> str:
    """Map Python type to JSON Schema / TypeScript type name."""
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, int):
        return "number"
    if isinstance(val, float):
        return "number"
    if isinstance(val, str):
        return "string"
    if isinstance(val, list):
        return "array"
    if isinstance(val, dict):
        return "object"
    return type(val).__name__


def _badges_for_field(field_schema: dict) -> List[str]:
    """Derive display badges from a JSON Schema field definition."""
    badges = []
    t = field_schema.get("type", "")
    
    # TypeShock parser format: {type: "enum", values: [...]}
    if t == "enum" or "enum" in field_schema:
        badges.append("enum")
    elif "anyOf" in field_schema:
        badges.append("union")
    elif t == "array":
        badges.append("array")
    elif t == "object":
        badges.append("object")
    elif t == "string":
        badges.append("string")
    elif t == "number" or t == "integer":
        badges.append("number")
    elif t == "boolean":
        badges.append("boolean")
    elif t == "literal":
        badges.append("literal")
    
    # Nullable detection
    if "anyOf" in field_schema:
        types = [s.get("type") for s in field_schema["anyOf"]]
        if "null" in types:
            badges.append("nullable")
    
    return badges


def _validate_value(
    value: Any,
    schema: dict,
    path: str,
    field_name: str,
) -> dict:
    """
    Validate a single value against its schema definition.
    Returns a trace record.
    """
    result = {
        "field": field_name,
        "path": path,
        "badges": _badges_for_field(schema),
        "expected": None,
        "actual_type": _js_type(value),
        "actual_value_preview": _preview(value),
        "passed": False,
        "reason": "",
        "children": [],
    }
    
    s_type = schema.get("type", "")
    
    # --- Enum: both formats ---
    # Standard JSON Schema: {"enum": [...]}
    # TypeShock parser:     {"type": "enum", "values": [...]}
    enum_values = schema.get("enum") or (schema.get("values") if s_type == "enum" else None)
    if enum_values is not None:
        result["badges"] = ["enum"]
        result["expected"] = f"enum({', '.join(repr(v) for v in enum_values)})"
        if value in enum_values:
            result["passed"] = True
            result["reason"] = f"Value {repr(value)} is in allowed set"
        else:
            result["reason"] = f"Value {repr(value)} not in {enum_values}"
        return result
    
    # --- Union / anyOf ---
    if "anyOf" in schema:
        result["expected"] = "union"
        for variant in schema["anyOf"]:
            sub = _validate_value(value, variant, path, field_name)
            if sub["passed"]:
                result["passed"] = True
                result["reason"] = f"Matches union variant: {variant.get('type', 'unknown')}"
                result["children"] = sub.get("children", [])
                return result
        # Check if null is allowed
        variant_types = [v.get("type") for v in schema["anyOf"]]
        if value is None and "null" in variant_types:
            result["passed"] = True
            result["reason"] = "null is allowed by nullable union"
            return result
        result["reason"] = f"Value matches none of the union variants"
        return result
    
    # --- Null ---
    if s_type == "null":
        result["expected"] = "null"
        result["passed"] = value is None
        result["reason"] = "Value is null" if value is None else f"Expected null, got {_js_type(value)}"
        return result
    
    # --- String ---
    if s_type == "string":
        result["expected"] = "string"
        result["passed"] = isinstance(value, str)
        if result["passed"]:
            result["reason"] = f"String ({len(value)} chars)"
        else:
            result["reason"] = f"Expected string, got {_js_type(value)}"
        return result
    
    # --- Number ---
    if s_type in ("number", "integer"):
        result["expected"] = s_type
        result["passed"] = isinstance(value, (int, float)) and not isinstance(value, bool)
        if result["passed"]:
            result["reason"] = f"Valid {s_type}: {value}"
        else:
            result["reason"] = f"Expected {s_type}, got {_js_type(value)}"
        return result
    
    # --- Boolean ---
    if s_type == "boolean":
        result["expected"] = "boolean"
        result["passed"] = isinstance(value, bool)
        if result["passed"]:
            result["reason"] = f"Boolean: {value}"
        else:
            result["reason"] = f"Expected boolean, got {_js_type(value)}"
        return result
    
    # --- Array ---
    if s_type == "array":
        result["expected"] = "array"
        if not isinstance(value, list):
            result["reason"] = f"Expected array, got {_js_type(value)}"
            return result
        
        items_schema = schema.get("items", {})
        all_valid = True
        child_traces = []
        for i, item in enumerate(value):
            child = _validate_value(item, items_schema, f"{path}[{i}]", f"[{i}]")
            child_traces.append(child)
            if not child["passed"]:
                all_valid = False
        
        result["passed"] = True  # Array type correct
        result["children"] = child_traces
        item_pass = sum(1 for c in child_traces if c["passed"])
        result["reason"] = f"Array with {len(value)} items, {item_pass}/{len(value)} items valid"
        if not all_valid:
            result["passed"] = False
        return result
    
    # --- Object ---
    if s_type == "object":
        result["expected"] = "object"
        if not isinstance(value, dict):
            result["reason"] = f"Expected object, got {_js_type(value)}"
            return result
        
        props = schema.get("properties", {})
        required = schema.get("required", [])
        child_traces = []
        all_valid = True
        
        for prop_name, prop_schema in props.items():
            child_path = f"{path}.{prop_name}"
            if prop_name in value:
                child = _validate_value(value[prop_name], prop_schema, child_path, prop_name)
            elif prop_name in required:
                child = {
                    "field": prop_name,
                    "path": child_path,
                    "badges": ["required", "missing"],
                    "expected": prop_schema.get("type", "unknown"),
                    "actual_type": "missing",
                    "actual_value_preview": "-",
                    "passed": False,
                    "reason": f"Required field '{prop_name}' is missing",
                    "children": [],
                }
            else:
                # Optional and missing -- that's OK
                child = {
                    "field": prop_name,
                    "path": child_path,
                    "badges": ["optional", "skipped"],
                    "expected": prop_schema.get("type", "unknown"),
                    "actual_type": "missing",
                    "actual_value_preview": "-",
                    "passed": True,
                    "reason": "Optional field not present (valid)",
                    "children": [],
                }
            child_traces.append(child)
            if not child["passed"]:
                all_valid = False
        
        # Extra fields not in schema
        extra = set(value.keys()) - set(props.keys())
        for ex_name in extra:
            child_traces.append({
                "field": ex_name,
                "path": f"{path}.{ex_name}",
                "badges": ["extra"],
                "expected": "not defined",
                "actual_type": _js_type(value[ex_name]),
                "actual_value_preview": _preview(value[ex_name]),
                "passed": True,  # Extra fields are allowed by default
                "reason": f"Extra field not in schema (tolerated)",
                "children": [],
            })
        
        result["passed"] = all_valid
        result["children"] = child_traces
        field_pass = sum(1 for c in child_traces if c["passed"])
        result["reason"] = f"Object: {field_pass}/{len(child_traces)} fields valid"
        return result
    
    # --- Literal ---
    if s_type == "literal":
        # TypeShock parser: {type: "literal", value: "xxx"}
        expected_val = schema.get("const") or schema.get("value")
        result["expected"] = f"literal({repr(expected_val)})"
        result["passed"] = value == expected_val
        result["reason"] = f"Value matches literal" if result["passed"] else f"Expected {repr(expected_val)}, got {repr(value)}"
        return result
    
    # Fallback -- unknown schema type
    result["expected"] = s_type or "unknown"
    result["passed"] = True  # Can't validate what we don't understand
    result["reason"] = f"Unknown schema type '{s_type}', skipped validation"
    return result


def _preview(val: Any, max_len: int = 60) -> str:
    """Short string preview of a value."""
    if val is None:
        return "null"
    if isinstance(val, bool):
        return str(val).lower()
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        if len(val) > max_len:
            return repr(val[:max_len] + "...")
        return repr(val)
    if isinstance(val, list):
        return f"[...{len(val)} items]"
    if isinstance(val, dict):
        return f"{{...{len(val)} keys}}"
    return repr(val)


def _count_fields(trace: dict) -> Tuple[int, int, int]:
    """
    Recursively count total fields, passed, and violations from a trace tree.
    Returns (total, passed, violations).
    """
    total = 0
    passed = 0
    violations = 0
    
    # Only count leaf nodes or direct field checks (not container-level)
    if trace.get("children"):
        for child in trace["children"]:
            ct, cp, cv = _count_fields(child)
            total += ct
            passed += cp
            violations += cv
    else:
        total = 1
        if trace["passed"]:
            passed = 1
        else:
            violations = 1
    
    return total, passed, violations


def analyze_schema(schema: dict) -> dict:
    """
    Analyze a parsed JSON schema to extract field metadata, badges,
    type breakdown, and nesting depth.
    """
    fields = []
    type_counts = {}
    max_depth = 0
    
    def walk(s: dict, path: str, depth: int):
        nonlocal max_depth
        max_depth = max(max_depth, depth)
        
        if s.get("type") == "object":
            for name, prop_s in s.get("properties", {}).items():
                badges = _badges_for_field(prop_s)
                is_required = name in s.get("required", [])
                if not is_required:
                    badges.append("optional")
                else:
                    badges.append("required")
                
                field_type = prop_s.get("type", "unknown")
                if "enum" in prop_s:
                    field_type = "enum"
                elif "anyOf" in prop_s:
                    field_type = "union"
                
                type_counts[field_type] = type_counts.get(field_type, 0) + 1
                
                fields.append({
                    "name": name,
                    "path": f"{path}.{name}",
                    "type": field_type,
                    "badges": badges,
                    "depth": depth,
                })
                
                # Recurse
                if prop_s.get("type") == "object":
                    walk(prop_s, f"{path}.{name}", depth + 1)
                elif prop_s.get("type") == "array" and prop_s.get("items", {}).get("type") == "object":
                    walk(prop_s["items"], f"{path}.{name}[]", depth + 1)
                elif "anyOf" in prop_s:
                    for variant in prop_s["anyOf"]:
                        if variant.get("type") == "object":
                            walk(variant, f"{path}.{name}", depth + 1)
    
    walk(schema, "", 0)
    
    required_count = sum(1 for f in fields if "required" in f["badges"])
    optional_count = sum(1 for f in fields if "optional" in f["badges"])
    
    return {
        "total_fields": len(fields),
        "required_fields": required_count,
        "optional_fields": optional_count,
        "nesting_depth": max_depth,
        "type_breakdown": type_counts,
        "fields": fields,
    }


def validate_output(output: Any, schema: dict) -> dict:
    """
    Full validation of output against schema.
    Handles both single-object and multi-item ({"items": [...]}) output.
    Returns the complete trace tree plus summary stats.
    """
    # Detect multi-item wrapper: {"items": [...]} where schema is an object
    if (
        isinstance(output, dict)
        and list(output.keys()) == ["items"]
        and isinstance(output.get("items"), list)
        and schema.get("type") == "object"
    ):
        # Validate each item individually against the schema
        items = output["items"]
        all_children = []
        total = 0
        passed = 0
        violations = 0

        for i, item in enumerate(items):
            item_trace = _validate_value(item, schema, f"$.items[{i}]", f"item[{i}]")
            it, ip, iv = _count_fields(item_trace)
            total += it
            passed += ip
            violations += iv
            all_children.append(item_trace)

        # Build a synthetic root trace for the array
        root_trace = {
            "field": "items",
            "path": "$.items",
            "badges": ["array", f"{len(items)} items"],
            "expected": "array of objects",
            "actual_type": "array",
            "actual_value_preview": f"[...{len(items)} items]",
            "passed": violations == 0,
            "reason": f"Multi-item output: {len(items)} items, {passed}/{total} fields valid",
            "children": all_children,
        }

        return {
            "summary": {
                "total_fields": total,
                "fields_satisfied": passed,
                "violations": violations,
                "pass_rate": round(passed / total * 100, 1) if total > 0 else 100.0,
                "verdict": "PASS" if violations == 0 else "FAIL",
                "multi_item": True,
                "item_count": len(items),
            },
            "trace": root_trace,
        }

    # Single-object validation (original path)
    trace = _validate_value(output, schema, "$", "root")
    total, passed, violations = _count_fields(trace)

    return {
        "summary": {
            "total_fields": total,
            "fields_satisfied": passed,
            "violations": violations,
            "pass_rate": round(passed / total * 100, 1) if total > 0 else 100.0,
            "verdict": "PASS" if violations == 0 else "FAIL",
        },
        "trace": trace,
    }

