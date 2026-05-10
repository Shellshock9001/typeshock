"""
TypeShock Web API Server
========================
FastAPI backend serving the TypeShock engine and static UI.
"""
import json
import os
import sys
import uuid
import csv
import io
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from typeshock.parser import parse_typescript_interface
from web.validator import validate_output, analyze_schema

# ---------------------------------------------------------------------------
# App Setup
# ---------------------------------------------------------------------------

app = FastAPI(title="TypeShock", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

# In-memory history store
HISTORY: List[Dict[str, Any]] = []

MISTRAL_API_KEY = os.environ.get(
    "MISTRAL_API_KEY", ""
)
MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"

# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class ParseRequest(BaseModel):
    typescript: str

class GenerateRequest(BaseModel):
    typescript: str
    prompt: str
    model: str = "mistral-small-latest"
    temperature: float = 0.7


# ---------------------------------------------------------------------------
# Helpers for download formatting
# ---------------------------------------------------------------------------

import re as _re

def _extract_interface_name(ts: str) -> str:
    """Extract the interface name from TypeScript source."""
    m = _re.search(r'interface\s+(\w+)', ts)
    return m.group(1) if m else "GeneratedData"


def _py_repr(obj, indent=0):
    """Pretty-print a Python object as valid Python source."""
    pad = "    " * indent
    if obj is None:
        return "None"
    if isinstance(obj, bool):
        return "True" if obj else "False"
    if isinstance(obj, (int, float)):
        return repr(obj)
    if isinstance(obj, str):
        return repr(obj)
    if isinstance(obj, list):
        if not obj:
            return "[]"
        items = [f"\n{pad}    {_py_repr(v, indent+1)}," for v in obj]
        return "[" + "".join(items) + f"\n{pad}]"
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [f"\n{pad}    {repr(k)}: {_py_repr(v, indent+1)}," for k, v in obj.items()]
        return "{" + "".join(items) + f"\n{pad}}}"
    return repr(obj)

# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.post("/api/parse")
async def parse_schema(req: ParseRequest):
    """Parse TypeScript interface to JSON Schema."""
    try:
        schema = parse_typescript_interface(req.typescript)
        return {"schema": schema}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/generate")
async def generate(req: GenerateRequest):
    """Generate structured data using Mistral API + TypeShock parser."""
    start = datetime.now()

    # 1. Parse TypeScript
    try:
        schema = parse_typescript_interface(req.typescript)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Parse error: {e}")

    # 2. Call Mistral API — with intelligent multi-item detection
    multi_keywords = [
        ' and ', ' both ', ' two ', ' three ', ' four ', ' five ', ' each ',
        'multiple', 'several', 'list of', 'set of', 'batch of',
        'different', 'various', 'a few', 'some ', 'all ',
    ]
    prompt_lower = req.prompt.lower()
    wants_multiple = any(kw in prompt_lower for kw in multi_keywords)

    if wants_multiple:
        system_prompt = (
            f"You are a structured data generator. The user wants MULTIPLE items.\n"
            f"Output ONLY a valid JSON object with a top-level key \"items\" containing "
            f"an ARRAY of objects, where each object matches this TypeScript interface:\n"
            f"```typescript\n{req.typescript.strip()}\n```\n"
            f"Rules:\n"
            f"- Output format: {{\"items\": [...]}}\n"
            f"- Generate one object per distinct item the user mentions\n"
            f"- Each object must satisfy ALL required fields from the interface\n"
            f"- Use realistic, contextual values — names, prices, IDs should differ per item\n"
            f"- Ensure enum fields match the allowed values exactly\n"
            f"- If the user says 'A and B', generate exactly 2 items — one for A, one for B\n"
            f"- If the user says 'list of 5', generate exactly 5 distinct items"
        )
    else:
        system_prompt = (
            f"You are a structured data generator. Output ONLY valid JSON matching "
            f"this TypeScript interface:\n```typescript\n{req.typescript.strip()}\n```\n"
            f"Rules:\n"
            f"- Output ONLY the JSON object, no extra text\n"
            f"- All required fields must be present\n"
            f"- Use realistic, high-quality, contextual values based on the user prompt\n"
            f"- Ensure enum fields match the allowed values exactly\n"
            f"- Values should be detailed and production-grade, not placeholder text"
        )

    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                MISTRAL_API_URL,
                headers={
                    "Authorization": f"Bearer {MISTRAL_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": req.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": req.prompt},
                    ],
                    "response_format": {"type": "json_object"},
                    "temperature": req.temperature,
                },
                timeout=30.0,
            )
            response.raise_for_status()
            raw = response.json()["choices"][0]["message"]["content"]
            output = json.loads(raw)
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"Mistral API error: {e.response.text}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Generation error: {e}")

    duration = int((datetime.now() - start).total_seconds() * 1000)

    # 3. Validate output against schema
    validation = validate_output(output, schema)
    schema_info = analyze_schema(schema)

    # 4. Save to history
    entry = {
        "id": str(uuid.uuid4())[:8],
        "timestamp": datetime.now().isoformat(),
        "typescript": req.typescript,
        "prompt": req.prompt,
        "model": req.model,
        "schema": schema,
        "output": output,
        "duration_ms": duration,
        "validation": validation,
        "schema_info": schema_info,
    }
    HISTORY.insert(0, entry)

    return {
        "output": output,
        "schema": schema,
        "id": entry["id"],
        "duration_ms": duration,
        "validation": validation,
        "schema_info": schema_info,
    }


@app.get("/api/history")
async def get_history():
    """Get generation history."""
    return {"history": HISTORY}


@app.post("/api/validate")
async def validate(request: Request):
    """Validate arbitrary output against a schema."""
    body = await request.json()
    output = body.get("data")
    ts = body.get("typescript", "")
    if not ts:
        raise HTTPException(status_code=400, detail="TypeScript interface required")
    try:
        schema = parse_typescript_interface(ts)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Parse error: {e}")
    validation = validate_output(output, schema)
    schema_info = analyze_schema(schema)
    return {"validation": validation, "schema_info": schema_info}


@app.post("/api/analyze")
async def analyze(req: ParseRequest):
    """Analyze TypeScript schema structure — returns field metadata and badges."""
    try:
        schema = parse_typescript_interface(req.typescript)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Parse error: {e}")
    info = analyze_schema(schema)
    return {"schema": schema, "schema_info": info}


@app.delete("/api/history/{entry_id}")
async def delete_history(entry_id: str):
    """Delete a history entry."""
    global HISTORY
    HISTORY = [h for h in HISTORY if h["id"] != entry_id]
    return {"ok": True}


@app.delete("/api/history")
async def clear_history():
    """Clear all history."""
    HISTORY.clear()
    return {"ok": True}


@app.post("/api/download/{fmt}")
async def download(fmt: str, request: Request):
    """Download output in various formats -- produces real, valid files."""
    body = await request.json()
    data = body.get("data", {})
    ts_source = body.get("typescript", "")
    filename = body.get("filename", "typeshock-output")
    # Sanitize filename
    safe_name = "".join(c for c in filename if c.isalnum() or c in "-_").strip() or "typeshock-output"
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

    if fmt == "json":
        content = json.dumps(data, indent=2, ensure_ascii=False)
        media = "application/json; charset=utf-8"
        ext = ".json"

    elif fmt == "yaml":
        content = yaml.dump(data, default_flow_style=False, allow_unicode=True, sort_keys=False)
        media = "application/x-yaml; charset=utf-8"
        ext = ".yaml"

    elif fmt == "typescript":
        # Build a real TS file with interface + typed const
        lines = []
        lines.append(f"// Generated by TypeShock -- {now}")
        lines.append(f"// Schema source preserved below\n")
        if ts_source:
            lines.append(ts_source.strip())
            lines.append("")
        lines.append(f"export const data: {_extract_interface_name(ts_source)} = {json.dumps(data, indent=2)} as const;")
        lines.append("")
        content = "\n".join(lines)
        media = "application/typescript; charset=utf-8"
        ext = ".ts"

    elif fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf, quoting=csv.QUOTE_ALL)
        if isinstance(data, dict):
            writer.writerow(data.keys())
            row = []
            for v in data.values():
                if isinstance(v, (dict, list)):
                    row.append(json.dumps(v, ensure_ascii=False))
                elif isinstance(v, bool):
                    row.append(str(v).upper())
                else:
                    row.append(str(v))
            writer.writerow(row)
        elif isinstance(data, list):
            if data and isinstance(data[0], dict):
                writer.writerow(data[0].keys())
                for item in data:
                    row = []
                    for v in item.values():
                        if isinstance(v, (dict, list)):
                            row.append(json.dumps(v, ensure_ascii=False))
                        else:
                            row.append(str(v))
                    writer.writerow(row)
        content = buf.getvalue()
        media = "text/csv; charset=utf-8"
        ext = ".csv"

    elif fmt == "python":
        lines = []
        lines.append(f'"""Generated by TypeShock -- {now}"""')
        lines.append("")
        lines.append("from typing import Any, Dict, List, Optional")
        lines.append("")
        lines.append(f"data: Dict[str, Any] = {_py_repr(data)}")
        lines.append("")
        content = "\n".join(lines)
        media = "text/x-python; charset=utf-8"
        ext = ".py"

    elif fmt == "schema":
        schema = body.get("schema", {})
        content = json.dumps(schema, indent=2, ensure_ascii=False)
        media = "application/schema+json; charset=utf-8"
        ext = ".schema.json"

    else:
        raise HTTPException(status_code=400, detail=f"Unsupported format: {fmt}")

    out_filename = f"{safe_name}{ext}"

    # Write file directly to disk — the embedded browser can't intercept this
    output_dir = Path(__file__).parent.parent / "output"
    output_dir.mkdir(exist_ok=True)
    out_path = output_dir / out_filename

    # Avoid overwriting — add counter if file exists
    counter = 1
    while out_path.exists():
        stem = f"{safe_name}-{counter}"
        out_path = output_dir / f"{stem}{ext}"
        counter += 1

    out_path.write_text(content, encoding="utf-8")

    return {
        "filename": out_path.name,
        "path": str(out_path.resolve()),
        "size": len(content),
    }


# ---------------------------------------------------------------------------
# Static Files + SPA Fallback
# ---------------------------------------------------------------------------

static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(static_dir / "index.html"))


if __name__ == "__main__":
    import uvicorn
    print("\n  TypeShock UI -> http://localhost:3847\n")
    uvicorn.run(app, host="0.0.0.0", port=3847)
