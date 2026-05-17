"""vLLM 連通性與功能驗證

Phase 0 dry-run: 驗證 vLLM server 基礎功能、guided_json、JSON 穩定性。
Issue #49
"""

import asyncio
import json
import sys
import time

sys.path.insert(0, ".")

from src.llm.vllm_client import VLLMClient


async def main():
    client = VLLMClient(
        base_url="http://localhost:8001",
        model="Qwen/Qwen2.5-14B-Instruct",
    )

    results = {}

    # Test 1: Health check
    print("=== Test 1: Health Check ===")
    ok = await client.health_check()
    print(f"Health: {'OK' if ok else 'FAIL'}")
    results["health_check"] = ok
    if not ok:
        print("vLLM server not running!")
        return results

    # Test 2: 基本文字生成
    print("\n=== Test 2: Text Generation ===")
    resp = await client.generate(
        prompt="What is 2+2? Answer in one word.",
        temperature=0.1,
        max_tokens=10,
    )
    print(f"Response: {resp.content}")
    print(f"Tokens: in={resp.input_tokens}, out={resp.output_tokens}")
    results["text_generation"] = bool(resp.content.strip())

    # Test 3: guided_json 結構化輸出
    print("\n=== Test 3: Guided JSON ===")
    schema = {
        "type": "object",
        "properties": {
            "is_misleading": {"type": "boolean"},
            "confidence": {"type": "number"},
            "main_issues": {
                "type": "array",
                "items": {"type": "string"},
            },
            "explanation": {"type": "string"},
        },
        "required": ["is_misleading", "confidence", "main_issues", "explanation"],
    }

    resp = await client.generate(
        prompt="Analyze this chart: a bar chart showing sales data with y-axis starting from 950 instead of 0.",
        system_prompt="You are a visualization quality analyst. Respond in JSON.",
        temperature=0.3,
        max_tokens=300,
        guided_json=schema,
    )
    print(f"Raw response:\n{resp.content}")

    guided_json_ok = False
    try:
        parsed = json.loads(resp.content)
        print(
            f"\nParsed OK: is_misleading={parsed['is_misleading']}, "
            f"confidence={parsed['confidence']}"
        )
        guided_json_ok = True
    except json.JSONDecodeError as e:
        print(f"\nJSON PARSE FAILED: {e}")
    results["guided_json"] = guided_json_ok

    # Test 4: 連續 10 次 JSON 生成（驗證穩定性）
    print("\n=== Test 4: JSON Stability (10 rounds) ===")
    success = 0
    for i in range(10):
        try:
            resp = await client.generate(
                prompt=f"Round {i + 1}: Is a pie chart with 15 categories misleading?",
                system_prompt="Respond in JSON with fields: is_misleading (bool), confidence (float), explanation (string).",
                temperature=0.3,
                max_tokens=200,
                guided_json={
                    "type": "object",
                    "properties": {
                        "is_misleading": {"type": "boolean"},
                        "confidence": {"type": "number"},
                        "explanation": {"type": "string"},
                    },
                    "required": ["is_misleading", "confidence", "explanation"],
                },
            )
            json.loads(resp.content)
            success += 1
            print(f"  Round {i + 1}: OK")
        except Exception as e:
            print(f"  Round {i + 1} FAILED: {e}")

    print(f"JSON success rate: {success}/10 ({success * 10}%)")
    results["json_stability"] = f"{success}/10"

    # Test 5: List models
    print("\n=== Test 5: Available Models ===")
    models = await client.list_models()
    print(f"Models: {models}")
    results["models"] = models

    # Test 6: Usage stats
    print("\n=== Test 6: Usage Stats ===")
    stats = client.get_usage_stats()
    print(f"Total requests: {stats['total_requests']}")
    print(f"Total tokens: {stats['total_tokens']}")

    print("\n=== All tests complete ===")
    print(f"\nSummary: {json.dumps(results, indent=2, default=str)}")
    return results


if __name__ == "__main__":
    asyncio.run(main())
