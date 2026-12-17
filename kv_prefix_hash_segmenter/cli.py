"""CLI entrypoint for kv-prefix-hash-segmenter."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from .core import PromptSegment, SegmenterError, simulate_prefix_cache


def _demo_payload() -> dict:
    sys_prompt = "You are a principal distributed systems engineer analyzing query execution plans carefully."
    tools = "Tool schemas: query_metrics(cluster, window), fetch_logs(service, level), explain_sql(query_id)."
    return {
        "requests": [
            [
                {"role": "system", "content": sys_prompt, "is_static": True},
                {"role": "tools", "content": tools, "is_static": True},
                {"role": "user", "content": "Inspect slow join on orders table for tenant alpha."},
            ],
            [
                {"role": "system", "content": sys_prompt, "is_static": True},
                {"role": "tools", "content": tools, "is_static": True},
                {"role": "user", "content": "Inspect slow aggregation on invoices table for tenant beta."},
            ],
        ]
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kv-prefix-hash-segmenter",
        description="Compute chained KV prefix hashes and simulate APC block hit rates.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in multi-request APC demo.")
    parser.add_argument("--input", type=str, help="Path to JSON file containing requests.")
    parser.add_argument("--block-size", type=int, default=8, help="Tokens per KV cache block.")
    parser.add_argument("--capacity-blocks", type=int, default=256, help="LRU KV pool capacity in blocks.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args(argv)

    if not args.demo and not args.input:
        parser.error("Provide --demo or --input <path>.")

    payload = json.loads(Path(args.input).read_text(encoding="utf-8")) if args.input else _demo_payload()
    try:
        requests = [[PromptSegment(**seg) for seg in req] for req in payload["requests"]]
        report = simulate_prefix_cache(
            requests,
            block_size=args.block_size,
            capacity_blocks=args.capacity_blocks,
        )
    except (SegmenterError, TypeError, KeyError) as exc:
        print(f"Segmenter error: {exc}")
        return 2

    if args.as_json:
        print(json.dumps(asdict(report), indent=2))
    else:
        print(
            f"Requests: {report.requests_processed} | Block Hit Rate: {report.block_hit_rate:.1%} "
            f"({report.block_hits}/{report.total_blocks_requested}) | Tokens Saved: {report.tokens_saved}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
