"""Unit tests for kv_prefix_hash_segmenter."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from kv_prefix_hash_segmenter import (
    PromptSegment,
    SegmenterError,
    recommend_static_first_order,
    segment_and_hash_prompt,
    simulate_prefix_cache,
)
from kv_prefix_hash_segmenter.cli import main


class TestKvPrefixHashSegmenter(unittest.TestCase):
    def test_shared_prefix_produces_identical_leading_block_hashes(self) -> None:
        s1 = [PromptSegment("system", "alpha beta gamma delta epsilon zeta eta theta", is_static=True), PromptSegment("user", "one")]
        s2 = [PromptSegment("system", "alpha beta gamma delta epsilon zeta eta theta", is_static=True), PromptSegment("user", "two")]
        p1 = segment_and_hash_prompt(s1, block_size=4)
        p2 = segment_and_hash_prompt(s2, block_size=4)
        self.assertEqual(p1.blocks[0].block_hash, p2.blocks[0].block_hash)
        self.assertEqual(p1.blocks[1].block_hash, p2.blocks[1].block_hash)

    def test_divergence_invalidates_all_downstream_chained_blocks(self) -> None:
        s1 = [PromptSegment("system", "one two three four five six seven eight")]
        s2 = [PromptSegment("system", "one XXX three four five six seven eight")]
        p1 = segment_and_hash_prompt(s1, block_size=4)
        p2 = segment_and_hash_prompt(s2, block_size=4)
        self.assertNotEqual(p1.blocks[0].block_hash, p2.blocks[0].block_hash)
        self.assertNotEqual(p1.blocks[1].block_hash, p2.blocks[1].block_hash)

    def test_static_first_reorder_recommendation(self) -> None:
        segs = [
            PromptSegment("user", "dynamic question", is_static=False),
            PromptSegment("tools", "static schema", is_static=True),
        ]
        needed, ordered = recommend_static_first_order(segs)
        self.assertTrue(needed)
        self.assertEqual([s.role for s in ordered], ["tools", "user"])

    def test_volatile_normalization_stabilizes_hashes(self) -> None:
        s1 = [PromptSegment("system", "Time 2026-12-17T01:00:00Z id 550e8400-e29b-41d4-a716-446655440000", is_static=True)]
        s2 = [PromptSegment("system", "Time 2026-12-18T09:30:00Z id 123e4567-e89b-12d3-a456-426614174000", is_static=True)]
        p1 = segment_and_hash_prompt(s1, block_size=4, normalize_volatile=True)
        p2 = segment_and_hash_prompt(s2, block_size=4, normalize_volatile=True)
        self.assertEqual(p1.blocks[0].block_hash, p2.blocks[0].block_hash)

    def test_lru_eviction_and_hit_rate(self) -> None:
        sys_seg = PromptSegment("system", "a b c d e f g h", is_static=True)
        r1 = [sys_seg, PromptSegment("user", "q1")]
        r2 = [sys_seg, PromptSegment("user", "q2")]
        rep = simulate_prefix_cache([r1, r2], block_size=4, capacity_blocks=16)
        self.assertGreater(rep.block_hit_rate, 0.3)
        self.assertGreater(rep.tokens_saved, 0)
        rep_tiny = simulate_prefix_cache([r1, r2], block_size=4, capacity_blocks=1)
        self.assertGreater(rep_tiny.evictions, 0)

    def test_invalid_inputs_raise_segmenter_error(self) -> None:
        with self.assertRaises(SegmenterError):
            segment_and_hash_prompt([], block_size=4)
        with self.assertRaises(SegmenterError):
            segment_and_hash_prompt([PromptSegment("system", "hi")], block_size=0)

    def test_cli_demo_and_input(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(main(["--demo", "--json"]), 0)
        data = json.loads(buf.getvalue())
        self.assertGreater(data["block_hits"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "reqs.json"
            p.write_text(
                json.dumps({
                    "requests": [
                        [{"role": "system", "content": "one two three four five six seven eight", "is_static": True}],
                        [{"role": "system", "content": "one two three four five six seven eight", "is_static": True}],
                    ]
                }),
                encoding="utf-8",
            )
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                self.assertEqual(main(["--input", str(p), "--block-size", "4", "--json"]), 0)
            self.assertGreater(json.loads(buf2.getvalue())["block_hit_rate"], 0.4)


if __name__ == "__main__":
    unittest.main()
