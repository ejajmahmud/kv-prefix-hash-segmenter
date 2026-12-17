"""Chained block-level KV prefix hashing and Automatic Prefix Caching (APC) simulator."""
import hashlib
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


TIMESTAMP_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b")
UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)


class SegmenterError(ValueError):
    """Raised when prompt segments or cache parameters are invalid."""


@dataclass(frozen=True)
class PromptSegment:
    """Logical section of a prompt (system, tools, fewshot, context, user)."""

    role: str
    content: str
    is_static: bool = False


@dataclass(frozen=True)
class BlockHash:
    """Single fixed-size token block with chained cryptographic prefix hash."""

    block_index: int
    token_count: int
    is_full_block: bool
    block_hash: str
    parent_hash: str


@dataclass(frozen=True)
class PromptHashPlan:
    """Segmented block-hash plan and routing metadata for a single prompt."""

    total_tokens: int
    full_blocks: int
    blocks: Tuple[BlockHash, ...]
    prefix_root_hash: str
    reorder_recommended: bool
    reordered_roles: Tuple[str, ...]


@dataclass(frozen=True)
class CacheSimulationReport:
    """Aggregate KV cache hit metrics across a sequence of prompts."""

    requests_processed: int
    total_blocks_requested: int
    block_hits: int
    block_misses: int
    block_hit_rate: float
    tokens_saved: int
    evictions: int
    per_request_lcp_blocks: Tuple[int, ...]


def _tokenize(text: str, normalize_volatile: bool = False) -> List[str]:
    cleaned = text
    if normalize_volatile:
        cleaned = TIMESTAMP_RE.sub("<TS>", cleaned)
        cleaned = UUID_RE.sub("<UUID>", cleaned)
    return re.findall(r"\S+", cleaned)


def recommend_static_first_order(segments: Sequence[PromptSegment]) -> Tuple[bool, Tuple[PromptSegment, ...]]:
    """Return whether reordering static segments first increases contiguous prefix length."""
    if not segments:
        raise SegmenterError("Prompt segments must be non-empty.")
    seen_dynamic = False
    needs_reorder = False
    for seg in segments:
        if not seg.is_static:
            seen_dynamic = True
        elif seen_dynamic:
            needs_reorder = True
            break
    static_segs = [s for s in segments if s.is_static]
    dyn_segs = [s for s in segments if not s.is_static]
    return needs_reorder, tuple(static_segs + dyn_segs)


def segment_and_hash_prompt(
    segments: Sequence[PromptSegment],
    block_size: int = 16,
    normalize_volatile: bool = False,
) -> PromptHashPlan:
    """Tokenize segments into fixed blocks and compute chained SHA256 APC prefix hashes."""
    if not segments:
        raise SegmenterError("At least one PromptSegment is required.")
    if block_size <= 0:
        raise SegmenterError("block_size must be positive.")

    tokens: List[str] = []
    for seg in segments:
        if not seg.role.strip():
            raise SegmenterError("PromptSegment.role must be non-empty.")
        seg_toks = _tokenize(seg.content, normalize_volatile=normalize_volatile)
        tokens.append(f"<|{seg.role.strip()}|>")
        tokens.extend(seg_toks)

    reorder_needed, reordered = recommend_static_first_order(segments)

    blocks: List[BlockHash] = []
    prev_hash = "0" * 64
    for idx in range(0, len(tokens), block_size):
        chunk = tokens[idx : idx + block_size]
        is_full = len(chunk) == block_size
        payload = f"{prev_hash}|{' '.join(chunk)}".encode("utf-8")
        blk_hash = hashlib.sha256(payload).hexdigest()
        blocks.append(
            BlockHash(
                block_index=len(blocks),
                token_count=len(chunk),
                is_full_block=is_full,
                block_hash=blk_hash,
                parent_hash=prev_hash,
            )
        )
        prev_hash = blk_hash

    full_count = sum(1 for b in blocks if b.is_full_block)
    root_hash = blocks[full_count - 1].block_hash if full_count > 0 else (blocks[0].block_hash if blocks else prev_hash)
    return PromptHashPlan(
        total_tokens=len(tokens),
        full_blocks=full_count,
        blocks=tuple(blocks),
        prefix_root_hash=root_hash,
        reorder_recommended=reorder_needed,
        reordered_roles=tuple(s.role for s in reordered),
    )


class PrefixCacheIndex:
    """LRU block-level KV cache simulator keyed by chained block hashes."""

    def __init__(self, capacity_blocks: int = 256) -> None:
        if capacity_blocks <= 0:
            raise SegmenterError("capacity_blocks must be positive.")
        self.capacity_blocks = capacity_blocks
        self._lru: "OrderedDict[str, int]" = OrderedDict()
        self.evictions = 0

    def lookup_and_insert(self, blocks: Sequence[BlockHash], cache_partial: bool = False) -> Tuple[int, int, int]:
        """Return (lcp_hit_blocks, total_eligible_blocks, tokens_saved) for a prompt."""
        eligible = [b for b in blocks if cache_partial or b.is_full_block]
        hits = 0
        prefix_broken = False
        tokens_saved = 0

        for blk in eligible:
            if not prefix_broken and blk.block_hash in self._lru:
                self._lru.move_to_end(blk.block_hash)
                hits += 1
                tokens_saved += blk.token_count
            else:
                prefix_broken = True
                if blk.block_hash in self._lru:
                    self._lru.move_to_end(blk.block_hash)
                else:
                    if len(self._lru) >= self.capacity_blocks:
                        self._lru.popitem(last=False)
                        self.evictions += 1
                    self._lru[blk.block_hash] = blk.token_count
        return hits, len(eligible), tokens_saved


def simulate_prefix_cache(
    requests: Sequence[Sequence[PromptSegment]],
    block_size: int = 16,
    capacity_blocks: int = 256,
    normalize_volatile: bool = False,
    cache_partial: bool = False,
) -> CacheSimulationReport:
    """Simulate a stream of prompts against an LRU APC KV prefix cache."""
    if not requests:
        raise SegmenterError("requests sequence must be non-empty.")
    index = PrefixCacheIndex(capacity_blocks=capacity_blocks)
    total_blocks = 0
    total_hits = 0
    total_saved = 0
    lcp_list: List[int] = []

    for segs in requests:
        plan = segment_and_hash_prompt(segs, block_size=block_size, normalize_volatile=normalize_volatile)
        hits, eligible_count, saved = index.lookup_and_insert(plan.blocks, cache_partial=cache_partial)
        total_blocks += eligible_count
        total_hits += hits
        total_saved += saved
        lcp_list.append(hits)

    misses = total_blocks - total_hits
    hit_rate = round(total_hits / total_blocks, 4) if total_blocks > 0 else 0.0
    return CacheSimulationReport(
        requests_processed=len(requests),
        total_blocks_requested=total_blocks,
        block_hits=total_hits,
        block_misses=misses,
        block_hit_rate=hit_rate,
        tokens_saved=total_saved,
        evictions=index.evictions,
        per_request_lcp_blocks=tuple(lcp_list),
    )
