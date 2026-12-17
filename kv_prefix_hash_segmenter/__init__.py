"""KV Prefix Hash Segmenter: chained block hashing and APC cache simulation."""
from .core import (
    BlockHash,
    CacheSimulationReport,
    PrefixCacheIndex,
    PromptHashPlan,
    PromptSegment,
    SegmenterError,
    recommend_static_first_order,
    segment_and_hash_prompt,
    simulate_prefix_cache,
)

__version__ = "0.1.0"
__all__ = [
    "BlockHash",
    "CacheSimulationReport",
    "PrefixCacheIndex",
    "PromptHashPlan",
    "PromptSegment",
    "SegmenterError",
    "recommend_static_first_order",
    "segment_and_hash_prompt",
    "simulate_prefix_cache",
]
