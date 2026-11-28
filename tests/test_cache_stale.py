"""Tests for stale-while-error cache rescue (CacheConfig.stale_ttl / stale_on)."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import pytest

from pyresilience import (
    CacheConfig,
    CircuitBreakerConfig,
    EventType,
    FallbackConfig,
    RetryConfig,
    resilient,
)
from pyresilience._cache import _SENTINEL, AsyncResultCache, ResultCache
from pyresilience._exceptions import CircuitOpenError

if TYPE_CHECKING:
    from pyresilience._types import ResilienceEvent


class TestStaleConfigValidation:
    def test_stale_ttl_negative_raises(self) -> None:
        with pytest.raises(ValueError, match="stale_ttl must be >= 0"):
            CacheConfig(stale_ttl=-1)

    def test_stale_ttl_requires_positive_ttl(self) -> None:
        with pytest.raises(ValueError, match="stale_ttl requires ttl > 0"):
            CacheConfig(ttl=0, stale_ttl=10.0)

    def test_stale_ttl_zero_is_valid_with_ttl_zero(self) -> None:
        cfg = CacheConfig(ttl=0, stale_ttl=0)
        assert cfg.stale_ttl == 0

    def test_stale_on_defaults_to_exception(self) -> None:
        cfg = CacheConfig(ttl=1.0, stale_ttl=1.0)
        assert cfg.stale_on == (Exception,)


class TestResultCacheStale:
    def test_expired_entry_kept_within_stale_window(self) -> None:
        config = CacheConfig(max_size=10, ttl=0.05, stale_ttl=60.0)
        cache = ResultCache(config)
        cache.put("k", "v")
        time.sleep(0.1)
        assert cache.get("k") is _SENTINEL  # expired: a miss
        assert cache.size == 1  # but retained for a possible stale rescue

    def test_entry_dropped_beyond_stale_window(self) -> None:
        config = CacheConfig(max_size=10, ttl=0.05, stale_ttl=0.05)
        cache = ResultCache(config)
        cache.put("k", "v")
        time.sleep(0.15)
        assert cache.get("k") is _SENTINEL
        assert cache.size == 0

    def test_get_stale_returns_value_and_generation(self) -> None:
        config = CacheConfig(max_size=10, ttl=0.05, stale_ttl=60.0)
        cache = ResultCache(config)
        cache.put("k", "v")
        time.sleep(0.1)
        stale = cache.get_stale("k")
        assert stale is not _SENTINEL
        value, generation = stale
        assert value == "v"
        assert isinstance(generation, int)

    def test_get_stale_sentinel_when_fresh(self) -> None:
        config = CacheConfig(max_size=10, ttl=60.0, stale_ttl=60.0)
        cache = ResultCache(config)
        cache.put("k", "v")
        assert cache.get_stale("k") is _SENTINEL

    def test_get_stale_sentinel_when_missing(self) -> None:
        config = CacheConfig(max_size=10, ttl=60.0, stale_ttl=60.0)
        cache = ResultCache(config)
        assert cache.get_stale("missing") is _SENTINEL

    def test_get_stale_sentinel_beyond_window(self) -> None:
        config = CacheConfig(max_size=10, ttl=0.05, stale_ttl=0.05)
        cache = ResultCache(config)
        cache.put("k", "v")
        time.sleep(0.15)
        assert cache.get_stale("k") is _SENTINEL

    def test_get_stale_if_current_serves_same_generation(self) -> None:
        config = CacheConfig(max_size=10, ttl=0.05, stale_ttl=60.0)
        cache = ResultCache(config)
        cache.put("k", "v")
        time.sleep(0.1)
        _, generation = cache.get_stale("k")
        assert cache.get_stale_if_current("k", generation) == "v"

    def test_get_stale_if_current_rejects_newer_put(self) -> None:
        config = CacheConfig(max_size=10, ttl=0.05, stale_ttl=60.0)
        cache = ResultCache(config)
        cache.put("k", "v1")
        time.sleep(0.1)
        _, generation = cache.get_stale("k")
        cache.put("k", "v2")  # a newer result is published
        assert cache.get_stale_if_current("k", generation) is _SENTINEL

    def test_get_stale_if_current_rejects_after_invalidate(self) -> None:
        config = CacheConfig(max_size=10, ttl=0.05, stale_ttl=60.0)
        cache = ResultCache(config)
        cache.put("k", "v")
        time.sleep(0.1)
        _, generation = cache.get_stale("k")
        cache.invalidate("k")
        assert cache.get_stale_if_current("k", generation) is _SENTINEL

    def test_get_stale_if_current_rejects_after_clear(self) -> None:
        config = CacheConfig(max_size=10, ttl=0.05, stale_ttl=60.0)
        cache = ResultCache(config)
        cache.put("k", "v")
        time.sleep(0.1)
        _, generation = cache.get_stale("k")
        cache.clear()
        assert cache.get_stale_if_current("k", generation) is _SENTINEL

    def test_get_stale_if_current_rejects_fresh_entry(self) -> None:
        config = CacheConfig(max_size=10, ttl=60.0, stale_ttl=60.0)
        cache = ResultCache(config)
        cache.put("k", "v")
        # A fresh entry is never served as stale, even with a matching generation
        cache.put("k2", "x")  # bump the counter so k's generation is known-current
        assert cache.get_stale_if_current("k", 1) is _SENTINEL


class TestAsyncResultCacheStale:
    async def test_delegates_stale_methods(self) -> None:
        config = CacheConfig(max_size=10, ttl=0.05, stale_ttl=60.0)
        cache = AsyncResultCache(config)
        cache.put("k", "v")
        await asyncio.sleep(0.1)
        stale = cache.get_stale("k")
        assert stale is not _SENTINEL
        assert cache.get_stale_if_current("k", stale[1]) == "v"

    async def test_expired_entry_kept_within_stale_window(self) -> None:
        config = CacheConfig(max_size=10, ttl=0.05, stale_ttl=60.0)
        cache = AsyncResultCache(config)
        cache.put("k", "v")
        await asyncio.sleep(0.1)
        assert cache.get("k") is _SENTINEL
        assert cache.size == 1


class TestStaleRescueSync:
    def test_serves_stale_on_allowed_failure(self) -> None:
        events: list[ResilienceEvent] = []
        state = {"fail": False}
        calls = 0

        @resilient(cache=CacheConfig(ttl=0.05, stale_ttl=60.0), listeners=[events.append])
        def fn() -> str:
            nonlocal calls
            calls += 1
            if state["fail"]:
                raise ConnectionError("backend down")
            return "v1"

        assert fn() == "v1"
        assert fn() == "v1"  # fresh cache hit within TTL, no refresh
        assert calls == 1

        state["fail"] = True
        time.sleep(0.1)
        assert fn() == "v1"  # refresh failed, stale value rescued
        assert calls == 2  # the refresh was really attempted

        stale_events = [e for e in events if e.event_type == EventType.CACHE_STALE]
        assert len(stale_events) == 1
        assert isinstance(stale_events[0].error, ConnectionError)
        # The real failure is still reported before the rescue
        event_types = [e.event_type for e in events]
        assert EventType.CACHE_MISS in event_types
        assert EventType.FAILURE in event_types
        assert event_types.index(EventType.CACHE_STALE) > event_types.index(EventType.FAILURE)

    def test_refresh_success_replaces_expired_entry(self) -> None:
        events: list[ResilienceEvent] = []
        values = iter(["v1", "v2"])

        @resilient(cache=CacheConfig(ttl=0.05, stale_ttl=60.0), listeners=[events.append])
        def fn() -> str:
            return next(values)

        assert fn() == "v1"
        time.sleep(0.1)
        assert fn() == "v2"  # expired entry refreshed, no stale rescue
        assert fn() == "v2"  # fresh hit on the new value
        assert not [e for e in events if e.event_type == EventType.CACHE_STALE]

    def test_beyond_stale_window_raises(self) -> None:
        state = {"fail": False}

        @resilient(cache=CacheConfig(ttl=0.05, stale_ttl=0.05))
        def fn() -> str:
            if state["fail"]:
                raise ConnectionError("backend down")
            return "v1"

        assert fn() == "v1"
        state["fail"] = True
        time.sleep(0.15)  # past ttl + stale_ttl
        with pytest.raises(ConnectionError):
            fn()

    def test_disallowed_error_raises(self) -> None:
        events: list[ResilienceEvent] = []
        state = {"fail": False}

        @resilient(
            cache=CacheConfig(ttl=0.05, stale_ttl=60.0, stale_on=(ConnectionError,)),
            listeners=[events.append],
        )
        def fn() -> str:
            if state["fail"]:
                raise ValueError("not a backend failure we rescue")
            return "v1"

        assert fn() == "v1"
        state["fail"] = True
        time.sleep(0.1)
        with pytest.raises(ValueError):
            fn()
        assert not [e for e in events if e.event_type == EventType.CACHE_STALE]

    def test_serving_stale_does_not_extend_the_window(self) -> None:
        state = {"fail": False}

        @resilient(cache=CacheConfig(ttl=0.05, stale_ttl=0.2))
        def fn() -> str:
            if state["fail"]:
                raise ConnectionError("backend down")
            return "v1"

        assert fn() == "v1"  # t=0: stored, stale window ends at t=0.25
        state["fail"] = True
        time.sleep(0.1)
        assert fn() == "v1"  # t=0.1: stale rescue, must not re-store the value
        time.sleep(0.2)
        with pytest.raises(ConnectionError):
            fn()  # t=0.3: beyond the original window

    def test_failure_counts_on_circuit_breaker(self) -> None:
        state = {"fail": False}

        @resilient(
            cache=CacheConfig(ttl=0.05, stale_ttl=60.0),
            circuit_breaker=CircuitBreakerConfig(failure_threshold=2, recovery_timeout=60.0),
        )
        def fn() -> str:
            if state["fail"]:
                raise ConnectionError("backend down")
            return "v1"

        assert fn() == "v1"
        state["fail"] = True
        time.sleep(0.1)
        assert fn() == "v1"  # failure 1 recorded, stale served
        assert fn() == "v1"  # failure 2 recorded, circuit opens, stale served
        # Serving stale never counts as a backend recovery: the circuit is now
        # open and rejects before any call — no stale rescue on rejections.
        with pytest.raises(CircuitOpenError):
            fn()

    def test_retry_exhausts_before_stale_rescue(self) -> None:
        events: list[ResilienceEvent] = []
        state = {"fail": False}
        calls = 0

        @resilient(
            cache=CacheConfig(ttl=0.05, stale_ttl=60.0),
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            listeners=[events.append],
        )
        def fn() -> str:
            nonlocal calls
            calls += 1
            if state["fail"]:
                raise ConnectionError("backend down")
            return "v1"

        assert fn() == "v1"
        state["fail"] = True
        time.sleep(0.1)
        assert fn() == "v1"
        assert calls == 4  # 1 initial success + 3 refresh attempts
        event_types = [e.event_type for e in events]
        assert event_types.count(EventType.RETRY) == 2
        assert EventType.RETRY_EXHAUSTED in event_types
        assert EventType.CACHE_STALE in event_types

    def test_no_stale_rescue_after_invalidate(self) -> None:
        events: list[ResilienceEvent] = []
        state = {"fail": False}

        @resilient(cache=CacheConfig(ttl=0.05, stale_ttl=60.0), listeners=[events.append])
        def fn() -> str:
            if state["fail"]:
                # Active invalidation while the refresh is in flight
                cache = fn._executor._cache  # type: ignore[attr-defined]
                cache.invalidate(ResultCache.make_key())
                raise ConnectionError("backend down")
            return "v1"

        assert fn() == "v1"
        state["fail"] = True
        time.sleep(0.1)
        with pytest.raises(ConnectionError):
            fn()  # the late failure must not resurrect the invalidated value
        assert not [e for e in events if e.event_type == EventType.CACHE_STALE]

    def test_no_stale_rescue_after_newer_put(self) -> None:
        events: list[ResilienceEvent] = []
        state = {"fail": False}

        @resilient(cache=CacheConfig(ttl=0.05, stale_ttl=60.0), listeners=[events.append])
        def fn() -> str:
            if state["fail"]:
                # A newer result is published while the refresh is in flight
                cache = fn._executor._cache  # type: ignore[attr-defined]
                cache.put(ResultCache.make_key(), "v2-direct")
                raise ConnectionError("backend down")
            return "v1"

        assert fn() == "v1"
        state["fail"] = True
        time.sleep(0.1)
        with pytest.raises(ConnectionError):
            fn()  # the late failure must not serve the superseded value
        assert not [e for e in events if e.event_type == EventType.CACHE_STALE]
        state["fail"] = False
        assert fn() == "v2-direct"  # the newer value is served fresh

    def test_fallback_takes_precedence_over_stale(self) -> None:
        events: list[ResilienceEvent] = []
        state = {"fail": False}

        @resilient(
            cache=CacheConfig(ttl=0.05, stale_ttl=60.0),
            fallback=FallbackConfig(handler=lambda exc: "fallback-value"),
            listeners=[events.append],
        )
        def fn() -> str:
            if state["fail"]:
                raise ConnectionError("backend down")
            return "v1"

        assert fn() == "v1"
        state["fail"] = True
        time.sleep(0.1)
        assert fn() == "fallback-value"  # the fallback answers first
        assert not [e for e in events if e.event_type == EventType.CACHE_STALE]


class TestStaleRescueAsync:
    async def test_serves_stale_on_allowed_failure(self) -> None:
        events: list[ResilienceEvent] = []
        state = {"fail": False}
        calls = 0

        @resilient(cache=CacheConfig(ttl=0.05, stale_ttl=60.0), listeners=[events.append])
        async def fn() -> str:
            nonlocal calls
            calls += 1
            if state["fail"]:
                raise ConnectionError("backend down")
            return "v1"

        assert await fn() == "v1"
        assert await fn() == "v1"
        assert calls == 1

        state["fail"] = True
        await asyncio.sleep(0.1)
        assert await fn() == "v1"
        assert calls == 2

        stale_events = [e for e in events if e.event_type == EventType.CACHE_STALE]
        assert len(stale_events) == 1
        assert isinstance(stale_events[0].error, ConnectionError)

    async def test_beyond_stale_window_raises(self) -> None:
        state = {"fail": False}

        @resilient(cache=CacheConfig(ttl=0.05, stale_ttl=0.05))
        async def fn() -> str:
            if state["fail"]:
                raise ConnectionError("backend down")
            return "v1"

        assert await fn() == "v1"
        state["fail"] = True
        await asyncio.sleep(0.15)
        with pytest.raises(ConnectionError):
            await fn()

    async def test_disallowed_error_raises(self) -> None:
        events: list[ResilienceEvent] = []
        state = {"fail": False}

        @resilient(
            cache=CacheConfig(ttl=0.05, stale_ttl=60.0, stale_on=(ConnectionError,)),
            listeners=[events.append],
        )
        async def fn() -> str:
            if state["fail"]:
                raise ValueError("not a backend failure we rescue")
            return "v1"

        assert await fn() == "v1"
        state["fail"] = True
        await asyncio.sleep(0.1)
        with pytest.raises(ValueError):
            await fn()
        assert not [e for e in events if e.event_type == EventType.CACHE_STALE]

    async def test_failure_counts_on_circuit_breaker(self) -> None:
        state = {"fail": False}

        @resilient(
            cache=CacheConfig(ttl=0.05, stale_ttl=60.0),
            circuit_breaker=CircuitBreakerConfig(failure_threshold=2, recovery_timeout=60.0),
        )
        async def fn() -> str:
            if state["fail"]:
                raise ConnectionError("backend down")
            return "v1"

        assert await fn() == "v1"
        state["fail"] = True
        await asyncio.sleep(0.1)
        assert await fn() == "v1"  # failure 1, stale served
        assert await fn() == "v1"  # failure 2, circuit opens, stale served
        with pytest.raises(CircuitOpenError):
            await fn()

    async def test_no_stale_rescue_after_invalidate(self) -> None:
        events: list[ResilienceEvent] = []
        state = {"fail": False}

        @resilient(cache=CacheConfig(ttl=0.05, stale_ttl=60.0), listeners=[events.append])
        async def fn() -> str:
            if state["fail"]:
                cache = fn._executor._cache  # type: ignore[attr-defined]
                cache.invalidate(AsyncResultCache.make_key())
                raise ConnectionError("backend down")
            return "v1"

        assert await fn() == "v1"
        state["fail"] = True
        await asyncio.sleep(0.1)
        with pytest.raises(ConnectionError):
            await fn()
        assert not [e for e in events if e.event_type == EventType.CACHE_STALE]

    async def test_no_stale_rescue_after_newer_put(self) -> None:
        events: list[ResilienceEvent] = []
        state = {"fail": False}

        @resilient(cache=CacheConfig(ttl=0.05, stale_ttl=60.0), listeners=[events.append])
        async def fn() -> str:
            if state["fail"]:
                cache = fn._executor._cache  # type: ignore[attr-defined]
                cache.put(AsyncResultCache.make_key(), "v2-direct")
                raise ConnectionError("backend down")
            return "v1"

        assert await fn() == "v1"
        state["fail"] = True
        await asyncio.sleep(0.1)
        with pytest.raises(ConnectionError):
            await fn()
        assert not [e for e in events if e.event_type == EventType.CACHE_STALE]
        state["fail"] = False
        assert await fn() == "v2-direct"
