from inference_opt.serving.cache import LruCache


def test_hit_and_miss():
    cache: LruCache[int] = LruCache(max_size=2)
    assert cache.get("a") is None
    cache.put("a", 1)
    assert cache.get("a") == 1
    assert cache.hits == 1 and cache.misses == 1


def test_normalization_matches_trivial_variants():
    cache: LruCache[int] = LruCache(max_size=2)
    cache.put("Great  Product", 1)
    assert cache.get("great product") == 1


def test_lru_eviction_order():
    cache: LruCache[int] = LruCache(max_size=2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.get("a")      # touch "a" so "b" becomes least recently used
    cache.put("c", 3)   # evicts "b"
    assert cache.get("a") == 1
    assert cache.get("b") is None
    assert cache.get("c") == 3
