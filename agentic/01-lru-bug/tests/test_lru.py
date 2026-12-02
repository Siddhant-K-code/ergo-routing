import pytest

from lru import LRUCache


def test_keeps_up_to_capacity():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    assert len(c) == 2
    assert c.get("a") == 1 and c.get("b") == 2


def test_evicts_least_recently_used():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    c.put("c", 3)
    assert c.get("a") is None
    assert c.get("b") == 2 and c.get("c") == 3


def test_get_refreshes_recency():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")
    c.put("c", 3)
    assert c.get("a") == 1
    assert c.get("b") is None


def test_update_refreshes_recency_without_growing():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    c.put("a", 10)
    assert len(c) == 2
    c.put("c", 3)
    assert c.get("a") == 10
    assert c.get("b") is None


def test_rejects_bad_capacity():
    with pytest.raises(ValueError):
        LRUCache(0)
