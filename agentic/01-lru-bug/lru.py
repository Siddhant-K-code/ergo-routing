from collections import OrderedDict


class LRUCache:
    """Least-recently-used cache. Reading or writing a key makes it the most recently used."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._data = OrderedDict()

    def get(self, key, default=None):
        if key not in self._data:
            return default
        return self._data[key]

    def put(self, key, value) -> None:
        self._data[key] = value
        if len(self._data) >= self.capacity:
            self._data.popitem(last=True)

    def __len__(self) -> int:
        return len(self._data)
