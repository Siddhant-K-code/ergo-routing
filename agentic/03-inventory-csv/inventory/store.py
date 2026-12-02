import json
from decimal import Decimal
from pathlib import Path

from .models import Item

DEFAULT_PATH = Path(__file__).with_name("items.json")


class Store:
    def __init__(self, items: list[Item]):
        self._items = {i.sku: i for i in items}

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "Store":
        raw = json.loads(Path(path).read_text())
        return cls([Item(r["sku"], r["name"], r["quantity"], Decimal(r["unit_price"]), r.get("reorder_level", 5)) for r in raw])

    def items(self) -> list[Item]:
        return sorted(self._items.values(), key=lambda i: i.sku)
