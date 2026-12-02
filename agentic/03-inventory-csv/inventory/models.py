from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class Item:
    sku: str
    name: str
    quantity: int
    unit_price: Decimal
    reorder_level: int = 5

    @property
    def value(self) -> Decimal:
        return self.unit_price * self.quantity

    @property
    def low_stock(self) -> bool:
        return self.quantity <= self.reorder_level
