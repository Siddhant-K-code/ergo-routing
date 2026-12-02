from .store import Store


def summary(store: Store) -> str:
    lines = [f"{'SKU':<8}{'Name':<20}{'Qty':>6}{'Value':>10}"]
    for item in store.items():
        flag = " LOW" if item.low_stock else ""
        lines.append(f"{item.sku:<8}{item.name:<20}{item.quantity:>6}{item.value:>10.2f}{flag}")
    return "\n".join(lines)
