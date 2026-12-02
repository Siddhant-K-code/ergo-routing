def parse_duration(text: str) -> int:
    """Parse a duration such as "1h30m", "45s", "2d 4h" or "1h 2m 3s" into whole seconds.

    Units are d (86400 s), h (3600 s), m (60 s) and s (1 s). Each unit may appear at most once and units must be in
    descending order (d, h, m, s). Components may be separated by spaces. Leading and trailing whitespace is
    ignored. Numbers are non-negative integers. Raise ValueError for anything else, including an empty string,
    a number without a unit, unknown units, repeated units and units out of order.
    """
    raise NotImplementedError
