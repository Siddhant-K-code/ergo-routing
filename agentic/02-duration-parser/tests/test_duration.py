import pytest

from duration import parse_duration


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("45s", 45),
        ("1h30m", 5400),
        ("2d 4h", 2 * 86400 + 4 * 3600),
        ("1h 2m 3s", 3723),
        ("  10m  ", 600),
        ("0s", 0),
        ("1d1h1m1s", 90061),
    ],
)
def test_valid(text, seconds):
    assert parse_duration(text) == seconds


@pytest.mark.parametrize("text", ["", "   ", "10", "5x", "1m1h", "1h1h", "-5s", "1.5h", "h", "1 h"])
def test_invalid(text):
    with pytest.raises(ValueError):
        parse_duration(text)
