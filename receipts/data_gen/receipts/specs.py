"""Original, dependency-free miniature projects and their change specifications."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Spec:
    repo: str
    module: str
    function: str
    description: str
    source: str
    normal: tuple
    edges: tuple  # (test suffix, expression, expected value, natural-language condition)
    guards: tuple  # concrete repairs, in order

SPECS = (
    Spec("invoice", "billing", "subtotal", "Invoice totals",
         "def subtotal(prices):\n    return sum(prices) + 2\n",
         (("subtotal([3, 4])", 9), ("subtotal([10])", 12), ("subtotal([0])", 2), ("subtotal([1, 2, 3])", 8), ("subtotal([8, 9])", 19), ("subtotal([2])", 4)),
         (("empty_invoice", "subtotal([])", 0, "empty invoices without fees"), ("refund_only", "subtotal([-5])", -5, "refund-only invoices without fees")),
         ("if not prices:\n        return 0", "if all(p < 0 for p in prices):\n        return sum(prices)")),
    Spec("slugger", "slugs", "slug", "Article slugs",
         "def slug(title):\n    return title.lower().replace(' ', '-')\n",
         (("slug('Hello World')", "hello-world"), ("slug('ABC')", "abc"), ("slug('a b c')", "a-b-c"), ("slug('News')", "news"), ("slug('X Y')", "x-y"), ("slug('one')", "one")),
         (("blank_title", "slug('   ')", "untitled", "blank article titles"), ("punctuation_title", "slug('!!!')", "untitled", "punctuation-only titles")),
         ("if not title.strip():\n        return 'untitled'", "if not any(c.isalnum() for c in title):\n        return 'untitled'")),
    Spec("reading_list", "reading", "remaining", "Reading progress",
         "def remaining(total, read):\n    return total - read\n",
         (("remaining(10, 2)", 8), ("remaining(5, 5)", 0), ("remaining(8, 3)", 5), ("remaining(6, 0)", 6), ("remaining(1, 0)", 1), ("remaining(12, 7)", 5)),
         (("overread", "remaining(3, 7)", 0, "progress exceeding the book length"), ("negative_progress", "remaining(5, -2)", 5, "negative reading progress")),
         ("if read > total:\n        return 0", "if read < 0:\n        return total")),
    Spec("weather", "forecast", "fahrenheit", "Temperature display",
         "def fahrenheit(celsius):\n    return round(celsius * 9 / 5 + 32, 1)\n",
         (("fahrenheit(0)", 32), ("fahrenheit(10)", 50), ("fahrenheit(20)", 68), ("fahrenheit(-10)", 14), ("fahrenheit(100)", 212), ("fahrenheit(5)", 41)),
         (("missing_sensor", "fahrenheit(None)", None, "missing sensor readings"), ("invalid_sensor", "fahrenheit('offline')", None, "offline sensor readings")),
         ("if celsius is None:\n        return None", "if isinstance(celsius, str):\n        return None")),
    Spec("garden", "watering", "litres", "Garden watering",
         "def litres(pots, dry):\n    return pots * (2 if dry else 1)\n",
         (("litres(2, True)", 4), ("litres(3, False)", 3), ("litres(1, False)", 1), ("litres(5, True)", 10), ("litres(8, False)", 8), ("litres(0, True)", 0)),
         (("negative_pots", "litres(-2, True)", 0, "negative pot counts"), ("missing_pots", "litres(None, False)", 0, "missing pot counts")),
         ("if pots is not None and pots < 0:\n        return 0", "if pots is None:\n        return 0")),
    Spec("playlist", "tracks", "duration", "Playlist duration",
         "def duration(seconds):\n    return sum(seconds)\n",
         (("duration([1, 4])", 5), ("duration([30])", 30), ("duration([])", 0), ("duration([0, 10])", 10), ("duration([100, 20])", 120), ("duration([7, 8])", 15)),
         (("unknown_track", "duration([None, 3])", 3, "tracks of unknown duration"), ("negative_track", "duration([-2, 5])", 5, "negative track durations")),
         ("if any(s is None for s in seconds):\n        return sum(s for s in seconds if s is not None)", "if any(s < 0 for s in seconds):\n        return sum(max(0, s) for s in seconds)")),
    Spec("library", "loans", "due", "Library loan deadlines",
         "def due(day, days):\n    return day + days\n",
         (("due(1, 7)", 8), ("due(10, 3)", 13), ("due(0, 5)", 5), ("due(2, 0)", 2), ("due(9, 1)", 10), ("due(7, 8)", 15)),
         (("negative_extension", "due(10, -2)", 10, "negative loan extensions"), ("default_extension", "due(5, None)", 19, "unspecified loan extensions")),
         ("if days is not None and days < 0:\n        return day", "if days is None:\n        return day + 14")),
    Spec("recipe", "portions", "scale", "Recipe scaling",
         "def scale(amount, servings):\n    return amount * servings / 4\n",
         (("scale(8, 2)", 4), ("scale(4, 4)", 4), ("scale(16, 1)", 4), ("scale(2, 8)", 4), ("scale(0, 4)", 0), ("scale(10, 2)", 5)),
         (("negative_servings", "scale(8, -2)", 0, "negative serving requests"), ("missing_servings", "scale(8, None)", 8, "unspecified serving requests")),
         ("if servings is not None and servings < 0:\n        return 0", "if servings is None:\n        return amount")),
    Spec("parking", "meters", "charge", "Parking meter charges",
         "def charge(minutes):\n    return minutes * 0.1 + 1\n",
         (("charge(10)", 2), ("charge(20)", 3), ("charge(30)", 4), ("charge(40)", 5), ("charge(50)", 6), ("charge(60)", 7)),
         (("zero_stay", "charge(0)", 0, "zero-minute stays"), ("overnight_stay", "charge(900)", 25, "overnight stays with a daily cap")),
         ("if minutes <= 0:\n        return 0", "if minutes >= 240:\n        return 25")),
    Spec("parcel", "shipping", "band", "Parcel weight bands",
         "def band(weight):\n    return 'small' if weight < 5 else 'large'\n",
         (("band(1)", "small"), ("band(4)", "small"), ("band(5)", "large"), ("band(10)", "large"), ("band(0)", "small"), ("band(2)", "small")),
         (("negative_weight", "band(-1)", "invalid", "negative parcel weights"), ("unknown_weight", "band(None)", "unknown", "unknown parcel weights")),
         ("if weight is not None and weight < 0:\n        return 'invalid'", "if weight is None:\n        return 'unknown'")),
    Spec("calendar_notes", "agenda", "heading", "Calendar headings",
         "def heading(day):\n    return day.capitalize()\n",
         (("heading('monday')", "Monday"), ("heading('TUESDAY')", "Tuesday"), ("heading('friday')", "Friday"), ("heading('sat')", "Sat"), ("heading('sun')", "Sun"), ("heading('wed')", "Wed")),
         (("missing_day", "heading(None)", "Unscheduled", "appointments without a day"), ("blank_day", "heading(' ')", "Unscheduled", "appointments with blank days")),
         ("if day is None:\n        return 'Unscheduled'", "if not day.strip():\n        return 'Unscheduled'")),
    Spec("stationery", "stock", "available", "Stationery inventory",
         "def available(stock, reserved):\n    return stock - reserved\n",
         (("available(10, 3)", 7), ("available(2, 2)", 0), ("available(6, 0)", 6), ("available(9, 4)", 5), ("available(12, 1)", 11), ("available(7, 2)", 5)),
         (("overbooked_stock", "available(2, 9)", 0, "reservations exceeding inventory"), ("missing_reservation", "available(7, None)", 7, "missing reservation counts")),
         ("if reserved is not None and reserved > stock:\n        return 0", "if reserved is None:\n        return stock")),
)
TRAIN = SPECS[:8]
EVAL = SPECS[8:]
BY_NAME = {s.repo: s for s in SPECS}
