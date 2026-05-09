"""
Realistic-looking fake data pools, indexed deterministically by hash.

Used by anonymize.py — turns a real value into a plausible-looking fake one
that's stable per-input (same original always maps to the same fake) and
field-aware (a `broker_name` cell never picks from the city pool).

The pools are sized so collisions are rare for typical 40-row demo CSVs.
"""
from __future__ import annotations

import hashlib
import re


_WS = re.compile(r"\s+")


def _norm(s: str) -> str:
    return _WS.sub(" ", str(s or "").strip().casefold())


def _bucket(value: str, pool_size: int, salt: str = "") -> int:
    """Deterministic 0..pool_size-1 index from a value."""
    h = hashlib.sha1((salt + "|" + _norm(value)).encode()).hexdigest()
    return int(h[:8], 16) % pool_size


# ----------------------------------------------------------- pools

COMPANIES = [
    "Acme Holdings Ltd", "Beacon Trading PLC", "Cresta Industries Limited",
    "Drayton & Sons Ltd", "Evergreen Logistics PLC", "Fairfax Property Co",
    "Greystone Capital Limited", "Hollinwood Manufacturing Ltd", "Ironbridge Ventures PLC",
    "Juniper Estates Limited", "Kingsway Foods Group", "Larkspur Media Ltd",
    "Marston Engineering PLC", "Northcliff Resources Ltd", "Oakwood Properties Limited",
    "Pinegrove Pharmaceuticals", "Quayside Distribution Ltd", "Redwood Healthcare Group",
    "Sandridge Technologies PLC", "Thornbury Manufacturing Ltd", "Underwood Marine Limited",
    "Verity Risk Holdings", "Westpoint Logistics PLC", "Xanadu Hospitality Group",
    "Yarrow Foods Limited", "Zephyr Energy PLC", "Anvil Construction Ltd",
    "Brookmere Industries", "Coppergate Holdings PLC", "Daleview Retail Group",
    "Eldridge Manufacturing Ltd", "Fenwick Properties PLC", "Glenmore Trading Company",
    "Hartshill Foods Limited", "Inkpen Software PLC", "Jervis Group Holdings",
    "Knightsbridge Hospitality", "Lambden Engineering Ltd", "Mayhew Distribution PLC",
    "Norbury Wholesale Ltd",
]

BROKERS = [
    "Apex Insurance Brokers Ltd", "Beech Risk Partners Limited", "Crown & Weller Brokers",
    "Drummond Insurance Group", "Eastman Risk Solutions PLC", "Forbes Brokers Limited",
    "Galloway Risk Partners", "Heath & Cole Brokers Ltd", "Inverness Insurance Services",
    "Jenkins Brokers Limited", "Keystone Risk Advisors", "Lockwood Brokers Group",
    "Marshall Risk Solutions", "Nightingale Insurance Ltd", "Oakland Brokers Limited",
    "Pemberton Risk Partners", "Quinton Insurance Brokers", "Ravenswood Risk Group",
    "Southfield Brokers Limited", "Tannery Risk Partners",
]

ADDRESSES_PREFIX = [
    "12", "47", "8", "120", "203", "55", "31", "76", "144", "22",
    "189", "67", "5", "98", "112", "33", "61", "240", "17", "84",
]
ADDRESSES_STREET = [
    "Maple Avenue", "Oak Lane", "King Street", "High Road", "Church Walk",
    "Mill Lane", "Park Crescent", "Station Road", "The Green", "Birch Way",
    "Elm Drive", "Cedar Close", "Willow Court", "Ash Grove", "Pine Hill",
    "Riverside", "Bridge Street", "Market Square", "St James's Place", "Old Town Road",
]
CITIES = [
    "Manchester", "Bristol", "Leeds", "Sheffield", "Liverpool",
    "Edinburgh", "Glasgow", "Cardiff", "Belfast", "Newcastle",
    "Nottingham", "Reading", "Norwich", "Oxford", "Cambridge",
    "Brighton", "Plymouth", "York", "Bath", "Aberdeen",
]
POSTAL_CODES = [
    "M1 1AA", "BS1 4QD", "LS1 4DT", "S1 2HE", "L1 8JQ",
    "EH1 1YZ", "G1 2FF", "CF10 3AT", "BT1 5GS", "NE1 7RU",
    "NG1 5FS", "RG1 1JX", "NR2 1BG", "OX1 2JD", "CB1 1JE",
]
COUNTRIES = ["GB", "US", "CA", "AU", "IE"]
CURRENCIES = ["GBP", "USD", "EUR", "CAD", "AUD"]

# Realistic-looking insurance product types (safe — not company-identifying)
INSURANCE_PRODUCTS = [
    "Property Damage", "Business Interruption", "Cyber Liability",
    "Public Liability", "Employers Liability", "Professional Indemnity",
    "Directors and Officers", "Crime", "Terrorism", "Environmental Liability",
    "Product Liability", "General Liability", "Commercial Combined",
    "Hirers Liability", "Privacy Liability", "Network Security Liability",
    "Cyber Incident Response", "Kidnap and Ransom", "Trade Credit",
    "Marine Cargo", "Aviation", "Construction All Risks",
    "Engineering", "Plant and Machinery", "Goods in Transit",
    "Stock Throughput", "Group Personal Accident", "Travel",
    "Medical Malpractice", "Crime and Fidelity",
]

FIRST_NAMES = [
    "alex", "jordan", "sam", "taylor", "morgan", "casey", "robin", "drew",
    "chris", "pat", "lee", "kim", "jamie", "ash", "river", "noor",
    "priya", "sasha", "kiran", "mira", "leo", "zara", "neil", "iris",
]
LAST_NAMES = [
    "morgan", "carter", "hughes", "reid", "knight", "patel", "kumar", "singh",
    "smith", "jones", "taylor", "wilson", "evans", "harris", "wright", "lee",
    "ahmed", "khan", "miller", "young", "king", "scott", "thomas", "white",
]


# ----------------------------------------------------------- generators

def fake_company(value: str) -> str:
    return COMPANIES[_bucket(value, len(COMPANIES), "company")]


def fake_broker(value: str) -> str:
    return BROKERS[_bucket(value, len(BROKERS), "broker")]


def fake_address(value: str) -> str:
    n = ADDRESSES_PREFIX[_bucket(value, len(ADDRESSES_PREFIX), "addr_n")]
    s = ADDRESSES_STREET[_bucket(value, len(ADDRESSES_STREET), "addr_s")]
    return f"{n} {s}"


def fake_city(value: str) -> str:
    return CITIES[_bucket(value, len(CITIES), "city")]


def fake_postal_code(value: str) -> str:
    return POSTAL_CODES[_bucket(value, len(POSTAL_CODES), "postcode")]


def fake_country(value: str) -> str:
    return COUNTRIES[_bucket(value, len(COUNTRIES), "country")]


def fake_currency(value: str) -> str:
    return CURRENCIES[_bucket(value, len(CURRENCIES), "currency")]


def fake_email(value: str) -> str:
    fn = FIRST_NAMES[_bucket(value, len(FIRST_NAMES), "fn")]
    ln = LAST_NAMES[_bucket(value, len(LAST_NAMES), "ln")]
    return f"{fn}.{ln}@example.com"


def fake_quote_number(value: str) -> str:
    h = int(hashlib.sha1(_norm(value).encode()).hexdigest()[:8], 16)
    return str(h % 1_000_000).zfill(6)


def fake_naics_code(value: str) -> str:
    h = int(hashlib.sha1(_norm(value).encode()).hexdigest()[:6], 16)
    return str(h % 900_000 + 100_000)


def fake_product_list(value: str) -> str:
    """
    Generate a realistic-looking list of insurance products, deterministic.
    Tries to preserve the approximate item count of the original.
    """
    s = str(value or "").strip()
    if s in ("", "[]"):
        return "[]"
    # estimate count from the original
    approx = max(1, s.count("', '") + s.count('", "') + 1)
    approx = min(approx, 20)  # cap for readability
    base_idx = _bucket(value, len(INSURANCE_PRODUCTS), "prod_a")
    items = []
    for i in range(approx):
        idx = (base_idx + i * 7) % len(INSURANCE_PRODUCTS)
        items.append(INSURANCE_PRODUCTS[idx])
    # Format like a Python list (matching original CSV style)
    return "[" + ", ".join(f"'{p}'" for p in items) + "]"


def fake_company_list(value: str) -> str:
    """List of company-name-like strings, used for declared_company_name."""
    s = str(value or "").strip()
    if s in ("", "[]"):
        return "[]"
    approx = max(1, s.count("', '") + s.count('", "') + 1)
    approx = min(approx, 5)
    base_idx = _bucket(value, len(COMPANIES), "complist")
    items = [COMPANIES[(base_idx + i * 5) % len(COMPANIES)] for i in range(approx)]
    return "[" + ", ".join(f"'{c}'" for c in items) + "]"


def fake_description(value: str) -> str:
    """Plausible business activity description."""
    activities = [
        "manufacturing and distribution of consumer electronics",
        "retail of household goods and home furnishings",
        "wholesale distribution of pharmaceutical products",
        "software development and SaaS platform operations",
        "commercial property management and leasing",
        "logistics and freight forwarding services",
        "financial advisory and wealth management",
        "construction services for commercial projects",
        "import and distribution of fast-moving consumer goods",
        "consulting services for technology transformation",
        "online retail and e-commerce platform operations",
        "marketing and creative agency services",
        "engineering services for industrial clients",
        "healthcare staffing and clinical services",
        "hospitality operations including hotels and restaurants",
    ]
    return activities[_bucket(value, len(activities), "desc")]
