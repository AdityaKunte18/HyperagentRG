"""Minimal fallback dataset for outlines import-time compatibility.

This package is only used because some environments end up with broken
`pyairports` metadata installed but without the importable Python module.
`outlines.types.airports` only needs `AIRPORT_LIST` to exist at import time.
"""

# Tuple shape matches what outlines expects: the IATA code lives at index 3.
AIRPORT_LIST = [
    ("Chicago O'Hare International Airport", "US", "ORD", "ORD"),
    ("Dallas Fort Worth International Airport", "US", "DFW", "DFW"),
    ("Los Angeles International Airport", "US", "LAX", "LAX"),
    ("John F. Kennedy International Airport", "US", "JFK", "JFK"),
]
