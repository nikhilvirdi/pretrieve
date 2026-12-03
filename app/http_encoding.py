"""Outbound HTTP content encoding policy for the serving application."""

# The locked Python wheel embeds Zstandard 1.5.7 (CVE-2026-124851).
ACCEPT_ENCODING = "gzip, deflate"


def uses_zstandard(content_encoding: str) -> bool:
    return any(
        encoding.strip().lower() == "zstd" for encoding in content_encoding.split(",")
    )
