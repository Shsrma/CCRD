"""Validation of tenant-supplied webhook URLs.

CCRD stores webhook URLs but does not call them yet. Code that adds delivery must also resolve the
host and re-check the resulting IP when connecting, because DNS can change after this check.
"""

import ipaddress
from urllib.parse import urlsplit

_PRIVATE_SUFFIXES = (".localhost", ".local", ".internal", ".intranet", ".lan", ".home.arpa")


def _is_numeric_host(host: str) -> bool:
    """True for spellings such as ``2130706433`` or ``0x7f.1`` that resolvers read as an IPv4."""
    last = host.rsplit(".", 1)[-1]
    return last.isdigit() or last.startswith("0x")


def validate_webhook_url(url: str) -> str:
    """Return ``url`` if it is a plausible public HTTPS endpoint, else raise ValueError."""
    if any(ch.isspace() or not ch.isprintable() for ch in url) or "\\" in url:
        raise ValueError("webhook_url contains invalid characters")
    parts = urlsplit(url)
    if parts.scheme != "https":
        raise ValueError("webhook_url must use https")
    if parts.username or parts.password:
        raise ValueError("webhook_url must not contain credentials")
    try:
        port = parts.port
    except ValueError:
        raise ValueError("webhook_url has an invalid port") from None
    if port not in (None, 443, 8443):
        raise ValueError("webhook_url must use port 443 or 8443")

    host = (parts.hostname or "").rstrip(".").lower()
    if not host:
        raise ValueError("webhook_url must include a host")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if "." not in host or host.endswith(_PRIVATE_SUFFIXES) or _is_numeric_host(host):
            raise ValueError("webhook_url must point to a public host") from None
    else:
        if not address.is_global:
            raise ValueError("webhook_url must point to a public host")
    return url
