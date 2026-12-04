"""Opt-in DeepSeek first-party API credential routing for BEACON.

This module does not modify OpenLux or other providers. Only the official
DeepSeek HTTPS endpoint is permitted to receive DEEPSEEK_API_KEY.
"""
import os
from urllib.parse import urlsplit

DEEPSEEK_OFFICIAL_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_OFFICIAL_FLASH_MODEL = "deepseek-flash"


def is_deepseek_official_endpoint(base_url: str | None) -> bool:
    """Match the exact official host, not a lookalike subdomain or URL."""
    if not base_url:
        return False
    url = urlsplit(str(base_url))
    return (
        url.scheme == "https"
        and url.hostname == "api.deepseek.com"
        and url.port in (None, 443)
        and url.path.rstrip("/") in ("", "/v1")
        and not url.username
        and not url.password
        and not url.query
        and not url.fragment
    )


def deepseek_official_api_key(base_url: str | None) -> str | None:
    """Return a first-party key only for DeepSeek's official endpoint.

    None means the calling code must preserve its legacy credential routing.
    Missing credentials for an explicitly official URL fail closed, rather
    than accidentally forwarding an OpenLux key to the wrong service.
    """
    if not is_deepseek_official_endpoint(base_url):
        return None
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise ValueError("Set DEEPSEEK_API_KEY to use https://api.deepseek.com")
    return key
