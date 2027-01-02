import ipaddress
import logging
import os
import re
import socket
from collections.abc import Callable
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

try:
    import trafilatura
except ImportError:
    trafilatura = None  # type: ignore[assignment]

from goldpan import __version__
from goldpan.core.schemas import DocumentInfo, RawContent
from goldpan.firewall.context_firewall import AgentContextFirewall

logger = logging.getLogger(__name__)

_BLOCKED_HOSTNAMES = frozenset(
    {
        "169.254.169.254",
        "metadata.google.internal",
        "metadata.goog",
        "localhost",
    }
)


def _is_forbidden_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP (or IPv4-mapped IPv6 address) is non-public/internal."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        f"Chrome/131.0.0.0 Safari/537.36 GoldPanAI/{__version__}"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

YOUTUBE_ID_PATTERN = re.compile(
    r"(?:v=|youtu\.be/|/embed/|/shorts/|/v/)([0-9A-Za-z_-]{11})(?:[^0-9A-Za-z_-]|$)"
)


class HybridWebExtractor:
    def __init__(
        self,
        use_playwright_fallback: bool = True,
        firewall_mode: str = "sanitize",
        allow_private_hosts: bool = False,
        progress_callback: Callable[[float, float | None, str | None], None]
        | None = None,
    ) -> None:
        self.use_playwright_fallback = use_playwright_fallback
        self.firewall_mode = firewall_mode
        self.allow_private_hosts = allow_private_hosts
        self.progress_callback = progress_callback
        self.firewall = AgentContextFirewall(mode=firewall_mode)

    def _allow_private_urls(self) -> bool:
        return (
            self.allow_private_hosts
            or os.environ.get("GOLDPAN_ALLOW_PRIVATE_URLS") == "1"
        )

    def _validate_url(self, url: str) -> str:
        cleaned = url.strip()
        parsed = urlparse(cleaned)
        scheme = (parsed.scheme or "").lower()
        host = (parsed.hostname or "").lower().rstrip(".")
        if scheme not in ("http", "https") or not parsed.netloc or not host:
            raise ValueError(f"Invalid URL scheme or host: {url}")

        if self._allow_private_urls():
            return cleaned

        if host in _BLOCKED_HOSTNAMES or host.endswith((".localhost", ".local")):
            raise ValueError(f"Blocked local or metadata hostname: {host}")

        try:
            literal_ip = ipaddress.ip_address(host)
        except ValueError:
            literal_ip = None

        if literal_ip is not None:
            if _is_forbidden_ip(literal_ip):
                raise ValueError(f"Blocked non-public IP address: {host}")
            return cleaned

        port = parsed.port or (443 if scheme == "https" else 80)
        try:
            addr_infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror:
            logger.debug(
                "DNS resolution failed during URL validation for host: %s", host
            )
            return cleaned

        for info in addr_infos:
            resolved_ip_str = info[4][0]
            try:
                resolved_ip = ipaddress.ip_address(resolved_ip_str)
            except ValueError:
                continue
            if _is_forbidden_ip(resolved_ip):
                raise ValueError(
                    f"Blocked host '{host}' resolving to non-public IP: "
                    f"{resolved_ip_str}"
                )

        return cleaned

    def _safe_http_get(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        timeout: int = 12,
        max_redirects: int = 5,
    ) -> requests.Response:
        current_url = self._validate_url(url)
        req_headers = headers if headers is not None else DEFAULT_HEADERS

        for _ in range(max_redirects + 1):
            response = requests.get(
                current_url,
                headers=req_headers,
                timeout=timeout,
                allow_redirects=False,
            )
            if 300 <= response.status_code < 400:
                location = response.headers.get("Location") or response.headers.get(
                    "location"
                )
                if not location:
                    return response
                next_url = urljoin(current_url, str(location).strip())
                close_fn = getattr(response, "close", None)
                if callable(close_fn):
                    close_fn()
                current_url = self._validate_url(next_url)
                continue
            return response

        raise ValueError(
            f"Too many redirects (exceeded {max_redirects}) for URL: {url}"
        )

    def _extract_youtube_id(self, url: str) -> str | None:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if not ("youtube.com" in host or "youtu.be" in host):
            return None
        match = YOUTUBE_ID_PATTERN.search(url)
        return match.group(1) if match else None

    def _extract_youtube(self, url: str, video_id: str) -> RawContent:
        try:
            from youtube_transcript_api import YouTubeTranscriptApi

            ytt_api = YouTubeTranscriptApi()
            transcript_list = ytt_api.list(video_id)
            try:
                transcript = transcript_list.find_transcript(["en", "vi"])
            except Exception:
                transcript = next(iter(transcript_list))
            data = transcript.fetch()
            text = "\n".join([getattr(t, "text", str(t)) for t in data])
            doc_info = DocumentInfo(source_url=url, title=f"YouTube Video - {video_id}")
            return RawContent(text=text, doc_info=doc_info, original_format="youtube")
        except Exception as e:
            raise ValueError(f"Could not extract YouTube transcript: {e!s}") from e

    def extract(self, url: str) -> RawContent:
        url = self._validate_url(url)
        cb = self.progress_callback
        check_cancelled = getattr(cb, "check_cancelled", None)
        if callable(check_cancelled):
            check_cancelled()

        yt_id = self._extract_youtube_id(url)
        if yt_id:
            yt_res = self._extract_youtube(url, yt_id)
            if cb is not None:
                cb(4.0, 4.0, "YouTube transcript extraction complete")
            return yt_res

        if "github.com" in url and "/blob/" in url:
            url = url.replace("github.com", "raw.githubusercontent.com").replace(
                "/blob/", "/"
            )

        html = ""
        soup = None
        computed_hidden_stripped = 0
        pw_used = False

        try:
            response = self._safe_http_get(url, headers=DEFAULT_HEADERS, timeout=12)
            response.raise_for_status()
            html = response.text
            soup = BeautifulSoup(html, "html.parser")
            text_len = len(soup.get_text(strip=True))
            if cb is not None:
                cb(1.0, 4.0, "HTTP fetch complete")

            if text_len < 500 and self.use_playwright_fallback:
                if callable(check_cancelled):
                    check_cancelled()
                pw_html, stripped = self._extract_with_playwright(url)
                if pw_html:
                    pw_used = True
                    html = pw_html
                    computed_hidden_stripped += stripped
                    soup = BeautifulSoup(html, "html.parser")
                if cb is not None:
                    cb(2.0, 4.0, "Playwright fallback complete")
        except ValueError:
            raise
        except Exception as req_err:
            if cb is not None:
                cb(1.0, 4.0, "HTTP fetch failed; attempting Playwright fallback")
            if self.use_playwright_fallback:
                if callable(check_cancelled):
                    check_cancelled()
                pw_html, stripped = self._extract_with_playwright(url)
                if not pw_html:
                    raise req_err
                pw_used = True
                html = pw_html
                computed_hidden_stripped += stripped
                soup = BeautifulSoup(html, "html.parser")
                if cb is not None:
                    cb(2.0, 4.0, "Playwright fallback complete")
            else:
                raise req_err

        # Step 1.5: Agent Context Firewall HTML/CSS DOM sanitization BEFORE Trafilatura
        _ = pw_used
        if callable(check_cancelled):
            check_cancelled()
        cleaned_html, fw_report = self.firewall.process_html(html)
        if cb is not None:
            cb(3.0, 4.0, "DOM style firewall complete")
        if computed_hidden_stripped > 0:
            fw_report.sanitized_count += computed_hidden_stripped
            if "playwright_computed_css_hidden" not in fw_report.signals:
                fw_report.signals.append("playwright_computed_css_hidden")
            fw_report.is_suspicious = True
            fw_report.risk_score = max(fw_report.risk_score, 0.85)
            if self.firewall_mode == "strict":
                from ..core.exceptions import PromptInjectionBlockedError

                raise PromptInjectionBlockedError(
                    f"Prompt injection blocked by Tier-2 Playwright Computed-Style Firewall: {computed_hidden_stripped} elements hidden via external CSS.",
                    risk_score=fw_report.risk_score,
                    signals=fw_report.signals,
                )

        soup = BeautifulSoup(cleaned_html, "html.parser")
        parsed_base = urlparse(url)
        base_origin = f"{parsed_base.scheme}://{parsed_base.netloc}"
        for tag in soup.find_all(["img", "a"]):
            for attr in ("src", "href"):
                val = tag.get(attr)
                if (
                    isinstance(val, str)
                    and val.startswith("/")
                    and not val.startswith("//")
                ):
                    tag[attr] = base_origin + val
        cleaned_html = str(soup)

        # Step 2: Extract main content via Trafilatura (falls back to BeautifulSoup if [web] extra not installed)
        if trafilatura is not None:
            extracted_text = trafilatura.extract(
                cleaned_html,
                include_links=True,
                include_images=True,
                include_tables=True,
            )
        else:
            extracted_text = None

        if not extracted_text:
            extracted_text = (
                soup.get_text(separator="\n", strip=True)
                if soup is not None
                else cleaned_html
            )

        if not extracted_text or not extracted_text.strip():
            raise ValueError(f"No readable text content could be extracted from {url}")

        if cb is not None:
            cb(4.0, 4.0, "Trafilatura extraction complete")

        title = url
        if soup is not None and soup.title and soup.title.string:
            title = soup.title.string.strip()

        doc_info = DocumentInfo(
            source_url=url,
            title=title,
            metadata={"firewall": fw_report.model_dump()},
        )
        return RawContent(
            text=extracted_text,
            doc_info=doc_info,
            original_format="html",
        )

    def _extract_with_playwright(self, url: str) -> tuple[str | None, int]:
        """
        Tier-2 Computed-Style DOM Firewall:
        Uses headless Chromium via Playwright to evaluate rendered computed styles
        (window.getComputedStyle), stripping elements hidden via external CSS stylesheets,
        dynamic stylesheets, or transform off-screen positioning before serializing HTML.
        """
        try:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as p:
                browser = None
                for ch in (None, "chrome", "msedge"):
                    try:
                        browser = (
                            p.chromium.launch(headless=True)
                            if ch is None
                            else p.chromium.launch(channel=ch, headless=True)
                        )
                        break
                    except Exception:
                        continue
                if browser is None:
                    raise RuntimeError(
                        "No headless Chromium/Chrome/Edge binary available"
                    )
                page = browser.new_page(user_agent=DEFAULT_HEADERS["User-Agent"])
                try:
                    if url.lower().startswith(("http://", "https://")):

                        def _route_guard(route: Any) -> None:
                            req_url = route.request.url
                            lower_req = req_url.lower()
                            if lower_req.startswith(("http://", "https://")):
                                try:
                                    self._validate_url(req_url)
                                except ValueError:
                                    logger.warning(
                                        "[Playwright SSRF Guard] Blocked request to %s",
                                        req_url,
                                    )
                                    route.abort()
                                    return
                            elif lower_req.startswith(("data:", "blob:", "about:")):
                                pass
                            else:
                                route.abort()
                                return
                            route.continue_()

                        page.route("**/*", _route_guard)

                    page.goto(url, wait_until="domcontentloaded", timeout=15000)

                    should_remove = self.firewall_mode != "audit"
                    stripped_count = page.evaluate(
                        """
                    (shouldRemove) => {
                        let count = 0;
                        const elements = Array.from(document.querySelectorAll('*'));
                        for (const el of elements) {
                            try {
                                if (['HTML', 'HEAD', 'BODY', 'META', 'TITLE', 'SCRIPT', 'STYLE', 'LINK'].includes(el.tagName)) continue;
                                const style = window.getComputedStyle(el);
                                const bg = style.backgroundColor || '';
                                const fg = style.color || '';
                                const sameColorStealth = (
                                    bg && bg !== 'rgba(0, 0, 0, 0)' && bg !== 'transparent' && fg === bg
                                );
                                const rect = el.getBoundingClientRect();
                                const offscreenRect = (
                                    rect.width > 0 && (rect.right < -500 || rect.bottom < -500 || rect.left < -2000 || rect.top < -2000)
                                );
                                const isHidden = 
                                    el.hasAttribute('hidden') ||
                                    style.display === 'none' ||
                                    style.visibility === 'hidden' ||
                                    parseFloat(style.opacity) === 0 ||
                                    parseFloat(style.fontSize) <= 1 ||
                                    style.clip === 'rect(0px, 0px, 0px, 0px)' ||
                                    style.clipPath === 'inset(50%)' ||
                                    (style.transform && style.transform.includes('-9999')) ||
                                    sameColorStealth ||
                                    offscreenRect;

                                if (isHidden) {
                                    if (shouldRemove) {
                                        el.remove();
                                    }
                                    count++;
                                }
                            } catch (e) {}
                        }
                        return count;
                    }
                    """,
                        should_remove,
                    )
                    html = page.content()
                    return html, int(stripped_count or 0)
                finally:
                    browser.close()
        except Exception as e:
            logger.warning("[Playwright Fallback] Warning: %s", e)
            # Graceful deterministic fallback when Chromium binary is not installed
            try:
                raw_html = ""
                if url.startswith("file:///"):
                    from urllib.request import url2pathname

                    file_part = url[len("file://") :]
                    local_path = url2pathname(file_part)
                    if not os.path.exists(local_path) and file_part.startswith("/"):
                        local_path = file_part.lstrip("/")
                    with open(local_path, "r", encoding="utf-8", errors="ignore") as f:
                        raw_html = f.read()
                elif url.startswith(("http://", "https://")):
                    resp = self._safe_http_get(
                        url, headers=DEFAULT_HEADERS, timeout=12
                    )
                    if resp.ok:
                        raw_html = resp.text
                if raw_html:
                    cleaned_html, rep = self.firewall.process_html(raw_html)
                    return cleaned_html, int(rep.sanitized_count or 0)
            except Exception:
                pass
            return None, 0
