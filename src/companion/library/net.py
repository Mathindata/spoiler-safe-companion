"""Downloads that trust the same certificates as the browser.

Python checks HTTPS certificates against its own list. Antivirus "HTTPS scanning" and
company networks re-sign traffic with a certificate that only the operating system's store
knows, so Python fails with CERTIFICATE_VERIFY_FAILED where the browser works. `truststore`
makes Python use the operating system's store instead. Verification stays ON: it is only a
different, and on such machines the correct, list of trusted certificates.
"""

from __future__ import annotations

import ssl
import urllib.error
import urllib.request


def context() -> ssl.SSLContext:
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:  # not installed: Python's own list
        return ssl.create_default_context()


def urlopen(req, timeout: float):
    try:
        return urllib.request.urlopen(req, timeout=timeout, context=context())
    except urllib.error.URLError as err:
        if isinstance(err.reason, ssl.SSLCertVerificationError):
            raise SystemExit(
                f"HTTPS certificate check failed: {err.reason}\n"
                "Something on this machine (antivirus HTTPS scanning, a company proxy) re-signs "
                "web traffic. Install truststore so Python uses Windows' certificates:\n"
                "    pip install truststore\n"
                "and run the command again.") from err
        raise
