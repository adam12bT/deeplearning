"""One admin password, checked on the server; a signed session cookie afterwards.

The password lives only in the ADMIN_PASSWORD secret. The cookie is HttpOnly,
Secure and SameSite=Strict, and admin API calls must also send X-Admin: 1,
which other sites cannot add to a cross-site request.
"""
from collections import deque
import hashlib
import hmac
import secrets
import threading
import time

COOKIE = 'admin_session'
HEADER = 'x-admin'
SESSION_SECONDS = 12 * 3600
MAX_FAILURES = 5
FAILURE_WINDOW = 15 * 60


class Auth:
    def __init__(self, password, secret=None, clock=time.time):
        self.password = password or ''
        self.secret = (secret or secrets.token_hex(32)).encode()
        self.clock = clock
        self.failures = deque(); self.revoked = set(); self._lock = threading.Lock()

    @property
    def configured(self): return bool(self.password)

    def _sign(self, payload):
        return hmac.new(self.secret, payload.encode(), hashlib.sha256).hexdigest()

    def locked_for(self):
        """Seconds until login is allowed again (0 when not locked)."""
        now = self.clock()
        with self._lock:
            while self.failures and now - self.failures[0] > FAILURE_WINDOW: self.failures.popleft()
            if len(self.failures) < MAX_FAILURES: return 0
            return int(FAILURE_WINDOW - (now - self.failures[0])) + 1

    def login(self, password):
        """Return a session token, or None. Callers check locked_for() first."""
        if not self.configured: return None
        given = hashlib.sha256((password or '').encode()).digest()
        expected = hashlib.sha256(self.password.encode()).digest()
        if not hmac.compare_digest(given, expected):
            with self._lock: self.failures.append(self.clock())
            return None
        payload = f'{int(self.clock()) + SESSION_SECONDS}.{secrets.token_hex(16)}'
        return f'{payload}.{self._sign(payload)}'

    def valid(self, token):
        if not self.configured or not token or token.count('.') != 2: return False
        expires, nonce, signature = token.split('.')
        if not hmac.compare_digest(signature, self._sign(f'{expires}.{nonce}')): return False
        return expires.isdigit() and int(expires) > self.clock() and nonce not in self.revoked

    def logout(self, token):
        if token and token.count('.') == 2: self.revoked.add(token.split('.')[1])
