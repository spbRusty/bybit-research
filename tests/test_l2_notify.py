"""Уведомления l2_screen: финальный вердикт подробный и влезает в лимит ntfy."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import src.l2_screen as L


class TestNotifyReport(unittest.TestCase):
    def _send(self, verdict, **kw):
        sent = {}
        with patch.object(L, "_notify", lambda v, b: sent.update(v=v, b=b)), \
             patch.object(L, "_should_notify", lambda v: True):
            L._notify_report(verdict, **kw)
        return sent

    def test_extra_goes_to_any_verdict(self):
        sent = self._send("NO_CANDIDATE", coverage="ok", extra="Лучший: x")
        self.assertIn("Лучший: x", sent["b"])

    def test_body_fits_ntfy_limit(self):
        sent = self._send("NO_CANDIDATE", extra="я" * 5000)
        self.assertLessEqual(len(sent["b"].encode("utf-8")), 3803)


if __name__ == "__main__":
    unittest.main()
