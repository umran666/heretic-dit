"""Unit tests for Codex CLI assistant bridge.
"""

import os
from unittest.mock import MagicMock, patch

import pytest

from scripts.codex_client import CodexClient


def test_codex_client_binary_resolution():
    """Verify that CodexClient successfully finds the native codex binary on this system."""
    client = CodexClient()
    info = client.check_health()
    assert info["exists"] is True, "Codex binary not found"
    assert "codex.exe" in info["binary_path"].lower()
    assert info["model"] == "gpt-6.1-sol"


def test_codex_client_mock_query():
    """Verify command assembly, JSONL parsing, and output extraction with mock subprocess."""
    with patch("subprocess.Popen") as mock_popen:
        mock_proc = MagicMock()
        mock_proc.returncode = 0
        mock_proc.communicate.return_value = (
            '{"type": "thread.started", "thread_id": "test-thread-123"}\n'
            '{"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 50}}\n',
            "",
        )
        mock_popen.return_value = mock_proc

        with patch("builtins.open") as mock_open:
            mock_file = MagicMock()
            mock_file.read.return_value = "Mocked GPT-6.1-Sol scientific explanation."
            mock_open.return_value.__enter__.return_value = mock_file

            with patch("os.path.exists", return_value=True):
                client = CodexClient(model="gpt-6.1-sol")
                res = client.query_with_metadata("Test prompt", reasoning_effort="low")

                assert res["model"] == "gpt-6.1-sol"
                assert res["thread_id"] == "test-thread-123"
                assert res["usage"]["input_tokens"] == 100
                assert "Mocked GPT-6.1-Sol" in res["text"]
