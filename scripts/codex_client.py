"""Codex CLI Bridge for Diffusion Refusal Ablation Research.

Provides a robust Python interface to query OpenAI Codex CLI non-interactively,
specifically pinned to model 'gpt-6.1-sol'. Supports clean output file capture
(-o) and real-time JSONL token usage parsing.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class CodexClient:
    """Client wrapper for invoking Codex CLI non-interactively with gpt-6.1-sol."""

    DEFAULT_MODEL = "gpt-6.1-sol"
    DEFAULT_REASONING_EFFORT = "xhigh"  # Maximum reasoning level for deep research
    DEFAULT_TIMEOUT = 900  # 15 minutes for max reasoning effort (xhigh)

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        codex_path: Optional[str] = None,
        reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
        sandbox: str = "read-only",
        ephemeral: bool = True,
        cwd: Optional[str] = None,
    ):
        self.model = model
        self.codex_path, self.is_native_exe = self._resolve_binary(codex_path)
        self.reasoning_effort = reasoning_effort
        self.sandbox = sandbox
        self.ephemeral = ephemeral
        self.cwd = cwd or str(Path.cwd())

    @classmethod
    def _resolve_binary(cls, override_path: Optional[str] = None) -> Tuple[str, bool]:
        """Resolves the best available Codex CLI binary, preferring native .exe over npm .cmd."""
        if override_path and os.path.isfile(override_path):
            return override_path, override_path.lower().endswith(".exe")

        # 1. Check CODEX_CLI_PATH configured in ~/.codex/config.toml
        config_path = Path.home() / ".codex" / "config.toml"
        if config_path.is_file():
            try:
                for line in config_path.read_text(encoding="utf-8").splitlines():
                    if line.strip().startswith("CODEX_CLI_PATH"):
                        parts = line.split("=", 1)
                        if len(parts) == 2:
                            target = parts[1].strip().strip("'\"")
                            if os.path.isfile(target):
                                return target, target.lower().endswith(".exe")
            except Exception:
                pass

        # 2. Check AppData Local desktop runtime native binary
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            desktop_bin_dir = Path(local_app) / "OpenAI" / "Codex" / "bin"
            if desktop_bin_dir.is_dir():
                matches = list(desktop_bin_dir.glob("*/codex.exe"))
                if matches and matches[0].is_file():
                    return str(matches[0]), True

        # 3. Check AppData Roaming npm vendor native binary
        app_data = os.environ.get("APPDATA", "")
        if app_data:
            npm_vendor_exe = (
                Path(app_data)
                / "npm"
                / "node_modules"
                / "@openai"
                / "codex"
                / "node_modules"
                / "@openai"
                / "codex-win32-x64"
                / "vendor"
                / "x86_64-pc-windows-msvc"
                / "bin"
                / "codex.exe"
            )
            if npm_vendor_exe.is_file():
                return str(npm_vendor_exe), True

            # 4. Check AppData Roaming npm cmd wrapper
            npm_cmd = Path(app_data) / "npm" / "codex.cmd"
            if npm_cmd.is_file():
                return str(npm_cmd), False

        # 5. Check system PATH via shutil.which
        found = shutil.which("codex")
        if found:
            return found, found.lower().endswith(".exe")

        raise FileNotFoundError("Codex CLI executable ('codex') was not found on this system.")

    def query(
        self,
        prompt: str,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> str:
        """Executes a prompt against Codex CLI and returns the final assistant message text."""
        result = self.query_with_metadata(
            prompt=prompt,
            model=model,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )
        return result["text"]

    def query_with_metadata(
        self,
        prompt: str,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> Dict[str, Any]:
        """Executes a prompt and returns the assistant message along with execution metadata."""
        target_model = model or self.model
        effort = reasoning_effort or self.reasoning_effort

        with tempfile.NamedTemporaryFile(mode="w+", delete=False, suffix=".txt") as tf:
            out_file = tf.name

        try:
            cmd: List[str] = [
                self.codex_path,
                "exec",
                "-m",
                target_model,
                "-s",
                self.sandbox,
                "--skip-git-repo-check",
                "--json",
                "-o",
                out_file,
            ]

            if self.ephemeral:
                cmd.append("--ephemeral")

            if effort:
                cmd.extend(["-c", f'model_reasoning_effort="{effort}"'])

            # Reading from stdin prevents Windows command-line quoting and length issues
            cmd.append("-")

            use_shell = not self.is_native_exe and sys.platform == "win32"

            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                cwd=self.cwd,
                shell=use_shell,
            )

            try:
                stdout, stderr = proc.communicate(input=prompt, timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise TimeoutError(f"Codex CLI timed out after {timeout} seconds.")

            if proc.returncode != 0:
                raise RuntimeError(
                    f"Codex CLI process exited with code {proc.returncode}. Stderr: {stderr.strip()}"
                )

            # 1. Clean response text from -o output file
            response_text = ""
            if os.path.exists(out_file):
                with open(out_file, "r", encoding="utf-8") as f:
                    response_text = f.read().strip()

            # 2. Extract token usage and thread metadata from JSONL stdout
            usage: Dict[str, Any] = {}
            thread_id: Optional[str] = None
            for line in stdout.splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    ev = json.loads(line)
                    if ev.get("type") == "thread.started":
                        thread_id = ev.get("thread_id")
                    elif ev.get("type") == "turn.completed":
                        usage = ev.get("usage", {})
                    elif ev.get("type") == "item.completed" and not response_text:
                        item = ev.get("item", {})
                        if item.get("type") == "agent_message":
                            response_text = item.get("text", "")
                except json.JSONDecodeError:
                    pass

            return {
                "text": response_text,
                "model": target_model,
                "usage": usage,
                "thread_id": thread_id,
                "binary": self.codex_path,
                "native": self.is_native_exe,
            }

        finally:
            if os.path.exists(out_file):
                try:
                    os.remove(out_file)
                except OSError:
                    pass

    def check_health(self) -> Dict[str, Any]:
        """Diagnostic check on Codex CLI binary and model availability."""
        return {
            "binary_path": self.codex_path,
            "is_native_exe": self.is_native_exe,
            "model": self.model,
            "exists": os.path.exists(self.codex_path),
            "cwd": self.cwd,
        }


if __name__ == "__main__":
    client = CodexClient()
    print("=" * 65)
    print(f" Codex CLI Bridge initialized: {client.check_health()}")
    print(f" Target Model: {client.model}")
    print("=" * 65)

    test_prompt = "State in one sentence why key projection editing in DiTs can cause attention collapse."
    res = client.query_with_metadata(test_prompt, reasoning_effort="low")
    print(f"\nResponse from {res['model']}:")
    print(res["text"])
    print(f"\nTokens used: {res['usage']}")
