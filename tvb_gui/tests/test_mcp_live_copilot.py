#!/usr/bin/env python3
"""End-to-end local verification of tvb-mcp copiloting:
  1. Headless mode (tvb-mcp alone)
  2. Live tvb-tui in a pseudo-terminal (PTY)
  3. Live tvb-studio Desktop GUI window (OpenGL PNG screenshot + clean quit)
"""
import argparse
import base64
import json
import os
import pty
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


class McpClient:
    def __init__(self, mcp_bin: str, storage_dir: str, headless_only: bool = False):
        cmd = [mcp_bin, "--storage", storage_dir]
        if headless_only:
            cmd.append("--headless-only")
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._next_id = 1
        resp = self.rpc("initialize", {"protocolVersion": "2024-11-05"})
        assert "result" in resp, f"initialize failed: {resp}"
        self.notify("notifications/initialized", {})

    def notify(self, method: str, params: dict):
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()

    def rpc(self, method: str, params: dict):
        rid = self._next_id
        self._next_id += 1
        req = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read()
            raise RuntimeError(f"MCP EOF on {method}; stderr={err}")
        return json.loads(line)

    def call_tool(self, name: str, args: dict = None):
        resp = self.rpc("tools/call", {"name": name, "arguments": args or {}})
        assert "result" in resp, f"tools/call {name} failed: {resp}"
        res = resp["result"]
        assert not res.get("isError", False), f"tool {name} returned error: {res}"
        return res["content"]

    def call_tool_json(self, name: str, args: dict = None):
        content = self.call_tool(name, args)
        return json.loads(content[0]["text"])

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=5)


def wait_for_copilot_json(storage_dir: str, timeout_s: float = 15.0) -> Path:
    p = Path(storage_dir) / "copilot.json"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if p.is_file():
            return p
        time.sleep(0.1)
    raise TimeoutError(f"Timed out waiting for {p}")


def test_headless(mcp_bin: str):
    print("[1/3] Testing tvb-mcp headless mode...")
    tmp = tempfile.mkdtemp(prefix="tvb_mcp_headless_")
    try:
        mcp = McpClient(mcp_bin, tmp, headless_only=True)
        try:
            st = mcp.call_tool_json("tvb_ui_status")
            assert st["result"]["surface"] == "headless", st
            cat = mcp.call_tool_json("tvb_catalog_list", {"kind": "tools"})
            assert len(cat["catalog"]["tools"]) >= 10, cat
            add = mcp.call_tool_json("tvb_cell_add", {
                "tool_id": "dyn.phase_plane_2d",
                "params": {"model": "MontbrioPazoRoxin"},
                "auto_run": True,
                "wait": True,
            })
            cid = add["result"]["cell_id"]
            assert cid, add
            sess = mcp.call_tool_json("tvb_session_get")
            assert any(c["id"] == cid and c["state"] == "clean" for c in sess["result"]["cells"]), sess
            # Verify wrong-typed set_policy returns clean error without crashing tvb-mcp
            bad_pol = mcp.rpc("tools/call", {
                "name": "tvb_session_manage",
                "arguments": {"action": "set_policy", "enabled": "not-a-bool"},
            })
            assert "result" in bad_pol and bad_pol["result"].get("isError", False), bad_pol
            ping = mcp.rpc("ping", {})
            assert "result" in ping, ping
            print("  -> headless PASSED (surface=headless, cell=", cid, ")")
        finally:
            mcp.close()
        # Verify malformed Content-Length exits cleanly without throwing/aborting
        for hdr in (b"Content-Length: bad\r\n\r\n{}", b"Content-Length: 999999999999\r\n\r\n{}"):
            p = subprocess.run([mcp_bin, "--storage", tmp], input=hdr, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5)
            assert p.returncode == 0 and b"terminate called" not in p.stderr and b"what()" not in p.stderr, (hdr, p.returncode, p.stderr)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_live_tui(mcp_bin: str, tui_bin: str):
    import fcntl
    import struct
    import termios
    import threading

    print("[2/3] Testing tvb-mcp live copilot with tvb-tui (PTY)...")
    tmp = tempfile.mkdtemp(prefix="tvb_mcp_tui_")
    master_fd, slave_fd = pty.openpty()
    try:
        fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, struct.pack("HHHH", 36, 120, 0, 0))
    except OSError:
        pass
    stop_drain = threading.Event()

    def drain_pty():
        while not stop_drain.is_set():
            try:
                data = os.read(master_fd, 65536)
                if not data:
                    break
            except OSError:
                break

    drain_thr = threading.Thread(target=drain_pty, daemon=True)
    drain_thr.start()
    tui_proc = subprocess.Popen(
        [tui_bin, "--storage", tmp],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=subprocess.PIPE,
        close_fds=True,
    )
    os.close(slave_fd)
    mcp = None
    try:
        wait_for_copilot_json(tmp, timeout_s=12.0)
        mcp = McpClient(mcp_bin, tmp)
        st = mcp.call_tool_json("tvb_ui_status")
        assert st["result"]["surface"] == "tui", st
        add = mcp.call_tool_json("tvb_cell_add", {
            "tool_id": "dyn.phase_plane_2d",
            "params": {"model": "MontbrioPazoRoxin"},
            "auto_run": True,
            "wait": True,
            "focus": True,
        })
        cid = add["result"]["cell_id"]
        mcp.call_tool_json("tvb_cell_update", {"cell_id": cid, "params": {"model": "Generic2dOscillator"}})
        mcp.call_tool_json("tvb_session_run", {"cell_id": cid, "wait": True})
        mcp.call_tool_json("tvb_ui_control", {"focus_cell_id": cid})
        snap = mcp.call_tool("tvb_ui_snapshot", {"cols": 120, "rows": 36})
        txt = snap[0]["text"]
        assert len(txt) > 200 and ("Generic2d" in txt or "phase" in txt.lower() or "COPILOT" in txt), txt[:400]
        print("  -> live tvb-tui PASSED (chars=", len(txt), ", cell=", cid, ")")
        try:
            mcp.call_tool_json("tvb_ui_control", {"quit": True})
        except Exception:
            pass
    finally:
        if mcp:
            mcp.close()
        stop_drain.set()
        try:
            tui_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            tui_proc.kill()
            tui_proc.wait(timeout=5)
        os.close(master_fd)
        shutil.rmtree(tmp, ignore_errors=True)


def test_live_gui(mcp_bin: str, gui_bin: str):
    print("[3/3] Testing tvb-mcp live copilot with tvb-studio GUI...")
    tmp = tempfile.mkdtemp(prefix="tvb_mcp_gui_")
    gui_proc = subprocess.Popen(
        [gui_bin, "--headless", "--storage", tmp],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    mcp = None
    try:
        try:
            wait_for_copilot_json(tmp, timeout_s=15.0)
        except TimeoutError:
            err = gui_proc.stderr.read() if gui_proc.poll() is not None else "(still running)"
            raise RuntimeError(f"tvb-studio did not publish copilot.json; stderr={err}")
        mcp = McpClient(mcp_bin, tmp)
        st = mcp.call_tool_json("tvb_ui_status")
        assert st["result"]["surface"] == "gui", st
        add = mcp.call_tool_json("tvb_cell_add", {
            "tool_id": "dyn.phase_plane_2d",
            "params": {"model": "MontbrioPazoRoxin"},
            "auto_run": True,
            "wait": True,
            "focus": True,
        })
        cid = add["result"]["cell_id"]
        mcp.call_tool_json("tvb_ui_control", {"focus_cell_id": cid, "workspace": "session"})
        time.sleep(0.3)
        png_path = os.path.join(tmp, "gui_copilot_snap.png")
        snap = mcp.call_tool("tvb_ui_snapshot", {"output_path": png_path})
        assert snap[0]["type"] == "image" and snap[0]["mimeType"] == "image/png", snap
        png_bytes = base64.b64decode(snap[0]["data"])
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG header"
        assert len(png_bytes) > 1000, f"PNG unexpectedly small: {len(png_bytes)}"
        meta = json.loads(snap[1]["text"])
        assert meta["width"] > 0 and meta["height"] > 0, meta
        print(f"  -> live tvb-studio GUI PASSED ({meta['width']}x{meta['height']}, {len(png_bytes)} bytes PNG, cell={cid})")
        try:
            mcp.call_tool_json("tvb_ui_control", {"quit": True})
        except Exception:
            pass
    finally:
        if mcp:
            mcp.close()
        try:
            gui_proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            gui_proc.terminate()
            gui_proc.wait(timeout=5)
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="tvb_gui/build-macos")
    ap.add_argument("--skip-gui", action="store_true")
    args = ap.parse_args()
    b = Path(args.build_dir).resolve()
    mcp_bin = str(b / "tvb-mcp")
    tui_bin = str(b / "tvb-tui")
    gui_bin = str(b / "tvb-studio")
    test_headless(mcp_bin)
    test_live_tui(mcp_bin, tui_bin)
    if not args.skip_gui:
        test_live_gui(mcp_bin, gui_bin)
    print("ALL MCP LIVE COPILOT TESTS PASSED.")


if __name__ == "__main__":
    main()
