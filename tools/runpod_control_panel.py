#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local Runpod & Isaac Sim Multi-Band Portal Control Panel.

Pure Python standard library (zero pip dependencies). Runs strictly on 127.0.0.1:8787
and talks directly to Runpod REST v2 (https://api.runpod.io/v2) and your Pod's
live multi-band portal (https://<podId>-8080.proxy.runpod.net).

Features:
- Start / Stop / Restart Pod with configurable auto-stop time cap (stopAt)
- Live cost rate, uptime, session spend estimate, and auto-stop countdown
- Live Portal health & GPU telemetry check (works even without an API key)
- 1-click Bootstrap/Launch Portal after a Pod restart (reinstalls venv on container disk)
- 1-click nvidia-smi, Step A CUDA benchmark, Portal log tail, and Jupyter auto-login
- Live stock checker for RTX 4000 Ada / RTX PRO 4500 / RTX 4090

Usage:
    python tools/runpod_control_panel.py
"""

from __future__ import annotations

import datetime
import json
import os
import re
import shlex
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

RUNPOD_API_BASE = "https://api.runpod.io/v2"
DEFAULT_POD_ID = os.environ.get("RUNPOD_POD_ID", "3a5p4h4dn5x1jb")
DEFAULT_PORTAL_TOKEN = os.environ.get("PORTAL_TOKEN", "ms4090_9f3a7c2e8b1d5f4a")
DEFAULT_REPO_URL = "https://github.com/EthanCui2008/IsaacSimSensors.git"
DEFAULT_BRANCH = "multisensor-phase1"
LOCAL_CONFIG_PATH = Path.home() / ".isaacsim_runpod_panel.json"


# ---------------------------------------------------------------------------
# Config & Runpod REST v2 client
# ---------------------------------------------------------------------------

def _load_saved_config() -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "api_key": os.environ.get("RUNPOD_API_KEY", "").strip(),
        "pod_id": DEFAULT_POD_ID,
        "portal_token": DEFAULT_PORTAL_TOKEN,
    }
    if LOCAL_CONFIG_PATH.is_file():
        try:
            saved = json.loads(LOCAL_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                if not cfg["api_key"] and saved.get("api_key"):
                    cfg["api_key"] = str(saved["api_key"]).strip()
                if saved.get("pod_id"):
                    cfg["pod_id"] = str(saved["pod_id"]).strip()
                if saved.get("portal_token"):
                    cfg["portal_token"] = str(saved["portal_token"]).strip()
        except Exception:
            pass
    # Also check runpodctl config if still missing an API key
    if not cfg["api_key"]:
        rp_toml = Path.home() / ".runpod" / "config.toml"
        if rp_toml.is_file():
            try:
                text = rp_toml.read_text(encoding="utf-8")
                m = re.search(r'apikey\s*=\s*"([^"]+)"', text, re.IGNORECASE)
                if m:
                    cfg["api_key"] = m.group(1).strip()
            except Exception:
                pass
    return cfg


def _save_local_config(cfg: dict[str, Any], remember_key: bool) -> None:
    payload: dict[str, Any] = {
        "pod_id": cfg.get("pod_id", DEFAULT_POD_ID),
        "portal_token": cfg.get("portal_token", DEFAULT_PORTAL_TOKEN),
    }
    if remember_key and cfg.get("api_key"):
        payload["api_key"] = cfg["api_key"]
    LOCAL_CONFIG_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class RunpodClient:
    """Thin stdlib client for Runpod REST v2."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cfg = _load_saved_config()

    def get_public_config(self) -> dict[str, Any]:
        with self._lock:
            key = self._cfg.get("api_key", "")
            return {
                "has_api_key": bool(key),
                "key_preview": f"{key[:6]}...{key[-4:]}" if len(key) > 12 else ("set" if key else ""),
                "pod_id": self._cfg.get("pod_id", DEFAULT_POD_ID),
                "portal_token": self._cfg.get("portal_token", DEFAULT_PORTAL_TOKEN),
            }

    def update_config(
        self,
        *,
        api_key: str | None = None,
        pod_id: str | None = None,
        portal_token: str | None = None,
        remember_key: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if api_key is not None and api_key.strip():
                self._cfg["api_key"] = api_key.strip()
            if pod_id is not None and pod_id.strip():
                self._cfg["pod_id"] = pod_id.strip()
            if portal_token is not None and portal_token.strip():
                self._cfg["portal_token"] = portal_token.strip()
            _save_local_config(self._cfg, remember_key=remember_key)
        return self.get_public_config()

    def _headers(self, require_auth: bool = True) -> dict[str, str]:
        with self._lock:
            key = self._cfg.get("api_key", "")
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "isaacsim-multisensor-panel/1.0",
        }
        if key:
            headers["Authorization"] = f"Bearer {key}"
        elif require_auth:
            raise RuntimeError("No Runpod API key set. Paste your Runpod API key in Settings first.")
        return headers

    def request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        require_auth: bool = True,
        timeout: float = 25.0,
    ) -> tuple[int, Any]:
        url = f"{RUNPOD_API_BASE}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, method=method, headers=self._headers(require_auth))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return resp.status, json.loads(raw) if raw else {}
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw) if raw else {"error": str(err)}
            except json.JSONDecodeError:
                parsed = {"error": raw or str(err)}
            return err.code, parsed
        except Exception as exc:
            return 502, {"error": str(exc)}

    def http_get_json(self, url: str, timeout: float = 5.0) -> tuple[int, Any]:
        req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "panel/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return resp.status, json.loads(raw) if raw else {}
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            return err.code, {"error": raw[:300] or str(err)}
        except Exception as exc:
            return 502, {"error": str(exc)}

    def pod_id(self) -> str:
        with self._lock:
            return self._cfg.get("pod_id", DEFAULT_POD_ID)

    def portal_token(self) -> str:
        with self._lock:
            return self._cfg.get("portal_token", DEFAULT_PORTAL_TOKEN)


def _future_utc_iso(hours: float) -> str:
    dt = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=hours)
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# HTML / CSS / JS single-page widget
# ---------------------------------------------------------------------------

INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Isaac Sim Runpod Control Widget</title>
<style>
  :root {
    color-scheme: dark;
    --bg:#090d14; --card:#111827; --card2:#0d1320; --border:#1f2d42;
    --text:#e5eefc; --muted:#8fa3bf; --accent:#38bdf8;
    --green:#22c55e; --amber:#f59e0b; --red:#ef4444; --purple:#a78bfa;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:14px 20px; border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px; background:#0c121e; }
  header h1 { margin:0; font-size:16px; display:flex; align-items:center; gap:8px; }
  .badge { display:inline-flex; align-items:center; gap:6px; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; font-family:ui-monospace,monospace; border:1px solid var(--border); background:#131d2e; }
  .dot { width:8px; height:8px; border-radius:50%; background:var(--muted); }
  .dot.green { background:var(--green); box-shadow:0 0 8px var(--green); }
  .dot.amber { background:var(--amber); box-shadow:0 0 8px var(--amber); }
  .dot.red { background:var(--red); }

  main { max-width:1180px; margin:0 auto; padding:16px 20px 32px; display:grid; grid-template-columns:1.15fr 0.85fr; gap:16px; }
  @media (max-width:920px) { main { grid-template-columns:1fr; } }

  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; display:flex; flex-direction:column; gap:12px; }
  .card h2 { margin:0; font-size:12px; text-transform:uppercase; letter-spacing:0.8px; color:var(--muted); display:flex; justify-content:space-between; align-items:center; }

  .kpis { display:grid; grid-template-columns:repeat(3, 1fr); gap:8px; }
  @media (max-width:600px) { .kpis { grid-template-columns:repeat(2, 1fr); } }
  .kpi { background:var(--card2); border:1px solid var(--border); border-radius:8px; padding:9px 11px; }
  .kpi span { display:block; font-size:10px; color:var(--muted); text-transform:uppercase; letter-spacing:0.4px; }
  .kpi strong { display:block; margin-top:3px; font-size:14px; font-family:ui-monospace,monospace; }

  .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  button, select, input {
    background:#172235; color:var(--text); border:1px solid var(--border);
    border-radius:8px; padding:8px 12px; font-size:12px; font-family:inherit;
  }
  button { cursor:pointer; font-weight:600; transition:all .12s; display:inline-flex; align-items:center; gap:6px; }
  button:hover:not(:disabled) { border-color:var(--accent); background:#1d2d46; }
  button:disabled { opacity:0.45; cursor:not-allowed; }
  button.primary { background:#12425e; border-color:var(--accent); color:#e0f2fe; }
  button.primary:hover:not(:disabled) { background:#165477; }
  button.go { background:#124229; border-color:var(--green); color:#dcfce7; }
  button.go:hover:not(:disabled) { background:#175635; }
  button.danger { background:#45161c; border-color:var(--red); color:#fee2e2; }
  button.danger:hover:not(:disabled) { background:#5c1c24; }
  button.subtle { background:#121a29; color:var(--muted); }

  input[type=text], input[type=password] { flex:1; min-width:160px; font-family:ui-monospace,monospace; }
  a.btn-link { text-decoration:none; }

  .preview-box { background:#06090f; border:1px solid var(--border); border-radius:8px; overflow:hidden; min-height:180px; display:flex; align-items:center; justify-content:center; color:var(--muted); font-size:12px; position:relative; }
  .preview-box img { width:100%; height:auto; display:block; }

  pre.console {
    margin:0; background:#06090f; border:1px solid var(--border); border-radius:8px;
    padding:10px 12px; font-family:ui-monospace,monospace; font-size:11px; line-height:1.45;
    color:#cbd5e1; max-height:280px; overflow:auto; white-space:pre-wrap; word-break:break-word;
  }
  .banner { background:#1b1a0e; border:1px solid #854d0e; color:#fde68a; border-radius:8px; padding:10px 12px; font-size:12px; line-height:1.45; }
  .stock-table { width:100%; border-collapse:collapse; font-size:12px; font-family:ui-monospace,monospace; }
  .stock-table th, .stock-table td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--border); }
  .stock-table th { color:var(--muted); font-size:10px; text-transform:uppercase; }
  .muted { color:var(--muted); font-size:11px; }
</style>
</head>
<body>
<header>
  <h1>
    <span>Isaac Sim Multi-Sensor Control Widget</span>
    <span id="pod-badge" class="badge"><span class="dot"></span>Loading...</span>
    <span id="portal-badge" class="badge"><span class="dot"></span>Portal: --</span>
  </h1>
  <div class="row">
    <select id="pod-select" title="Select Runpod Pod"></select>
    <button class="subtle" id="btn-refresh">Refresh</button>
  </div>
</header>

<main>
  <!-- LEFT COLUMN: Pod lifecycle + Portal preview -->
  <div style="display:flex; flex-direction:column; gap:16px;">
    <div id="key-banner" class="banner" style="display:none;">
      <strong>Runpod API Key not connected yet.</strong> Portal health checks still work, and you can paste a Runpod API key below (from <a href="https://www.runpod.io/console/user/settings" target="_blank" style="color:#7dd3fc;">Runpod Settings &rarr; API Keys</a>) to enable 1-click Start / Stop / Cap / Remote Exec. Keys stay strictly on <code>127.0.0.1</code>.
    </div>

    <div class="card">
      <h2>
        <span>Instance Lifecycle &amp; Spend Guard</span>
        <span id="pod-id-lbl" class="muted">--</span>
      </h2>
      <div class="kpis">
        <div class="kpi"><span>GPU &amp; Region</span><strong id="k-gpu">--</strong></div>
        <div class="kpi"><span>Hourly Rate</span><strong id="k-rate">--</strong></div>
        <div class="kpi"><span>Uptime / Est. Spend</span><strong id="k-uptime">--</strong></div>
        <div class="kpi"><span>Auto-Stop Cap</span><strong id="k-stopat">--</strong></div>
        <div class="kpi"><span>Warp GPU Step</span><strong id="k-stepms">--</strong></div>
        <div class="kpi"><span>Portal FPS / Frames</span><strong id="k-fps">--</strong></div>
      </div>

      <div class="row">
        <label class="muted" for="cap-hours">Auto-stop:</label>
        <select id="cap-hours">
          <option value="1">1 hour</option>
          <option value="2">2 hours</option>
          <option value="4" selected>4 hours</option>
          <option value="6">6 hours</option>
          <option value="0">No cap</option>
        </select>
        <button class="go" id="btn-start">&#9654; Start Pod</button>
        <button class="danger" id="btn-stop">&#9632; Stop Pod</button>
        <button class="primary" id="btn-setcap">Update Time Cap</button>
        <button class="subtle" id="btn-restart">Restart</button>
      </div>
      <div class="muted">
        <strong>Note:</strong> Stopping ends GPU billing immediately and clears the 60 GB container disk while preserving <code>/workspace</code> (<code>dusty_rose_bat</code>). After restarting a stopped pod, click <strong>Bootstrap &amp; Launch Portal</strong> below.
      </div>
    </div>

    <div class="card">
      <h2>
        <span>Live Multi-Band Video Portal (Port 8080)</span>
        <div class="row">
          <button class="subtle" id="btn-toggle-preview">Show Inline Preview</button>
          <button class="primary" id="btn-open-portal">Open Full Portal &#8599;</button>
          <button class="subtle" id="btn-open-jupyter">Open Jupyter &#8599;</button>
        </div>
      </h2>
      <div class="row">
        <button class="primary" id="btn-boot-portal">&#9889; Bootstrap &amp; Launch Portal</button>
        <button class="subtle" id="btn-check-portal">Check Portal Health</button>
      </div>
      <div id="preview-wrap" class="preview-box" style="display:none;">
        <img id="preview-img" alt="Live Multi-Band MJPEG Preview" />
      </div>
    </div>
  </div>

  <!-- RIGHT COLUMN: Quick remote tasks + Stock + Settings -->
  <div style="display:flex; flex-direction:column; gap:16px;">
    <div class="card">
      <h2><span>Quick Pod Tasks (via Runpod Exec)</span></h2>
      <div class="row">
        <button id="btn-nvidiasmi">GPU Info (nvidia-smi)</button>
        <button id="btn-bench">Run Step A Benchmark</button>
        <button id="btn-portal-log">Tail Portal Log</button>
        <button id="btn-git-pull">Git Pull Repo</button>
        <button id="btn-stock">Check GPU Stock</button>
      </div>
      <pre id="console" class="console">Ready. Click any task above to run it or inspect output.</pre>
    </div>

    <div class="card" id="stock-card" style="display:none;">
      <h2><span>Live SECURE GPU Stock (CUDA &ge; 12.8)</span></h2>
      <table class="stock-table">
        <thead><tr><th>GPU</th><th>VRAM</th><th>Stock</th><th>$/hr</th></tr></thead>
        <tbody id="stock-body"></tbody>
      </table>
    </div>

    <div class="card">
      <h2><span>Connection Settings (Local-Only)</span><span id="key-status" class="muted">--</span></h2>
      <div class="row">
        <input type="password" id="in-key" placeholder="rpa_... Runpod API Key" />
        <label class="muted" style="display:flex;align-items:center;gap:4px;">
          <input type="checkbox" id="in-remember" checked /> Save in ~/.isaacsim_runpod_panel.json
        </label>
      </div>
      <div class="row">
        <input type="text" id="in-pod" placeholder="Pod ID (e.g. 3a5p4h4dn5x1jb)" />
        <input type="text" id="in-token" placeholder="Portal Token" />
        <button class="primary" id="btn-save-cfg">Save</button>
      </div>
    </div>
  </div>
</main>

<script>
let cfg = {};
let podData = null;
let previewOn = false;

function log(msg) {
  const el = document.getElementById("console");
  const ts = new Date().toLocaleTimeString();
  el.textContent = `[${ts}] ${msg}`;
}

async function api(path, method = "GET", body = null) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (body !== null) opts.body = JSON.stringify(body);
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  return { ok: res.ok, status: res.status, data };
}

function fmtDuration(sec) {
  if (!sec || sec < 0) return "--";
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  return h > 0 ? `${h}h ${m}m` : `${m}m`;
}

function fmtCountdown(iso) {
  if (!iso) return "None";
  const ms = Date.parse(iso) - Date.now();
  if (isNaN(ms)) return iso;
  if (ms <= 0) return "Stopping...";
  const mins = Math.round(ms / 60000);
  const h = Math.floor(mins / 60);
  const m = mins % 60;
  const localTime = new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return `${h}h ${m}m left (${localTime})`;
}

async function refreshAll() {
  const r = await api("/api/status");
  if (!r.ok) { log("Status error: " + JSON.stringify(r.data)); return; }
  const { config, pod, pods, portal } = r.data;
  cfg = config;

  document.getElementById("key-banner").style.display = cfg.has_api_key ? "none" : "block";
  document.getElementById("key-status").textContent = cfg.has_api_key ? `Key: ${cfg.key_preview}` : "No key";
  if (!document.getElementById("in-pod").value) document.getElementById("in-pod").value = cfg.pod_id || "";
  if (!document.getElementById("in-token").value) document.getElementById("in-token").value = cfg.portal_token || "";
  document.getElementById("pod-id-lbl").textContent = cfg.pod_id || "--";

  // Populate pod dropdown
  const sel = document.getElementById("pod-select");
  if (Array.isArray(pods) && pods.length > 0) {
    sel.innerHTML = "";
    pods.forEach(p => {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = `${p.name || p.id} (${p.status})`;
      if (p.id === cfg.pod_id) opt.selected = true;
      sel.appendChild(opt);
    });
  } else {
    sel.innerHTML = `<option value="${cfg.pod_id}">${cfg.pod_id}</option>`;
  }

  // Pod status badge & KPIs
  podData = pod;
  const pb = document.getElementById("pod-badge");
  if (pod && pod.status) {
    const st = pod.status;
    const cls = st === "RUNNING" ? "green" : (st === "EXITED" ? "red" : "amber");
    pb.innerHTML = `<span class="dot ${cls}"></span>Pod: ${st}`;
    const gpuName = (pod.gpu && pod.gpu.id) ? pod.gpu.id.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "") : "--";
    document.getElementById("k-gpu").textContent = `${gpuName} · ${pod.dataCenterId || "?"}`;
    const rate = Number(pod.cost || 0);
    document.getElementById("k-rate").textContent = rate ? `$${rate.toFixed(2)}/hr` : "--";
    const up = pod.runtime && pod.runtime.uptime ? Number(pod.runtime.uptime) : 0;
    const est = up > 0 ? `$${((up / 3600) * rate).toFixed(2)}` : "$0.00";
    document.getElementById("k-uptime").textContent = st === "RUNNING" ? `${fmtDuration(up)} (${est})` : "Stopped ($0/hr)";
    document.getElementById("k-stopat").textContent = fmtCountdown(pod.stopAt);

    const actions = pod.actions || [];
    document.getElementById("btn-start").disabled = !actions.includes("start");
    document.getElementById("btn-stop").disabled = !actions.includes("stop");
    document.getElementById("btn-restart").disabled = !actions.includes("restart");
    document.getElementById("btn-setcap").disabled = st !== "RUNNING";
  } else {
    pb.innerHTML = `<span class="dot amber"></span>Pod: ${cfg.has_api_key ? "Not found" : "API key needed"}`;
  }

  // Portal health badge & telemetry
  const plb = document.getElementById("portal-badge");
  if (portal && portal.online) {
    plb.innerHTML = `<span class="dot green"></span>Portal: LIVE`;
    const t = portal.telemetry || {};
    document.getElementById("k-stepms").textContent = t.step_ms !== undefined ? `${t.step_ms} ms (${t.device || "gpu"})` : "Online";
    document.getElementById("k-fps").textContent = t.fps !== undefined ? `${t.fps} FPS (${t.frame_count || 0}f)` : `${portal.frames || 0}f`;
  } else {
    plb.innerHTML = `<span class="dot red"></span>Portal: OFFLINE`;
    document.getElementById("k-stepms").textContent = "--";
    document.getElementById("k-fps").textContent = "Offline";
  }
}

document.getElementById("btn-refresh").onclick = () => { log("Refreshing status..."); refreshAll(); };

document.getElementById("pod-select").onchange = async (e) => {
  await api("/api/config", "POST", { pod_id: e.target.value });
  document.getElementById("in-pod").value = e.target.value;
  refreshAll();
};

document.getElementById("btn-save-cfg").onclick = async () => {
  const payload = {
    api_key: document.getElementById("in-key").value,
    pod_id: document.getElementById("in-pod").value,
    portal_token: document.getElementById("in-token").value,
    remember_key: document.getElementById("in-remember").checked,
  };
  const r = await api("/api/config", "POST", payload);
  document.getElementById("in-key").value = "";
  log("Saved settings: " + JSON.stringify(r.data));
  refreshAll();
};

document.getElementById("btn-start").onclick = async () => {
  const hrs = Number(document.getElementById("cap-hours").value);
  log(`Starting Pod ${cfg.pod_id} (${hrs > 0 ? hrs + "h auto-stop" : "no cap"})...`);
  const r = await api("/api/pod/action", "POST", { action: "start", hours: hrs });
  log(JSON.stringify(r.data, null, 2));
  setTimeout(refreshAll, 2000);
};

document.getElementById("btn-stop").onclick = async () => {
  log(`Stopping Pod ${cfg.pod_id}...`);
  const r = await api("/api/pod/action", "POST", { action: "stop" });
  log(JSON.stringify(r.data, null, 2));
  setTimeout(refreshAll, 1500);
};

document.getElementById("btn-restart").onclick = async () => {
  log(`Restarting Pod ${cfg.pod_id}...`);
  const r = await api("/api/pod/action", "POST", { action: "restart" });
  log(JSON.stringify(r.data, null, 2));
  setTimeout(refreshAll, 2000);
};

document.getElementById("btn-setcap").onclick = async () => {
  const hrs = Number(document.getElementById("cap-hours").value);
  log(`Updating stopAt on Pod ${cfg.pod_id} to ${hrs > 0 ? "+" + hrs + "h" : "cleared"}...`);
  const r = await api("/api/pod/stop_at", "POST", { hours: hrs });
  log(JSON.stringify(r.data, null, 2));
  refreshAll();
};

document.getElementById("btn-open-portal").onclick = () => {
  const url = `https://${cfg.pod_id}-8080.proxy.runpod.net/?token=${encodeURIComponent(cfg.portal_token)}`;
  window.open(url, "_blank");
};

document.getElementById("btn-open-jupyter").onclick = async () => {
  log("Fetching Jupyter token from Pod...");
  const r = await api("/api/task", "POST", { task: "jupyter_token" });
  const tok = (r.data && r.data.token) ? r.data.token : "";
  const url = tok
    ? `https://${cfg.pod_id}-8888.proxy.runpod.net/lab/tree/workspace/Multisensor_Portal.ipynb?token=${encodeURIComponent(tok)}`
    : `https://${cfg.pod_id}-8888.proxy.runpod.net/`;
  log(tok ? `Opening JupyterLab with token (${tok.slice(0, 6)}...)` : "Opened JupyterLab login (start Pod + set API key for auto-token).");
  window.open(url, "_blank");
};

document.getElementById("btn-toggle-preview").onclick = () => {
  previewOn = !previewOn;
  const wrap = document.getElementById("preview-wrap");
  const img = document.getElementById("preview-img");
  document.getElementById("btn-toggle-preview").textContent = previewOn ? "Hide Inline Preview" : "Show Inline Preview";
  wrap.style.display = previewOn ? "flex" : "none";
  img.src = previewOn ? `https://${cfg.pod_id}-8080.proxy.runpod.net/stream.mjpg?token=${encodeURIComponent(cfg.portal_token)}&t=${Date.now()}` : "";
};

document.getElementById("btn-check-portal").onclick = async () => {
  log("Checking portal health...");
  const r = await api("/api/portal/check");
  log(JSON.stringify(r.data, null, 2));
  refreshAll();
};

async function runTask(taskName, label) {
  log(`Running: ${label}...`);
  const r = await api("/api/task", "POST", { task: taskName });
  const out = r.data.stdout || r.data.stderr || JSON.stringify(r.data, null, 2);
  log(`${label} (exit=${r.data.exitCode ?? r.status}):\n${out}`);
  refreshAll();
}

document.getElementById("btn-boot-portal").onclick = () => runTask("boot_portal", "Bootstrap & Launch Portal");
document.getElementById("btn-nvidiasmi").onclick = () => runTask("nvidia_smi", "nvidia-smi");
document.getElementById("btn-bench").onclick = () => runTask("benchmark", "Step A CUDA Benchmark");
document.getElementById("btn-portal-log").onclick = () => runTask("portal_log", "Tail /tmp/portal.log");
document.getElementById("btn-git-pull").onclick = () => runTask("git_pull", "Git Pull multisensor-phase1");

document.getElementById("btn-stock").onclick = async () => {
  log("Checking live SECURE GPU stock (CUDA >= 12.8)...");
  const r = await api("/api/stock");
  if (!r.ok || !Array.isArray(r.data.gpus)) {
    log("Stock check failed: " + JSON.stringify(r.data, null, 2));
    return;
  }
  const card = document.getElementById("stock-card");
  const tbody = document.getElementById("stock-body");
  card.style.display = "flex";
  tbody.innerHTML = "";
  r.data.gpus.forEach(g => {
    const tr = document.createElement("tr");
    const color = g.availability === "NONE" ? "#ef4444" : "#22c55e";
    tr.innerHTML = `<td>${g.id}</td><td>${g.memory} GB</td><td style="color:${color};font-weight:600">${g.availability}</td><td>$${Number(g.securePrice || 0).toFixed(2)}</td>`;
    tbody.appendChild(tr);
  });
  log(`Checked ${r.data.gpus.length} target/in-stock GPUs.`);
};

refreshAll();
setInterval(refreshAll, 10000);
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Local HTTP Server
# ---------------------------------------------------------------------------

def make_handler(client: RunpodClient) -> type[BaseHTTPRequestHandler]:
    html_bytes = INDEX_HTML.encode("utf-8")

    class PanelHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(min(length, 65536))
            return json.loads(raw.decode("utf-8")) if raw else {}

        def _check_portal(self, pod_id: str, token: str) -> dict[str, Any]:
            base = f"https://{pod_id}-8080.proxy.runpod.net"
            hc, hdata = client.http_get_json(f"{base}/health", timeout=4.0)
            if hc != 200 or not isinstance(hdata, dict) or not hdata.get("ok"):
                return {"online": False, "health_status": hc, "detail": hdata}
            sc, sdata = client.http_get_json(
                f"{base}/api/state?token={urllib.parse.quote(token)}", timeout=4.0
            )
            return {
                "online": True,
                "frames": hdata.get("frames", 0),
                "telemetry": sdata.get("telemetry", {}) if sc == 200 and isinstance(sdata, dict) else {},
                "state": sdata.get("state", {}) if sc == 200 and isinstance(sdata, dict) else {},
            }

        def do_GET(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path == "/api/status":
                cfg = client.get_public_config()
                pod_id = cfg["pod_id"]
                pod = None
                pods: list[Any] = []
                if cfg["has_api_key"]:
                    c1, d1 = client.request("GET", "/pods")
                    if c1 == 200 and isinstance(d1, dict):
                        pods = d1.get("pods", [])
                    c2, d2 = client.request("GET", f"/pods/{urllib.parse.quote(pod_id)}")
                    if c2 == 200 and isinstance(d2, dict):
                        pod = d2
                portal = self._check_portal(pod_id, cfg["portal_token"])
                self._send_json({"config": cfg, "pod": pod, "pods": pods, "portal": portal})
                return

            if path == "/api/portal/check":
                self._send_json(self._check_portal(client.pod_id(), client.portal_token()))
                return

            if path == "/api/stock":
                code, data = client.request(
                    "GET",
                    "/catalog/gpus?include=AVAILABILITY&product=POD&cloud=SECURE&count=1&minCudaVersion=12.8",
                    require_auth=False,
                )
                if code != 200 or not isinstance(data, dict):
                    self._send_json({"error": data}, status=code)
                    return
                wanted = {
                    "NVIDIA RTX 4000 Ada Generation",
                    "NVIDIA RTX PRO 4000 Blackwell",
                    "NVIDIA RTX PRO 4500 Blackwell",
                    "NVIDIA GeForce RTX 4090",
                    "NVIDIA L4",
                    "NVIDIA A40",
                    "NVIDIA L40S",
                }
                rows = []
                for g in data.get("gpus", []):
                    if g.get("id") in wanted:
                        rows.append(
                            {
                                "id": g.get("id"),
                                "memory": g.get("memory"),
                                "availability": g.get("availability"),
                                "securePrice": (g.get("price") or {}).get("secure"),
                            }
                        )
                rows.sort(key=lambda r: (r["availability"] == "NONE", r["securePrice"] or 999))
                self._send_json({"gpus": rows})
                return

            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json({"error": f"invalid json: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/config":
                updated = client.update_config(
                    api_key=body.get("api_key"),
                    pod_id=body.get("pod_id"),
                    portal_token=body.get("portal_token"),
                    remember_key=bool(body.get("remember_key", False)),
                )
                self._send_json(updated)
                return

            if path == "/api/pod/action":
                action = str(body.get("action", "")).lower()
                if action not in ("start", "stop", "restart"):
                    self._send_json({"error": "action must be start, stop, or restart"}, status=HTTPStatus.BAD_REQUEST)
                    return
                req_body: dict[str, Any] = {"action": action}
                hours = float(body.get("hours", 0) or 0)
                if action == "start" and hours > 0:
                    req_body["stopAt"] = _future_utc_iso(hours)
                try:
                    code, data = client.request("POST", f"/pods/{urllib.parse.quote(client.pod_id())}/action", req_body)
                except RuntimeError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.UNAUTHORIZED)
                    return
                self._send_json(data, status=code if 200 <= code < 600 else 502)
                return

            if path == "/api/pod/stop_at":
                hours = float(body.get("hours", 0) or 0)
                req_body = {"stopAt": _future_utc_iso(hours) if hours > 0 else None}
                try:
                    code, data = client.request("PATCH", f"/pods/{urllib.parse.quote(client.pod_id())}", req_body)
                except RuntimeError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.UNAUTHORIZED)
                    return
                self._send_json(data, status=code if 200 <= code < 600 else 502)
                return

            if path == "/api/task":
                task = str(body.get("task", ""))
                token = client.portal_token()
                cmd_map = {
                    "nvidia_smi": ["nvidia-smi", "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total", "--format=csv"],
                    "portal_log": ["sh", "-c", "tail -n 40 /tmp/portal.log 2>/dev/null || echo 'No /tmp/portal.log yet'"],
                    "jupyter_token": ["sh", "-c", "printf '%s' \"$JUPYTER_PASSWORD\""],
                    "git_pull": [
                        "sh",
                        "-c",
                        (
                            "if [ ! -d /root/IsaacSimSensors.git ]; then "
                            f"git -c filter.lfs.smudge= -c filter.lfs.required=false clone --depth 1 -b {DEFAULT_BRANCH} "
                            f"--separate-git-dir=/root/IsaacSimSensors.git {DEFAULT_REPO_URL} /workspace/IsaacSimSensors.tmp "
                            "&& cp -rf --no-preserve=mode /workspace/IsaacSimSensors.tmp/. /workspace/IsaacSimSensors/ "
                            "&& rm -rf /workspace/IsaacSimSensors.tmp; "
                            "else git --git-dir=/root/IsaacSimSensors.git --work-tree=/workspace/IsaacSimSensors fetch --depth 1 origin "
                            f"{DEFAULT_BRANCH} && git --git-dir=/root/IsaacSimSensors.git --work-tree=/workspace/IsaacSimSensors checkout -f origin/{DEFAULT_BRANCH}; fi "
                            "&& echo GIT_PULL_OK"
                        ),
                    ],
                    "boot_portal": [
                        "sh",
                        "-c",
                        (
                            f"export PORTAL_TOKEN={shlex.quote(token)}; "
                            "nohup sh -c 'set -e; "
                            "if [ ! -x /root/.venv-warp/bin/python ]; then "
                            "python3 -m venv /root/.venv-warp && /root/.venv-warp/bin/pip install -q warp-lang numpy usd-core pillow; fi; "
                            "if [ ! -f /workspace/IsaacSimSensors/tools/multisensor_portal.py ]; then "
                            f"git -c filter.lfs.smudge= -c filter.lfs.required=false clone --depth 1 -b {DEFAULT_BRANCH} "
                            f"--separate-git-dir=/root/IsaacSimSensors.git {DEFAULT_REPO_URL} /workspace/IsaacSimSensors; fi; "
                            "fuser -k 8080/tcp 2>/dev/null || true; sleep 1; "
                            "exec /root/.venv-warp/bin/python /workspace/IsaacSimSensors/tools/multisensor_portal.py' "
                            "> /tmp/portal.log 2>&1 & echo 'Portal bootstrap started in background (PID='$!') — check Portal Log in ~15-40s.'"
                        ),
                    ],
                    "benchmark": [
                        "sh",
                        "-c",
                        "cd /workspace/IsaacSimSensors && /root/.venv-warp/bin/python -m unittest discover -v -s source/extensions/isaacsim.sensors.experimental.spectral_thermal/python/tests -p 'test_warp_perf_benchmark.py'",
                    ],
                }
                if task not in cmd_map:
                    self._send_json({"error": f"unknown task: {task}"}, status=HTTPStatus.BAD_REQUEST)
                    return
                try:
                    code, data = client.request(
                        "POST",
                        f"/pods/{urllib.parse.quote(client.pod_id())}/exec",
                        {"command": cmd_map[task], "timeoutSeconds": 25},
                        timeout=30.0,
                    )
                except RuntimeError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.UNAUTHORIZED)
                    return
                if task == "jupyter_token" and code == 200 and isinstance(data, dict):
                    data["token"] = str(data.get("stdout", "")).strip()
                self._send_json(data, status=code if 200 <= code < 600 else 502)
                return

            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

    return PanelHandler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> None:
    host = "127.0.0.1"
    port = int(os.environ.get("PANEL_PORT", "8787"))
    client = RunpodClient()
    server = ReusableThreadingHTTPServer((host, port), make_handler(client))
    url = f"http://{host}:{port}"
    print(f"Isaac Sim Runpod Control Widget running at {url}", flush=True)
    if os.environ.get("PANEL_NO_BROWSER", "0") != "1":
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
