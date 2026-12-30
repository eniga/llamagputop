#!/usr/bin/env python3
"""Web dashboard for llamagputop.

Serves every metric llamagputop.py collects over HTTP on 0.0.0.0:7778.

This file deliberately adds no rendering logic of its own to llamagputop.py: it
imports it as a module and drives the SAME collection seam the curses TUI uses
(discover_gpus -> feeds -> _LlamaFeed -> _collect), so the web view and the
terminal view are reading one set of numbers, not two implementations of them.

It also honours llamagputop's central contract: a missing reading renders as an
em dash, never as 0. `None` and `0` are different facts here (an idle GPU really
is at 0 %; a card with no power source available is not at 0 W), and the JSON
keeps them distinct so the browser can too.

Usage:  python3 dashboard.py [PORT] [--bind ADDR] [--llama-port N] [--interval S]
No dependencies beyond the Python standard library.
"""

import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import llamagputop as L  # noqa: E402

HTTP_PORT = 7778
BIND = "0.0.0.0"


# ----------------------------------------------------------------- json safety
def san(o):
    """JSON-safe deep copy. Preserves None (it means 'no reading')."""
    if o is None or isinstance(o, (bool, int, str)):
        return o
    if isinstance(o, float):
        # NaN/inf are not valid JSON and would break the whole poll
        return o if o == o and o not in (float("inf"), float("-inf")) else None
    if isinstance(o, dict):
        return {str(k): san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [san(v) for v in o]
    return str(o)


def series(key, limit=120):
    """A HIST deque as a plain list, most recent `limit` points."""
    s = L.HIST.get(key)
    if not s:
        return []
    v = [x for x in list(s) if isinstance(x, (int, float))]
    return san(v[-limit:])


def stats(key):
    """median/stdev over the recent window plus min/avg/max over all history."""
    med, sd = L.median_dev(key)
    lo, avg, hi = L._extremes(key)
    return san({"median": med, "stdev": sd, "min": lo, "avg": avg, "max": hi})


def _temp_state(t):
    if t is None:
        return "none"
    return "crit" if t >= 90 else "warn" if t >= 80 else "ok"


def _util_state(u):
    if u is None:
        return "none"
    return "crit" if u >= 95 else "warn" if u >= 80 else "ok"


def _pct(used, total):
    if used is None or not total:
        return None
    return 100.0 * used / total


# ------------------------------------------------------------------ pcie / bandwidth
def _pcie_band(gts, width):
    """GB/s for a link, using the same encoding-efficiency table the TUI uses, so the
    two surfaces cannot disagree about what a given link is worth."""
    if not gts or not width:
        return None
    eff = L._PCIE_EFF.get(gts, 128 / 130)
    return gts * width * eff / 8


def pcie_for(pci_addr, fw_width=None):
    """Current and maximum PCIe link for one card, plus the chain's narrowest hop.

    Read from sysfs rather than from nvidia-smi so it works for every vendor, and
    reported as current AND max because the two differ for two quite different
    reasons: a link drops to 2.5 GT/s x8 when the card is idle (power management,
    it comes back under load), while a max width below the card's own x16 is
    physical — a bifurcated slot — and will not.

    Both come from the chain's root port, the same link the terminal view reports. The
    card's own node used to be read here instead, and on an R9700 that node describes the
    hop to the switch on the card itself: 32 GT/s x16 while the slot ran x8, and a different
    answer from the terminal view on the same screen.
    """
    if not pci_addr:
        return {}
    path = f"/sys/bus/pci/devices/{pci_addr}"
    if not os.path.exists(path):
        return {}
    chain = L.pcie_chain(path)
    out = {}
    if chain:
        if fw_width and fw_width < chain["width"]:
            chain["fw_width"] = fw_width
            out["pcie_fw_width"] = fw_width
        out["pcie_gts"], out["pcie_width"] = chain["gts"], chain["width"]
        out["pcie_gbs"] = chain["gbs"]
        out["pcie_max_gts"], out["pcie_max_width"] = chain["max_gts"], chain["max_width"]
        out["pcie_max_gbs"] = chain["max_gbs"]
        out["pcie_virtual"] = chain["virtual"]
        out["pcie_bottleneck"] = chain.get("bottleneck")
        out["pcie_narrow_gbs"] = chain.get("narrow_gbs")
        out["pcie_text"] = L.pcie_text(chain)
    return out


class PcieFeed(threading.Thread):
    """Live PCIe throughput, read from whichever vendor tool matches the hardware.

    The vendor is detected from the PCI vendor id of the discovered DRM cards, so
    an AMD box asks for amd-smi and never for nvidia-smi, and vice versa. Each
    vendor maps to its own command, the one that actually owns its counters:

        NVIDIA -> `nvidia-smi dmon -s t`      (rx/tx in MB/s)
        AMD    -> `amd-smi metric --pcie`     (current_bandwidth_received/sent)
        Intel  -> `intel_gpu_top`

    Indices are mapped to PCI addresses once at startup, because each tool numbers
    cards in its own order while the rest of this program enumerates DRM cards.

    Two different absences stay distinct, as everywhere else in the project. A
    missing binary earns "needs <tool>"; a present binary whose driver does not
    publish the counter (AMD RDNA and Intel publish PCIe link speed/width but no
    per-second rx/tx, so amd-smi answers N/A) earns an honest driver wording, never
    a fake zero.
    """

    def __init__(self):
        super().__init__(daemon=True)
        self.by_addr = {}          # "0000:01:00.0" -> (rx_MBs, tx_MBs)
        self.stop = False
        self.available = None
        self.reason = None
        self.vendor = None

    @staticmethod
    def _present_vendors():
        """Vendor names for every DRM card with a readable PCI vendor id."""
        out = set()
        for card in glob.glob("/sys/class/drm/card[0-9]*"):
            if "-" in os.path.basename(card):
                continue
            v = L.read(f"{card}/device/vendor")
            if v in L._VENDOR:
                out.add(L._VENDOR[v])
        return out

    @staticmethod
    def _num(v):
        """Parse a reading that may be a number, ``"N/A"``, or ``None``."""
        if v is None or isinstance(v, bool):
            return None
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, str) and v.strip().upper() == "N/A":
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    # -- NVIDIA ------------------------------------------------------------
    def _nvidia_index_map(self, exe):
        """nvidia-smi index -> normalised pci address."""
        out = {}
        try:
            r = subprocess.run([exe, "--query-gpu=index,pci.bus_id",
                                "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=10)
            for line in r.stdout.splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) == 2:
                    # nvidia-smi prints 00000000:01:00.0, sysfs 0000:01:00.0
                    out[parts[0]] = parts[1].lower()[-12:]
        except Exception:
            pass
        return out

    def _nvidia_run(self, exe):
        while not self.stop:
            idx = self._nvidia_index_map(exe)
            proc = None
            try:
                proc = subprocess.Popen([exe, "dmon", "-s", "t"],
                                        stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True)
                self.available = True
                for line in proc.stdout:
                    if self.stop:
                        break
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    f = line.split()
                    if len(f) < 3:
                        continue
                    addr = idx.get(f[0])
                    if not addr:
                        continue
                    try:
                        # dmon prints "-" for a counter this card does not report;
                        # that is missing, not zero, so it is skipped rather than
                        # written as 0 MB/s
                        self.by_addr[addr] = (float(f[1]), float(f[2]))
                    except ValueError:
                        continue
            except Exception as e:
                self.available = False
                self.reason = f"{type(e).__name__}"
            finally:
                if proc:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            if not self.stop:
                time.sleep(3)

    # -- AMD ---------------------------------------------------------------
    def _amd_index_map(self, exe):
        """amd-smi gpu index -> normalised pci address."""
        out = {}
        try:
            r = subprocess.run([exe, "list", "--json"],
                               capture_output=True, text=True, timeout=10)
            for g in json.loads(r.stdout):
                bdf = g.get("bdf")
                if bdf:
                    out[str(g.get("gpu"))] = bdf.lower()[-12:]
        except Exception:
            pass
        return out

    def _amd_run(self, exe):
        while not self.stop:
            idx = self._amd_index_map(exe)
            got = 0
            try:
                r = subprocess.run([exe, "metric", "--pcie", "--json"],
                                   capture_output=True, text=True, timeout=15)
                self.available = True
                for g in json.loads(r.stdout).get("gpu_data", []):
                    pcie = g.get("pcie", {})
                    rx = self._num(pcie.get("current_bandwidth_received"))
                    tx = self._num(pcie.get("current_bandwidth_sent"))
                    addr = idx.get(str(g.get("gpu")))
                    if addr and rx is not None and tx is not None:
                        self.by_addr[addr] = (rx, tx)
                        got += 1
                if got:
                    self.reason = None
                else:
                    self.reason = "PCIe throughput not exposed by this driver"
            except Exception as e:
                self.available = False
                self.reason = f"{type(e).__name__}"
            if self.stop:
                break
            time.sleep(2)

    # -- Intel -------------------------------------------------------------
    def _intel_run(self, exe):
        # intel_gpu_top reports engine load, frequency and power; i915/xe publish
        # PCIe link speed/width (already shown from sysfs) but no per-second rx/tx
        # counter. There is nothing to stream, so this stays honest rather than
        # inventing a number. The presence of intel_gpu_top is still checked so the
        # reason distinguishes "tool missing" from "driver does not expose it".
        self.available = False
        self.reason = "PCIe throughput not exposed by the Intel driver"

    def run(self):
        vendors = self._present_vendors()
        if "NVIDIA" in vendors:
            self.vendor = "NVIDIA"
            exe = shutil.which("nvidia-smi")
            if not exe:
                self.available = False
                self.reason = "needs nvidia-smi"
                return
            self._nvidia_run(exe)
        elif "AMD" in vendors:
            self.vendor = "AMD"
            exe = shutil.which("amd-smi")
            if not exe:
                self.available = False
                self.reason = "needs amd-smi"
                return
            self._amd_run(exe)
        elif "Intel" in vendors:
            self.vendor = "Intel"
            exe = shutil.which("intel_gpu_top")
            if not exe:
                self.available = False
                self.reason = "needs intel_gpu_top"
                return
            self._intel_run(exe)
        else:
            self.available = False
            self.reason = "no supported GPU"

    def get(self, pci_addr):
        if not pci_addr:
            return None
        return self.by_addr.get(pci_addr.lower()[-12:])


PCIE = PcieFeed()


# ------------------------------------------------------------------- snapshot
def build_snapshot(gpus_data, cpu, mem, llamas, cfgs, procs, interval, started):
    total_w, notes = L.system_power(gpus_data, cpu)
    sess = L._session
    sess_s = (sess["t"] - sess["start"]) if (sess.get("t") and sess.get("start")) else 0.0

    gpus = []
    for i, s in enumerate(gpus_data):
        g = san(dict(s))
        g["index"] = i
        g["vram_pct"] = _pct(s.get("vram_used"), s.get("vram_total"))
        g["vram_free"] = (s["vram_total"] - s["vram_used"]) if (
            s.get("vram_total") is not None and s.get("vram_used") is not None) else None
        g["power_pct"] = _pct(s.get("power"), s.get("power_cap"))
        g["temp_state"] = _temp_state(s.get("temp_main"))
        g["util_state"] = _util_state(s.get("util"))
        g.update(pcie_for(s.get("pci_addr"), s.get("pcie_fw_width")))
        tr = PCIE.get(s.get("pci_addr"))
        g["pcie_rx_mbs"] = tr[0] if tr else None
        g["pcie_tx_mbs"] = tr[1] if tr else None
        g["pcie_traffic_reason"] = None if tr else (PCIE.reason or "waiting for PCIe sampler")
        # Peak VRAM bandwidth is deliberately absent: it needs the memory bus width,
        # which no driver on this box exposes (not in nvidia-smi -q, not a query
        # field, not in sysfs). Inventing it from a lookup table of product names
        # would be exactly the fake number this project refuses to print, so the
        # memory side reports its clock and its controller utilisation instead.
        g["mem_clock_mhz"] = s.get("mclk")
        g["util_series"] = series(f"gpu{i}_util")
        g["vram_series"] = series(f"gpu{i}_vram")
        g["util_stats"] = stats(f"gpu{i}_util")
        gpus.append(g)

    c = san(dict(cpu))
    c["util_state"] = _util_state(cpu.get("util"))
    c["temp_state"] = _temp_state(cpu.get("temp"))
    c["util_series"] = series("cpu_util")

    m = san(dict(mem))
    if mem.get("total") is not None and mem.get("free") is not None:
        m["used"] = mem["total"] - mem["free"]
        m["used_pct"] = _pct(m["used"], mem["total"])
    else:
        m["used"] = m["used_pct"] = None
    m["swap_pct"] = _pct(mem.get("swap_used"), mem.get("swap_total"))
    m["free_series"] = series("ram_series")

    srv = []
    for d in llamas:
        port = d["port"]
        e = san(dict(d))
        e["ctx_text"] = L._ctx_text(d)
        e["why_pp"] = L._why(d, "pp")
        e["why_tg"] = L._why(d, "tg")
        e["kv_pct"] = (d["kv"] * 100) if d.get("kv") is not None else None
        e["spec_pct"] = (d["spec"] * 100) if d.get("spec") is not None else None
        e["tg_series"] = series(f"tg_series@{port}")
        e["pp_series"] = series(f"pp_series@{port}")
        e["kv_series"] = series(f"kv_series@{port}")
        e["tg_stats"] = stats(f"tg_gen@{port}")
        e["pp_stats"] = stats(f"pp_gen@{port}")
        e["config"] = san(cfgs.get(port))
        srv.append(e)

    ps = []
    for p in procs:
        q = san(dict(p))
        gtt = p.get("gtt")
        if gtt:
            vf = None
            for s in gpus_data:
                if s.get("vram_total") is not None and s.get("vram_used") is not None:
                    vf = s["vram_total"] - s["vram_used"]
                    break
            st = L._gtt_status(gtt, vf)
            q["gtt_note"] = st[0] if st else None
        else:
            q["gtt_note"] = None
        ps.append(q)

    return {
        "ready": True,
        "ts": time.time(),
        "time": time.strftime("%H:%M:%S"),
        "host": socket.gethostname(),
        "interval": interval,
        "uptime_s": time.time() - started,
        "power": {
            "total_w": san(total_w),
            "notes": san(notes),
            "session_energy_j": san(sess.get("energy_j")),
            "session_wh": san((sess.get("energy_j") or 0) / 3600.0),
            "session_s": san(sess_s),
            "series": series("power_series"),
        },
        "gpus": gpus,
        "cpu": c,
        "mem": m,
        "disks": san(L._disk.get("last")),
        "llamas": srv,
        "endpoints": [san(L.endpoint_row(d)) for d in llamas],
        "procs": ps,
        "error": None,
    }


# ------------------------------------------------------------------ collector
class Collector(threading.Thread):
    def __init__(self, llama_port=None, interval=1.0):
        super().__init__(daemon=True)
        self.llama_port = llama_port
        self.interval = interval
        self.lock = threading.Lock()
        self.snapshot = {"ready": False, "error": None,
                         "message": "starting hardware discovery"}
        self.started = time.time()

    def latest(self):
        with self.lock:
            return self.snapshot

    def run(self):
        try:
            gpus, feeds = L.discover_gpus()
            for f in feeds.values():
                f.start()
            lfeed = L._LlamaFeed(self.llama_port)
            lfeed.start()
            # prime the derivatives exactly as the TUI and --once paths do: the first
            # CPU sample has no previous jiffies to difference against, and _collect's
            # trend records need one tick of history before they mean anything.
            L.cpu_sample()
            time.sleep(1.0)
            L._collect(gpus, self.llama_port, lfeed)
        except Exception as e:
            with self.lock:
                self.snapshot = {"ready": False, "error": f"{type(e).__name__}: {e}"}
            return
        while True:
            t0 = time.monotonic()
            try:
                data = L._collect(gpus, self.llama_port, lfeed)
                snap = build_snapshot(*data, interval=self.interval,
                                      started=self.started)
                with self.lock:
                    self.snapshot = snap
            except Exception as e:
                with self.lock:
                    prev = dict(self.snapshot)
                    prev["error"] = f"{type(e).__name__}: {e}"
                    self.snapshot = prev
            time.sleep(max(0.05, self.interval - (time.monotonic() - t0)))


COLLECTOR = None


# ----------------------------------------------------------------------- http
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "llamagputop-dashboard"

    def log_message(self, fmt, *args):
        pass  # journal gets the collector's errors; access logs are noise here

    def _send(self, code, body, ctype, cache="no-store"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path == "/":
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif path == "/api/metrics":
            snap = COLLECTOR.latest()
            self._send(200, json.dumps(snap, allow_nan=False),
                       "application/json; charset=utf-8")
        elif path == "/favicon.svg":
            self._send(200, FAVICON, "image/svg+xml", cache="public, max-age=86400")
        elif path == "/favicon.ico":
            # browsers ask for this unprompted; answer 204 rather than leaving a 404
            # in the log for a file that is deliberately served as SVG instead
            self._send(204, b"", "image/svg+xml", cache="public, max-age=86400")
        elif path == "/healthz":
            ok = bool(COLLECTOR.latest().get("ready"))
            self._send(200 if ok else 503,
                       json.dumps({"ready": ok}), "application/json")
        else:
            self._send(404, json.dumps({"error": "not found"}), "application/json")


# A GPU-utilisation bar meter on the dashboard's own dark ground. Four bars rather
# than a glyph or wordmark because a favicon is read at 16 px, where lettering turns
# to mush and bars stay legible; the colours are the three the dashboard already uses
# for ok / busy / hot, so the tab matches the page it opens.
FAVICON = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect width="64" height="64" rx="14" fill="#0e1116"/>
  <rect x="10" y="34" width="9" height="18" rx="3.5" fill="#3fb950"/>
  <rect x="22" y="24" width="9" height="28" rx="3.5" fill="#3fb950"/>
  <rect x="34" y="13" width="9" height="39" rx="3.5" fill="#39c5cf"/>
  <rect x="46" y="28" width="9" height="24" rx="3.5" fill="#d29922"/>
</svg>"""

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>llamagputop</title>
<script>
// Theme before first paint, so a light-mode reader never sees a dark flash: the saved
// choice, else the system's. The toggle in the header changes and saves it.
(function(){
  var t = null;
  try { t = localStorage.getItem('llamagputop.theme'); } catch (e) {}
  if (t !== 'light' && t !== 'dark')
    t = window.matchMedia && matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
  document.documentElement.dataset.theme = t;
})();
</script>
<link rel="icon" type="image/svg+xml" href="favicon.svg">
<link rel="apple-touch-icon" href="favicon.svg">
<style>
:root{
  --bg:#0e1116; --panel:#161b22; --panel2:#1c232d; --line:#2a3340;
  --fg:#e6edf3; --dim:#8b949e; --ok:#3fb950; --warn:#d29922; --crit:#f85149;
  --accent:#58a6ff; --ser:#39c5cf; --hdr:rgba(14,17,22,.92);
  color-scheme:dark;
}
:root[data-theme="light"]{
  --bg:#f6f8fa; --panel:#ffffff; --panel2:#eef1f4; --line:#d0d7de;
  --fg:#1f2328; --dim:#59636e; --ok:#1a7f37; --warn:#9a6700; --crit:#cf222e;
  --accent:#0969da; --ser:#1b7c83; --hdr:rgba(246,248,250,.92);
  color-scheme:light;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
  font:13px/1.45 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.num,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  font-variant-numeric:tabular-nums}
header{position:sticky;top:0;z-index:5;background:var(--hdr);
  backdrop-filter:blur(8px);border-bottom:1px solid var(--line);
  padding:10px 16px;display:flex;gap:18px;align-items:baseline;flex-wrap:wrap}
header h1{margin:0;font-size:15px;font-weight:650;letter-spacing:.2px}
header .host{color:var(--accent)}
.stat{color:var(--dim);font-size:12px}
.stat b{color:var(--fg);font-weight:600}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:5px}
.dot.up{background:var(--ok);box-shadow:0 0 6px var(--ok)}
.dot.down{background:var(--crit);box-shadow:0 0 6px var(--crit)}
main{padding:16px;max-width:1600px;margin:0 auto}
h2{font-size:12px;text-transform:uppercase;letter-spacing:.9px;color:var(--dim);
  margin:22px 0 10px;font-weight:600}
h2:first-child{margin-top:0}
.grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(330px,1fr))}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:13px 14px}
.card h3{margin:0 0 3px;font-size:13.5px;font-weight:650}
.card .sub{color:var(--dim);font-size:11.5px;margin-bottom:10px}
.row{display:flex;justify-content:space-between;gap:10px;padding:2.5px 0}
.row span:first-child{color:var(--dim)}
.row span:last-child{text-align:right}
.bar{height:7px;background:var(--panel2);border-radius:4px;overflow:hidden;margin:4px 0 2px}
.bar>i{display:block;height:100%;background:var(--ok);transition:width .35s ease}
.bar>i.warn{background:var(--warn)} .bar>i.crit{background:var(--crit)}
.bar>i.none{background:var(--line)}
.tbar{position:relative;height:5px;border-radius:3px;overflow:hidden;margin:4px 0 2px}
.tbar::before,.tbar>i{content:"";position:absolute;inset:0;background:var(--g)}
.tbar::before{opacity:.18}
.tbar>i{transition:clip-path .35s ease}
.chips{display:flex;flex-wrap:wrap;gap:4px;margin-top:6px}
.chip{border:1px solid var(--line);background:var(--panel2);border-radius:6px;
  padding:1px 7px;font-size:11px;color:var(--dim)}
.chip b{font-weight:600}
.lbl{display:flex;justify-content:space-between;font-size:11.5px;color:var(--dim);margin-top:7px}
.lbl b{color:var(--fg);font-weight:600}
.ok{color:var(--ok)} .warn{color:var(--warn)} .crit{color:var(--crit)}
.dim{color:var(--dim)} .acc{color:var(--accent)}
.pill{display:inline-block;padding:1px 7px;border-radius:20px;font-size:11px;
  border:1px solid var(--line);background:var(--panel2);color:var(--dim)}
.pill.on{color:var(--ok);border-color:rgba(63,185,80,.4)}
.pill.off{color:var(--crit);border-color:rgba(248,81,73,.4)}
.pill.busy{color:var(--ser);border-color:rgba(57,197,207,.4)}
.big{font-size:22px;font-weight:650;margin-top:10px;line-height:1.1}
.big span{font-size:12px;font-weight:400;color:var(--dim)}
.live{color:var(--ok);border:1px solid rgba(63,185,80,.4);border-radius:20px;padding:0 6px;font-size:10.5px}
svg.spark{display:block;width:100%;height:34px;margin-top:8px}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--dim);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.5px}
.wrap{overflow-x:auto}
details{margin-top:10px;border-top:1px solid var(--line);padding-top:8px}
summary{cursor:pointer;color:var(--dim);font-size:11.5px;user-select:none}
summary:hover{color:var(--fg)}
.kv{display:grid;grid-template-columns:auto 1fr;gap:1px 12px;margin-top:8px;font-size:11.5px}
.kv div:nth-child(odd){color:var(--dim)}
.kv div:nth-child(even){text-align:right;word-break:break-all}
.cfg{margin-top:6px}
.cfg .g{color:var(--accent);font-size:11px;margin:7px 0 2px;text-transform:uppercase;letter-spacing:.5px}
pre{background:var(--panel2);border:1px solid var(--line);border-radius:8px;
  padding:11px;overflow:auto;max-height:460px;font-size:11.5px}
.banner{background:rgba(248,81,73,.12);border:1px solid rgba(248,81,73,.4);
  color:var(--crit);padding:9px 12px;border-radius:8px;margin-bottom:14px;font-size:12.5px}
.empty{color:var(--dim);font-style:italic;padding:8px 0}
.seg{display:inline-flex;margin-left:auto;align-self:center;border:1px solid var(--line);
  border-radius:7px;overflow:hidden}
.seg button{background:transparent;color:var(--dim);border:0;padding:4px 12px;
  font:inherit;font-size:12px;cursor:pointer}
.seg button+button{border-left:1px solid var(--line)}
.seg button:hover{color:var(--fg)}
.seg button[aria-pressed="true"]{background:var(--panel2);color:var(--fg)}
.seg button:focus-visible,.tbtn:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
.tbtn{align-self:center;background:transparent;color:var(--dim);border:1px solid var(--line);
  border-radius:7px;padding:3px 9px;font:inherit;font-size:12px;cursor:pointer}
.tbtn:hover{color:var(--fg)}
body.basic .adv{display:none!important}
.kpis{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));margin-bottom:4px}
.kpi{background:var(--panel);border:1px solid var(--line);border-top:2px solid var(--c,var(--accent));
  border-radius:8px;padding:8px 12px;min-width:0}
.kpi .k{font-size:10.5px;text-transform:uppercase;letter-spacing:.7px;color:var(--dim)}
.kpi .v{font-size:24px;font-weight:650;line-height:1.2;margin-top:2px}
.kpi .v span{font-size:11.5px;font-weight:400;color:var(--dim);margin-left:4px}
.kpi .s{font-size:11px;color:var(--dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ep td{vertical-align:middle;padding:8px 10px}
.ep th.r,.ep td.r{text-align:right}
.ep .v{font-weight:650;font-size:13px}
.ep .s{font-size:11px;color:var(--dim)}
.ep .hp{display:inline-block;padding:1px 7px;border-radius:5px;font-size:11px;margin-right:8px;
  border:1px solid currentColor;background:color-mix(in oklab,currentColor 12%,transparent)}
.ep .hp::before{content:"● ";font-size:9px}
.ep .meter{display:inline-block;width:64px;height:6px;border-radius:3px;background:var(--panel2);
  position:relative;vertical-align:middle;margin-right:8px;overflow:hidden}
.ep .meter>i{position:absolute;inset:0 auto 0 0;background:var(--c,var(--ok))}
.ep .meter>b{position:absolute;top:-1px;bottom:-1px;width:2px;background:var(--fg)}
</style></head><body class="basic">
<header>
  <h1>llamagputop <span class="host" id="host">…</span></h1>
  <span class="stat"><span class="dot down" id="dot"></span><span id="conn">connecting</span></span>
  <span class="stat">CPU <b class="num" id="cpuu">—</b></span>
  <span class="stat">RAM <b class="num" id="ramu">—</b></span>
  <span class="stat">power <b class="num" id="pwr">—</b></span>
  <span class="stat">session <b class="num" id="wh">—</b></span>
  <span class="stat adv">uptime <b class="num" id="up">—</b></span>
  <span class="stat">updated <b class="num" id="clock">—</b></span>
  <div class="seg" id="view" role="group" aria-label="detail level">
    <button type="button" data-v="basic" aria-pressed="true">Basic</button>
    <button type="button" data-v="advanced" aria-pressed="false">Advanced</button>
  </div>
  <button type="button" class="tbtn" id="theme"></button>
</header>
<main>
  <div id="err"></div>
  <div id="body"><div class="empty">Waiting for the first sample…</div></div>
</main>
<script>
const $ = id => document.getElementById(id);
const E = s => String(s).replace(/[&<>"']/g, c =>
  ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

// llamagputop's contract: a missing reading is an em dash, never a zero.
const n = (v, d = 0) => (v === null || v === undefined) ? '—' : Number(v).toFixed(d);
const pc = v => v === null || v === undefined ? '—' : Number(v).toFixed(0) + '%';

function dur(s){
  if (s === null || s === undefined) return '—';
  s = Math.floor(s);
  const d = Math.floor(s/86400), h = Math.floor(s%86400/3600),
        m = Math.floor(s%3600/60), x = s%60;
  if (d) return `${d}d ${h}h`;
  if (h) return `${h}h ${m}m`;
  if (m) return `${m}m ${x}s`;
  return `${x}s`;
}
function bar(pct, state){
  const w = (pct === null || pct === undefined) ? 0 : Math.max(0, Math.min(100, pct));
  const cls = (pct === null || pct === undefined) ? 'none' : (state || '');
  return `<div class="bar"><i class="${cls}" style="width:${w}%"></i></div>`;
}
function spark(arr, color, maxOverride){
  if (!arr || arr.length < 2) return '';
  const max = maxOverride !== undefined && maxOverride !== null
    ? maxOverride : Math.max(...arr, 1e-9);
  const min = Math.min(...arr, 0);
  const rng = (max - min) || 1;
  const W = 100, H = 30;
  const pts = arr.map((v, i) => {
    const x = arr.length === 1 ? 0 : (i / (arr.length - 1)) * W;
    const y = H - ((v - min) / rng) * H;
    return `${x.toFixed(2)},${y.toFixed(2)}`;
  }).join(' ');
  return `<svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
    <polyline points="${pts}" fill="none" stroke="${color}" stroke-width="1.4"
      vector-effect="non-scaling-stroke"/></svg>`;
}
// Temperatures fade green -> amber -> red on one scale per sensor: green up to 30 °C below
// its red point, amber 10 °C below it, red from it. The red point is 90 °C, or 5 °C under
// the critical limit the driver declares when that is lower (drives); the terminal view
// uses the same scale. A GPU sensor's limit arrives as [crit, emergency].
function tempScale(crit){
  if (Array.isArray(crit)) crit = crit[0];
  const hi = crit ? Math.min(90, crit - 5) : 90;
  return [hi - 30, hi - 10, hi];
}
function tempColor(t, crit){
  if (t === null || t === undefined) return 'var(--dim)';
  const [lo, mid, hi] = tempScale(crit);
  if (t <= lo) return 'var(--ok)';
  if (t >= hi) return 'var(--crit)';
  const [a, b, p] = t < mid ? ['var(--ok)', 'var(--warn)', (t - lo) / (mid - lo)]
                            : ['var(--warn)', 'var(--crit)', (t - mid) / (hi - mid)];
  return `color-mix(in oklab, ${b} ${Math.round(p * 100)}%, ${a})`;
}
function T(t, crit, unit = ' °C'){
  return `<span style="color:${tempColor(t, crit)}">${n(t)}${t === null || t === undefined ? '' : unit}</span>`;
}
// the scale itself, 20 °C to 10 °C past red, revealed up to the reading
function tbar(t, crit){
  if (t === null || t === undefined) return '';
  const [lo, mid, hi] = tempScale(crit), bot = 20, top = hi + 10;
  const at = v => Math.max(0, Math.min(100, 100 * (v - bot) / (top - bot)));
  const g = `linear-gradient(90deg,var(--ok) ${at(lo)}%,var(--warn) ${at(mid)}%,var(--crit) ${at(hi)}%)`;
  return `<div class="tbar" style="--g:${g}"><i style="clip-path:inset(0 ${(100 - at(t)).toFixed(1)}% 0 0)"></i></div>`;
}
function tchips(temps, crits){
  const e = Object.entries(temps || {}).filter(([, v]) => v !== null && v !== undefined);
  return e.length ? `<div class="chips">${e.map(([k, v]) =>
    `<span class="chip">${E(k)} <b>${T(v, (crits || {})[k], '°')}</b></span>`).join('')}</div>` : '';
}
function row(k, v, cls){
  return `<div class="row${cls ? ' ' + cls : ''}"><span>${E(k)}</span><span class="num">${v}</span></div>`;
}
// Basic/Advanced: anything wrapped by A() (or a row passed 'adv') is detail that only the
// Advanced view shows. Hiding is CSS, so flipping the toggle repaints nothing.
const A = h => h ? `<div class="adv">${h}</div>` : '';

// Every field not already shown above, so nothing llamagputop collects is hidden —
// including keys added to the tool after this dashboard was written.
function rest(obj, shown){
  const keys = Object.keys(obj).filter(k =>
    !shown.includes(k) && !k.endsWith('_series') && !k.endsWith('_stats') &&
    k !== 'config' && typeof obj[k] !== 'object');
  if (!keys.length) return '';
  return `<details data-k="fields"><summary>all fields (${keys.length})</summary><div class="kv">` +
    keys.map(k => `<div>${E(k)}</div><div class="num">${
      obj[k] === null || obj[k] === undefined ? '—' : E(obj[k])}</div>`).join('') +
    `</div></details>`;
}

const GPU_SHOWN = ['index','vendor','name','pci_addr','util','vram_used','vram_total',
  'vram_pct','vram_free','temp_main','temp_main_label','power','power_cap','power_pct','sclk','mclk',
  'mem_util','util_state','temp_state','mem_clock_mhz',
  'pcie_gts','pcie_width','pcie_gbs','pcie_max_gts','pcie_max_width','pcie_max_gbs',
  'pcie_bottleneck','pcie_narrow_gbs','pcie_text','pcie_rx_mbs','pcie_tx_mbs',
  'pcie_traffic_reason','pcie_virtual','pcie_fw_width'];

function link(gts, w, gbs){
  if (gts === null || gts === undefined || !w) return '<span class="dim">—</span>';
  return `${n(gts,1)} GT/s <span class="dim">x</span>${w} · <b>${n(gbs,1)} GB/s</b>`;
}

function gpuLive(g){
  const crits = g.temp_crit || {}, tcrit = crits[g.temp_main_label];
  // traffic against what the link is currently worth, in the same unit
  const tot = (g.pcie_rx_mbs || 0) + (g.pcie_tx_mbs || 0);
  const cap = g.pcie_gbs ? g.pcie_gbs * 1000 : null;
  const trafficPct = cap ? 100 * tot / cap : null;
  const traffic = g.pcie_rx_mbs === null || g.pcie_rx_mbs === undefined
    ? `<span class="dim">— ${E(g.pcie_traffic_reason || 'unavailable')}</span>`
    : `rx <b>${n(g.pcie_rx_mbs)}</b> · tx <b>${n(g.pcie_tx_mbs)}</b> MB/s`;
  // a link that is downtrained while idle is normal and comes back under load; a
  // max width below the card's own is physical and does not
  // an emulated root port's widths are QEMU's choice (x16 of x32), not a narrowed slot
  const narrowed = !g.pcie_virtual && g.pcie_width && g.pcie_max_width
    && g.pcie_width < g.pcie_max_width;
  const virt = g.pcie_virtual ? ' <span class="dim">· virtual root port</span>' : '';
  return `
    <h3>GPU${g.index} · ${E(g.name || g.vendor || 'GPU')}</h3>
    <div class="sub adv">${E(g.vendor || '')} ${g.pci_addr ? '· ' + E(g.pci_addr) : ''}</div>
    <div class="lbl"><span>utilisation</span><b class="${g.util_state}">${pc(g.util)}</b></div>
    ${bar(g.util, g.util_state)}
    <div class="lbl"><span>VRAM</span><b>${n(g.vram_used)} / ${n(g.vram_total)} MiB · ${pc(g.vram_pct)}</b></div>
    ${bar(g.vram_pct, g.vram_pct >= 95 ? 'crit' : g.vram_pct >= 85 ? 'warn' : '')}
    <div class="lbl"><span>power</span><b>${n(g.power,1)} / ${n(g.power_cap)} W</b></div>
    ${bar(g.power_pct, g.power_pct >= 95 ? 'warn' : '')}
    <div class="lbl"><span>${g.temp_main_label ? `temperature (${E(g.temp_main_label)})` : 'temperature'}</span><b>${
      T(g.temp_main, tcrit)}</b></div>
    ${tbar(g.temp_main, tcrit)}
    ${tchips(g.temp, crits)}
    <div style="margin-top:9px">
      ${row('core clock', n(g.sclk) + ' MHz', 'adv')}
      ${row('VRAM free', n(g.vram_free) + ' MiB', 'adv')}
    </div>
    <div class="adv">
    <div class="lbl"><span>bandwidth</span><b></b></div>
    <div>
      ${row('PCIe now', link(g.pcie_gts, g.pcie_width, g.pcie_gbs) + virt)}
      ${row('PCIe max', link(g.pcie_max_gts, g.pcie_max_width, g.pcie_max_gbs) + virt)}
      ${g.pcie_fw_width ? row('card link',
          `<span class="warn">x${g.pcie_fw_width}</span> <span class="dim">· width the card's firmware reports</span>`) : ''}
      ${narrowed ? row('link width',
          `<span class="warn">running x${g.pcie_width} of x${g.pcie_max_width}</span>`) : ''}
      ${g.pcie_bottleneck
        ? row('PCIe chain', `<span class="warn">narrowest hop ${n(g.pcie_narrow_gbs,1)} GB/s</span>`) : ''}
      ${row('PCIe traffic', traffic)}
      ${trafficPct !== null ? bar(trafficPct, trafficPct >= 80 ? 'warn' : '') : ''}
      ${row('memory clock', n(g.mem_clock_mhz) + ' MHz')}
      ${row('memory controller', pc(g.mem_util))}
      ${row('VRAM peak', '<span class="dim">— bus width not exposed by the driver</span>')}
    </div>
    </div>
    ${spark(g.util_series, 'var(--ok)', 100)}
    <div class="lbl adv"><span>utilisation, recent</span><b>${
      g.util_stats ? `min ${n(g.util_stats.min)} · avg ${n(g.util_stats.avg)} · max ${n(g.util_stats.max)}` : '—'}</b></div>`;
}
function gpuExtra(g){ return rest(g, GPU_SHOWN); }

const CPU_SHOWN = ['name','ncpu','util','freq','temp','power','rapl_present',
  'loadavg','util_state','temp_state'];
function cpuLive(c){
  const load = Array.isArray(c.load) ? c.load.join('  ') : (c.loadavg ?? '—');
  return `
    <h3>CPU</h3><div class="sub">${E(c.name || '')} · ${n(c.ncpu)} threads</div>
    <div class="lbl"><span>utilisation</span><b class="${c.util_state}">${pc(c.util)}</b></div>
    ${bar(c.util, c.util_state)}
    <div class="lbl"><span>temperature</span><b>${T(c.temp)}</b></div>
    ${tbar(c.temp)}
    ${A(tchips(c.temps))}
    ${row('load average', `<span class="mono">${E(load)}</span>`, 'adv')}
    ${row('frequency', n(c.freq) + ' MHz', 'adv')}
    ${row('package power', c.power === null
        ? '<span class="dim">— RAPL not readable</span>' : n(c.power,1) + ' W', 'adv')}
    ${A(spark(c.util_series, 'var(--accent)', 100))}`;
}
function cpuExtra(c){ return rest(c, CPU_SHOWN); }

const MEM_SHOWN = ['total','free','used','used_pct','cached','buffers','committed',
  'dirty','shmem','swap_used','swap_total','swap_pct'];
function memLive(m){
  return `
    <h3>Memory</h3><div class="sub">${n(m.total)} MiB total</div>
    <div class="lbl"><span>used</span><b>${n(m.used)} / ${n(m.total)} MiB · ${pc(m.used_pct)}</b></div>
    ${bar(m.used_pct, m.used_pct >= 92 ? 'crit' : m.used_pct >= 80 ? 'warn' : '')}
    <div class="adv">
    <div class="lbl"><span>swap</span><b>${n(m.swap_used)} / ${n(m.swap_total)} MiB</b></div>
    ${bar(m.swap_pct, m.swap_pct >= 50 ? 'warn' : '')}
    ${row('free', n(m.free) + ' MiB')}
    ${row('cached', n(m.cached) + ' MiB')}
    ${row('buffers', n(m.buffers) + ' MiB')}
    ${row('committed', n(m.committed) + ' MiB')}
    ${row('dirty', n(m.dirty) + ' MiB')}
    ${row('shmem', n(m.shmem) + ' MiB')}
    ${spark(m.free_series, 'var(--ser)')}
    <div class="lbl"><span>free MiB, recent</span><b></b></div>
    </div>`;
}
function memExtra(m){ return rest(m, MEM_SHOWN); }

// Disks: a line per physical drive (I/O over the last interval, busy, temperature), then a
// space bar per real filesystem with the drive it lives on. No rate before the second tick.
function diskLive(dk){
  if (!dk || !((dk.disks || []).length || (dk.fs || []).length))
    return `<h3>Disks</h3><div class="sub">no block devices readable</div>`;
  const gib = b => b == null ? '—' : (b / 1073741824).toFixed(b >= 10 * 1073741824 ? 0 : 1);
  const drives = (dk.disks || []).map(d => {
    const rate = d.read_mbs == null ? '<span class="dim">rates from the next tick</span>'
      : `r <b>${n(d.read_mbs, 1)}</b> · w <b>${n(d.write_mbs, 1)}</b> MB/s · ${n((d.read_iops || 0) + (d.write_iops || 0))} IOPS`;
    return `<div class="lbl"><span>${E(d.model)} <span class="dim">${gib(d.size)} GiB · ${E(d.name)}</span></span><b>${
        d.temp == null ? '' : T(d.temp, d.temp_crit || 85, '°C')}</b></div>
      ${row('I/O', rate)}
      ${d.busy == null ? '' : `<div class="lbl"><span>busy</span><b>${pc(d.busy)}</b></div>${bar(d.busy, d.busy >= 80 ? 'warn' : '')}`}`;
  }).join('');
  const fss = (dk.fs || []).map(f => `
      <div class="lbl"><span class="mono">${E(f.mount)}</span><b>${gib(f.used)} / ${gib(f.total)} GiB · ${pc(f.used_pct)}</b></div>
      ${bar(f.used_pct, f.used_pct >= 95 ? 'crit' : f.used_pct >= 85 ? 'warn' : '')}
      <div class="sub">${f.network ? 'network · ' + E(f.source) : E(f.on || f.source)} · ${E(f.fstype)}</div>`).join('');
  return `<h3>Disks</h3><div class="sub">${(dk.disks || []).length} drives · ${(dk.fs || []).length} filesystems</div>
    ${drives}<div class="g">filesystems</div>${fss}`;
}

function powerLive(s){
  const p = s.power || {};
  const notes = (p.notes || []).length
    ? (p.notes || []).map(x => row('note', E(x))).join('') : '';
  return `
    <h3>Power</h3><div class="sub">whole box</div>
    ${row('total draw', n(p.total_w, 1) + ' W')}
    ${row('session energy', n(p.session_wh, 3) + ' Wh')}
    ${row('session length', dur(p.session_s))}
    ${notes}
    ${spark(p.series, 'var(--warn)')}
    <div class="lbl"><span>watts, recent</span><b></b></div>`;
}

function cfgBlock(cfg){
  if (!cfg) return '';
  const groups = Object.keys(cfg);
  if (!groups.length) return '';
  return `<details data-k="config"><summary>server configuration</summary><div class="cfg">` +
    groups.map(g => `<div class="g">${E(g)}</div>` +
      (cfg[g] || []).map(p => `<div class="row"><span>${E(p[0])}</span><span class="num">${E(p[1])}</span></div>`).join('')
    ).join('') + `</div></details>`;
}

const SRV_SHOWN = ['port','pid','flavor','alive','stale','phase','model','pp','tg',
  'pp_last','tg_last','kv','kv_pct','spec','spec_pct','ctx','ctx_total','slots',
  'ctx_text','why_pp','why_tg','power_w','active','queued','ttft_last',
  'spec_acc','spec_draft','spec_type','spec_nmax','cache_hit','decoded',
  'kv_used','kv_cap','metrics_off','slots_off','multi','pp_life','tg_life',
  'kv_pool','preemptions','ttft_n','reuse',
  'run','prun','reuse_recent','ingest','ttft_avg','tpot_avg','e2e_avg','prompt_avg',
  'answer_avg','gen_total','prompt_total','req_total',
  'spec_pos','tok_step','step_ms','engine_version','uptime_s','experts','link','kv_held',
  'linear_reuse','prefix_evictions','rows_unspec','loading','auth_failed','format','kv_type',
  'backend','device','gpu_bus','refused','cancelled','no_prefill_metric'];

function srvLive(d){
  const state = !d.alive ? 'off' : d.stale ? 'busy'
    : (d.phase === 'generating' || d.phase === 'prefill') ? 'busy' : 'on';
  const pill = !d.alive ? `<span class="pill off">offline</span>`
    : d.stale ? `<span class="pill busy">no answer</span>`
    : `<span class="pill ${state === 'busy' ? 'busy' : 'on'}">${E(d.phase || 'idle')}</span>`;
  const sp = (live, last, dec, why) => live !== null && live !== undefined
    ? `<b>${n(live, dec)}</b>`
    : (last !== null && last !== undefined
        ? `<b class="dim">${n(last, dec)}</b> <span class="dim">(last)</span>`
        : `<span class="dim">— ${E(why)}</span>`);
  return `
    <h3>${E(d.flavor || 'llama.cpp')} :${E(d.port)} ${pill}</h3>
    <div class="sub">${E(d.model || 'no model loaded')}${d.pid ? ' · pid ' + E(d.pid) : ''} · ${E(d.flavor || '')}</div>
    ${row('generation t/s', sp(d.tg, d.tg_last, 1, d.why_tg))}
    ${row('prefill t/s', sp(d.pp, d.pp_last, 0, d.why_pp))}
    ${row('TTFT', d.ttft_last === null || d.ttft_last === undefined ? '<span class="dim">—</span>'
        : n(d.ttft_last,2) + ' s' + (d.ttft_n > 1 ? ` <span class="dim">(mean of ${n(d.ttft_n)})</span>` : ''))}
    ${row('context', `<span class="mono">${E(d.ctx_text)}</span>`, 'adv')}
    <div class="lbl"><span>KV cache</span><b>${pc(d.kv_pct)}${
      d.kv_used ? ` · ${n(d.kv_used)} cells` : ''}</b></div>
    ${bar(d.kv_pct, d.kv_pct >= 90 ? 'crit' : d.kv_pct >= 75 ? 'warn' : '')}
    ${row(d.kv_pool ? 'sequences' : 'slots', `${n(d.active)} active / ${n(d.slots)} · ${n(d.queued)} queued`)}
    ${d.reuse === null || d.reuse === undefined ? '' : row('prompt reuse', pc(d.reuse * 100), 'adv')}
    ${d.preemptions === null || d.preemptions === undefined ? ''
      : d.preemptions > 0 ? row('preemptions', `<span class="warn">${n(d.preemptions)}</span>`)
      : row('preemptions', n(d.preemptions), 'adv')}
    ${row('speculative', d.spec_pct === null || d.spec_pct === undefined
        ? '<span class="dim">—</span>'
        : `${n(d.spec_pct)}% accepted${d.spec_type ? ' · ' + E(d.spec_type) : ''}${
            d.spec_nmax ? ' · n_max ' + n(d.spec_nmax) : ''}`)}
    ${row('cache hits', n(d.cache_hit), 'adv')}
    ${d.decoded === null || d.decoded === undefined ? '' : row('decoded', n(d.decoded) + ' tok', 'adv')}
    ${row('GPU power attributed', n(d.power_w, 1) + ' W', 'adv')}
    ${d.metrics_off ? row('metrics endpoint', '<span class="warn">off</span>') : ''}
    ${d.slots_off ? row('slots endpoint', '<span class="warn">off</span>') : ''}
    ${d.tg_series && d.tg_series.length > 1
      ? spark(d.tg_series, 'var(--ok)') + `<div class="lbl"><span>generation t/s</span><b>${
          d.tg_stats && d.tg_stats.median !== null
            ? `median ${n(d.tg_stats.median,1)} · max ${n(d.tg_stats.max,1)}` : ''}</b></div>` : ''}
    ${d.pp_series && d.pp_series.length > 1
      ? A(spark(d.pp_series, 'var(--accent)') + `<div class="lbl"><span>prefill t/s</span><b>${
          d.pp_stats && d.pp_stats.median !== null
            ? `median ${n(d.pp_stats.median)} · max ${n(d.pp_stats.max)}` : ''}</b></div>`) : ''}
    ${d.kv_series && d.kv_series.length > 1
      ? A(spark(d.kv_series, 'var(--warn)', 100) + `<div class="lbl"><span>KV %</span><b></b></div>`) : ''}`;
}
function srvExtra(d){ return cfgBlock(d.config) + rest(d, SRV_SHOWN); }

// ---------------------------------------------------------------- vLLM panel
// vLLM reports whole requests, not slots, so its panel is built around runs (a stretch of
// ticks with work in it) and the request histograms. Prefill is never live on vLLM: its
// prompt counters move once per request, when that request's prefill completes, so the
// prefill figures are per completed request and are labelled that way.
const nk = v => v === null || v === undefined ? '—' : Math.round(v).toLocaleString('en-US');
const ms = v => v === null || v === undefined ? '—' : nk(v * 1000) + ' ms';
const ago = t => {
  if (!t) return '';
  const s = Math.max(0, Date.now() / 1000 - t);
  return s < 60 ? `${Math.round(s)}s ago` : s < 3600 ? `${Math.round(s / 60)}m ago`
    : `${(s / 3600).toFixed(1)}h ago`;
};
const runDur = s => s === null || s === undefined ? '—' : s < 60 ? `${Math.round(s)} s`
  : `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;

// radiance: the same run-shaped panel as vLLM (it exports vLLM's request histograms), plus
// what only that engine has. Prefill IS live there, so its line says so.
const upt = s => s == null ? '—' : s < 3600 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`;
function radianceRows(d){
  const ex = d.experts || {}, lk = d.link || {};
  const gib = b => b == null ? '—' : (b / 1073741824).toFixed(1) + ' GiB';
  const tiers = ex.tiers ? Object.entries(ex.tiers).filter(([, b]) => b).map(([k, b]) => `${E(k)} ${gib(b)}`).join(' · ') : '';
  return `
    <div class="g">radiance engine</div>
    ${row('version · uptime', `${E(d.engine_version || '—')} · ${upt(d.uptime_s)}`)}
    ${row('decode step', d.step_ms == null ? '—' : `<b>${n(d.step_ms, 1)}</b> ms`)}
    ${row('tokens / step', d.tok_step == null ? '—' : `<b>${n(d.tok_step, 2)}</b>${
        d.spec_pos && d.spec_pos.length ? ` <span class="dim">· per position ${d.spec_pos.map(v => n(v * 100, 0) + '%').join(' ')}</span>` : ''}`)}
    ${row('experts in VRAM', ex.resident_hit == null ? '—'
        : `<b class="${ex.resident_hit >= 0.85 ? 'ok' : 'warn'}">${n(ex.resident_hit * 100, 1)}%</b> of routed · ${nk(ex.promotions)} promoted · ${nk(ex.demotions)} demoted`)}
    ${tiers ? row('expert tiers', tiers) : ''}
    ${row('PCIe link', lk.h2d_gbs == null ? '—'
        : `${n(lk.h2d_gbs, 2)} GB/s h2d · ${n(lk.d2h_gbs, 2)} d2h · ${nk(lk.ar_per_s)} all-reduce/s`)}
    ${row('KV held for next turn', d.kv_held == null ? '—' : nk(d.kv_held) + ' tok')}
    ${row('linear-state reuse', d.linear_reuse == null ? '—' : n(d.linear_reuse * 100, 1) + '%')}
    ${d.prefix_evictions ? row('prefix evictions', `<span class="warn">${nk(d.prefix_evictions)}</span>`) : ''}`;
}

// Tharel: the vLLM panel, plus what says how this server is run and what it turned away.
function tharelRows(d){
  const card = d.backend === 'hip'
    ? `GPU ${E(d.device ?? '—')}${d.gpu_bus ? ' · ' + E(d.gpu_bus) : ''}` : E(d.backend || '—');
  return `
    <div class="g">Tharel engine</div>
    ${row('format · KV cache', `${E(d.format || '—')} · ${E(d.kv_type || '—')}`)}
    ${row('runs on', card)}
    ${row('refused · cancelled', `${nk(d.refused)} · ${nk(d.cancelled)}`)}
    ${row('engine step', d.step_ms == null ? '—' : `<b>${n(d.step_ms, 1)}</b> ms mean`)}`;
}

function srvVllm(d){
  const state = !d.alive ? 'off' : d.stale ? 'busy'
    : (d.phase === 'generating' || d.phase === 'prefill') ? 'busy' : 'on';
  const pill = d.loading ? `<span class="pill busy">loading</span>`
    : !d.alive ? `<span class="pill off">offline</span>`
    : d.stale ? `<span class="pill busy">no answer</span>`
    : `<span class="pill ${state === 'busy' ? 'busy' : 'on'}">${E(d.phase || 'idle')}</span>`;
  const r = d.run, p = d.prun, rr = d.reuse_recent;
  const liveTag = x => x && x.live ? ' <span class="live">live</span>'
    : x && x.ended ? ` <span class="dim">· ${ago(x.ended)}</span>` : '';
  const decode = !r ? '<span class="dim">— no run yet</span>'
    : `peak <b class="acc">${n(r.peak, 1)}</b> · avg <b>${n(r.avg, 1)}</b> tok/s · ${runDur(r.dur)}` +
      ` · ${nk(r.tokens)} tok${liveTag(r)}`;
  const prefill = !p ? '<span class="dim">— no prefill yet</span>'
    : `peak <b class="acc">${nk(p.p_peak)}</b> · avg <b>${nk(p.p_avg)}</b> tok/s · ` +
      `${nk(p.p_tok)} tok in ${n(p.p_time, 1)} s${liveTag(p)}`;
  const kvTxt = d.kv_used && d.kv_cap ? ` · ${nk(d.kv_used)} / ${nk(d.kv_cap)} tokens` : '';
  // a Tharel that is loading, silent or closed to us has no rate, not a rate of zero
  const genNow = d.tg !== null && d.tg !== undefined ? n(d.tg, 1)
    : d.flavor === 'Tharel' && (!d.alive || d.stale || d.metrics_off) ? '—' : '0.0';
  const rad = d.flavor === 'radiance';
  const ppLast = rad && d.pp != null ? nk(d.pp)
    : d.pp_last !== null && d.pp_last !== undefined ? nk(d.pp_last) : '—';
  const ppWhat = rad ? (d.pp != null ? 'tok/s prefill, live' : 'tok/s prefill, last seen')
    : 'tok/s prefill, last completed request';
  return `
    <h3>${E(d.flavor || 'vLLM')} :${E(d.port)} ${pill}</h3>
    <div class="sub">${E(d.model || 'no model loaded')}${d.pid ? ' · pid ' + E(d.pid) : ''}${
      d.ctx ? ' · ctx ' + nk(d.ctx) : ''}</div>
    <div class="lbl"><span>KV cache</span><b>${n(d.kv_pct, 2)}%${kvTxt}</b></div>
    ${bar(d.kv_pct, d.kv_pct >= 90 ? 'crit' : d.kv_pct >= 75 ? 'warn' : '')}
    <div class="big">${genNow} <span>tok/s generated</span></div>
    ${d.tg_series && d.tg_series.length > 1 ? spark(d.tg_series, 'var(--ok)') : ''}
    ${row('decode ' + (r && r.live ? 'this run' : 'last run'), decode, 'adv')}
    <div class="big">${ppLast} <span>${ppWhat}</span></div>
    ${d.pp_series && d.pp_series.length > 1 ? A(spark(d.pp_series, 'var(--accent)')) : ''}
    ${row('prefill ' + (p && p.live ? 'this run' : 'last run'), prefill, 'adv')}
    ${row('requests', `${n(d.active)} running / ${n(d.slots)} · ${n(d.queued)} waiting`)}
    ${row('TTFT', `avg ${ms(d.ttft_avg)} · now ${ms(d.ttft_last)}`)}
    ${row('draft accepted', d.spec_pct == null ? '—'
        : `${n(d.spec_pct, 1)}%${d.spec_type ? ' · ' + E(d.spec_type) : ''}${d.spec_nmax ? ' · n ' + n(d.spec_nmax) : ''}`)}
    ${d.preemptions ? row('preemptions', `<span class="warn">${n(d.preemptions)}</span>`) : ''}
    ${d.metrics_off ? row('metrics endpoint', d.auth_failed
        ? '<span class="warn">API key refused; set LLAMAGPUTOP_API_KEY</span>'
        : '<span class="warn">off</span>') : ''}
    <div class="adv">
    ${row('cache reuse', rr ? `<b class="ok">${n(rr.frac * 100, 1)}%</b> of ${nk(rr.tokens)} prompt tokens · ${ago(rr.at)}`
                            : '<span class="dim">—</span>')}
    ${row('ingest', `${nk(d.ingest)} tok/s`)}
    ${row('TPOT · e2e', `${ms(d.tpot_avg)} · ${d.e2e_avg == null ? '—' : n(d.e2e_avg, 2) + ' s'}`)}
    ${row('prefix cache (lifetime)', d.reuse == null ? '—' : n(d.reuse * 100, 1) + '%')}
    ${row('avg prompt · answer', `${nk(d.prompt_avg)} · ${nk(d.answer_avg)} tok`)}
    ${row('since start', `${nk(d.gen_total)} generated · ${nk(d.prompt_total)} prompt · ${nk(d.req_total)} requests`)}
    ${row('GPU power attributed', n(d.power_w, 1) + ' W')}
    ${d.kv_series && d.kv_series.length > 1
      ? spark(d.kv_series, 'var(--warn)', 100) + `<div class="lbl"><span>KV %</span><b></b></div>` : ''}
    ${rad ? radianceRows(d) : ''}
    ${d.flavor === 'Tharel' ? tharelRows(d) : ''}
    </div>`;
}

// ---------------------------------------------------------------- headline strip
// The numbers the page is opened to check, one tile each, in both views: the busiest
// server's speed and load, then the cards' totals. A tile's top edge carries its state.
function primary(ls){
  const up = ls.filter(d => d.alive);
  return up.find(d => d.phase === 'generating' || d.phase === 'prefill') || up[0] || ls[0] || null;
}
function kpi(k, v, unit, sub, state, color){
  const c = color || {ok:'var(--ok)', warn:'var(--warn)', crit:'var(--crit)', none:'var(--line)'}[state] || 'var(--accent)';
  return `<div class="kpi" style="--c:${c}"><div class="k">${E(k)}</div>
    <div class="v num">${v}${unit && v !== '—' ? `<span>${E(unit)}</span>` : ''}</div>
    <div class="s">${sub || '&nbsp;'}</div></div>`;
}
function kpiStrip(s){
  const t = [], d = primary(s.llamas || []), gs = s.gpus || [];
  const sum = f => gs.some(g => g[f] != null) ? gs.reduce((a, g) => a + (g[f] || 0), 0) : null;
  if (d){
    // an idle server is genuinely at 0 tok/s (the probe says so in why_*); anything else
    // without a reading stays a dash
    const rate = (v, why) => v != null ? v : why === 'idle' ? 0 : null;
    const tg = rate(d.tg, d.why_tg), pp = rate(d.pp, d.why_pp);
    const ppLast = d.pp_last != null ? d.pp_last : d.prun ? d.prun.p_avg : null;
    const where = `${E(d.flavor || 'llama.cpp')} :${E(d.port)}`;
    t.push(kpi('decode', n(tg, 1), 'tok/s', d.tg == null && d.tg_last != null
      ? `last ${n(d.tg_last, 1)} · ${where}` : where, !d.alive ? 'crit' : tg ? 'ok' : ''));
    t.push(kpi('prefill', nk(pp), 'tok/s',
      d.pp == null && ppLast != null ? `last ${nk(ppLast)}` : '', pp ? 'ok' : ''));
    t.push(kpi('KV cache', n(d.kv_pct, d.kv_pct != null && d.kv_pct < 10 ? 1 : 0), '%',
      d.kv_used != null && d.kv_cap ? `${nk(d.kv_used)} / ${nk(d.kv_cap)} tok` : '',
      d.kv_pct == null ? 'none' : d.kv_pct >= 90 ? 'crit' : d.kv_pct >= 75 ? 'warn' : 'ok'));
    t.push(kpi('requests', `${n(d.active)}<span>/ ${n(d.slots)}</span>`, '',
      d.queued ? `<span class="warn">${n(d.queued)} waiting</span>` : `${n(d.queued)} waiting`,
      d.queued ? 'warn' : ''));
    const ttft = d.ttft_avg != null ? d.ttft_avg : d.ttft_last;
    t.push(kpi('TTFT', ttft == null ? '—' : nk(ttft * 1000), 'ms', d.ttft_avg != null ? 'average' : 'last request', ''));
    if (d.spec_pct != null)
      t.push(kpi('draft accept', n(d.spec_pct, 0), '%', [d.spec_type ? E(d.spec_type) : '',
        d.tok_step != null ? `${n(d.tok_step, 2)} tok/step` : ''].filter(Boolean).join(' · '), ''));
  }
  if (gs.length){
    // averaged over the cards that report it: a card with no reading is not an idle one
    const busy = gs.filter(g => g.util != null);
    const util = busy.length ? busy.reduce((a, g) => a + g.util, 0) / busy.length : null;
    t.push(kpi('GPU util', n(util), '%', gs.map(g => pc(g.util)).join(' · '),
      util == null ? 'none' : util >= 95 ? 'crit' : util >= 80 ? 'warn' : 'ok'));
    const hot = gs.filter(g => g.temp_main != null).sort((a, b) => b.temp_main - a.temp_main)[0];
    const hotCrit = hot ? (hot.temp_crit || {})[hot.temp_main_label] : null;
    // a <b>, since the tile styles any <span> in its value as the unit
    t.push(kpi('hottest GPU', hot ? `<b style="font-weight:inherit;color:${
      tempColor(hot.temp_main, hotCrit)}">${n(hot.temp_main)}</b>` : '—', '°C',
      hot ? `GPU${hot.index}${hot.temp_main_label ? ' ' + E(hot.temp_main_label) : ''}` : '', 'none',
      hot ? tempColor(hot.temp_main, hotCrit) : null));
    const w = sum('power'), cap = sum('power_cap');
    t.push(kpi('GPU power', n(w), 'W', cap ? `of ${n(cap)} W cap` : '',
      w != null && cap && w / cap >= 0.95 ? 'warn' : ''));
  }
  return t.join('');
}

// ---------------------------------------------------------------- endpoints table
// One row per server, the at-a-glance view: answering, answering requests, how long they
// take, how fast, and how much of each prompt the cache saved. A big figure is the latest
// reading; the line under it is the spread. Where nothing measured a figure the cell is a
// dash, and hovering it says why.
const secs = v => v == null ? '—' : v < 10 ? n(v, 2) + 's' : n(v, 1) + 's';
function meter(frac, color, mark){
  if (frac == null) return '<span class="meter"></span>';
  const w = Math.max(0, Math.min(1, frac)) * 100;
  const m = mark == null ? '' : `<b style="left:calc(${(Math.max(0, Math.min(1, mark)) * 100).toFixed(1)}% - 1px)"></b>`;
  return `<span class="meter" style="--c:${color}"><i style="width:${w.toFixed(1)}%"></i>${m}</span>`;
}
function epRate(live, last, avg, max, dec){
  const f = v => dec ? n(v, dec) : nk(v);
  const big = live != null ? `${f(live)} <span class="s">tok/s</span>`
    : last != null ? `<span class="dim">${f(last)}</span> <span class="s">last</span>` : '<span class="dim">—</span>';
  const sub = avg != null ? `avg ${f(avg)} · max ${f(max)}` : '';
  return `<div class="v num">${big}</div><div class="s num">${sub || '&nbsp;'}</div>`;
}
function endpointTable(eps){
  if (!eps || !eps.length) return '<div class="empty">No inference servers found.</div>';
  const hcol = {healthy: 'var(--ok)', loading: 'var(--warn)', 'no answer': 'var(--warn)', 'no metrics': 'var(--warn)', offline: 'var(--crit)'};
  const rows = eps.map(e => {
    const o = e.outcomes || {};
    const rate = e.resp_rate == null
      ? `<span class="meter"></span><span class="dim" title="${E(e.resp_why || '')}">—</span>`
      : (() => {
          const p = e.resp_rate * 100, c = p >= 99 ? 'var(--ok)' : p >= 95 ? 'var(--warn)' : 'var(--crit)';
          const tip = `${nk(o.ok)} answered · ${nk(o.error)} errors · ${nk(o.rejected)} rejected · ${nk(o.abort)} cancelled by the client`;
          return `${meter(e.resp_rate, c)}<span class="num" title="${E(tip)}">${n(p, p >= 99.95 ? 0 : 1)}%</span>`;
        })();
    const lat = e.lat_avg == null ? `<span class="meter"></span><span class="dim" title="no finished request yet">—</span>`
      : `${meter(e.lat_peak ? e.lat_avg / e.lat_peak : null, 'var(--accent)',
                 e.lat_peak && e.lat_last != null ? e.lat_last / e.lat_peak : null)}` +
        `<span class="num" title="average ${E(e.lat_scope)}; peak is the slowest tick seen; marker is the last request">${
          secs(e.lat_avg)} <span class="dim">/ ${secs(e.lat_peak)} pk</span></span>`;
    const cache = e.cache_recent == null && e.cache_avg == null ? '<span class="dim">—</span>'
      : `<div class="v num" title="${e.cache_recent_at ? 'last prompts, ' + ago(e.cache_recent_at) : ''}">${
          e.cache_recent == null ? '<span class="dim">—</span>' : n(e.cache_recent * 100, 1) + '%'}</div>` +
        `<div class="s num" title="since server start">${e.cache_avg == null ? '&nbsp;' : 'avg ' + n(e.cache_avg * 100, 1) + '%'}</div>`;
    const busy = e.phase === 'generating' || e.phase === 'prefill';
    return `<tr>
      <td><span class="hp" style="color:${hcol[e.health] || 'var(--dim)'}">${E(e.health)}</span><b>${E(e.name)}</b>
        <div class="s">${E(e.model || 'no model')}${busy ? ` · <span class="acc">${E(e.phase)}</span>` : ''}</div></td>
      <td>${E(e.flavor)}<div class="s">${e.version ? E(e.version) + ' · ' : ''}${n(e.active)} running · ${n(e.queued)} waiting</div></td>
      <td>${rate}</td>
      <td>${lat}</td>
      <td class="r">${epRate(e.tg, e.tg_last, e.tg_avg, e.tg_max, 1)}</td>
      <td class="r">${epRate(e.pp, e.pp_last, e.pp_avg, e.pp_max, 0)}</td>
      <td class="r">${cache}</td></tr>`;
  }).join('');
  return `<div class="card"><div class="wrap"><table class="ep">
    <tr><th>endpoint</th><th>type</th><th>resp. rate</th><th>latency</th>
        <th class="r">generation tok/s</th><th class="r">prefill tok/s</th><th class="r">prompt-cache hit</th></tr>
    ${rows}</table></div></div>`;
}

function procTable(ps){
  if (!ps || !ps.length) return '<div class="empty">No llama.cpp, vLLM, radiance or Tharel processes detected.</div>';
  return `<div class="card"><div class="wrap"><table>
    <tr><th>pid</th><th>name</th><th>model</th><th>RSS MiB</th><th>VRAM MiB</th>
        <th>GTT</th><th>GPU</th><th>source</th><th>note</th></tr>` +
    ps.map(p => `<tr>
      <td class="num">${E(p.pid ?? '—')}</td><td>${E(p.name ?? '—')}</td>
      <td>${E(p.model || '—')}</td><td class="num">${n(p.rss)}</td>
      <td class="num">${n(p.vram)}</td><td class="num">${n(p.gtt)}</td>
      <td>${p.gpu_accel ? '<span class="ok">yes</span>' : '<span class="dim">no</span>'}</td>
      <td class="dim">${E(p.vram_src || '—')}</td>
      <td class="${p.gtt_note && p.gtt_note.includes('⚠') ? 'crit' : 'dim'}">${
        E(p.gtt_note || p.error || '')}</td></tr>`).join('') +
    `</table></div></div>`;
}

// --------------------------------------------------------------- persistent DOM
// The body used to be rebuilt from one innerHTML assignment per tick, which
// destroyed and recreated every <details> on the page: an open "server
// configuration" or "all fields" section slammed shut on the next refresh and
// could not be read at all. Containers are created once and kept; only leaf
// content is repainted, and only when it actually changed. So an open section
// stays open, a text selection inside it survives, and the raw JSON keeps its
// scroll position — none of which needed a single line of state-restoring code,
// because the elements are simply never thrown away.
const CARDS = new Map();

function paint(el, html){
  if (el.__h === html) return;
  // Keeping containers alive stops most repaints, but a panel whose numbers really
  // are changing (a server mid-generation) still has to be redrawn, and that would
  // close a <details> the reader had opened. So the open ones are remembered by key
  // across the swap. Keys need only be unique inside this container.
  const open = new Set();
  el.querySelectorAll('details[data-k]').forEach(d => { if (d.open) open.add(d.dataset.k); });
  el.__h = html;
  el.innerHTML = html;
  if (open.size){
    el.querySelectorAll('details[data-k]').forEach(d => {
      if (open.has(d.dataset.k)) d.open = true;
    });
  }
}

function skeleton(){
  const b = $('body');
  if (b.dataset.built) return;
  // Inference leads. The servers are what this page is opened to read, and burying
  // them under the GPU cards meant scrolling before seeing whether anything was even
  // generating. Only this skeleton decides the order on screen: render() mounts each
  // card into its grid by id, so the two are independent and the render order below
  // can stay grouped by kind.
  b.innerHTML =
    `<div class="kpis" id="g-kpi"></div>` +
    `<h2>Endpoints</h2><div id="g-ep"></div>` +
    `<h2>Inference servers</h2><div class="grid" id="g-srv"></div>` +
    `<h2>GPUs</h2><div class="grid" id="g-gpu"></div>` +
    `<h2>System</h2><div class="grid" id="g-sys"></div>` +
    `<div class="adv"><h2>Processes</h2><div id="g-proc"></div>` +
    `<h2>Raw snapshot</h2><details><summary>show full JSON (every collected field)</summary>` +
    `<pre id="g-raw"></pre></details></div>`;
  b.dataset.built = '1';
}

// `adv` marks a whole card as Advanced-only; a card's extra section (config, all fields)
// is always Advanced.
function card(gridId, key, adv){
  let c = CARDS.get(key);
  if (!c || !c.root.isConnected){
    const root = document.createElement('div');
    root.className = adv ? 'card adv' : 'card';
    const live = document.createElement('div');
    const extra = document.createElement('div');
    extra.className = 'adv';
    root.append(live, extra);
    $(gridId).append(root);
    c = {root, live, extra};
    CARDS.set(key, c);
  }
  return c;
}

function mount(gridId, key, liveHtml, extraHtml, seen, adv){
  seen.add(key);
  const c = card(gridId, key, adv);
  paint(c.live, liveHtml);
  paint(c.extra, extraHtml || '');
}

function prune(seen){
  for (const [k, c] of Array.from(CARDS)){
    if (!seen.has(k)){ c.root.remove(); CARDS.delete(k); }
  }
}

function render(s){
  $('host').textContent = s.host || '';
  const t = s.host ? 'llamagputop · ' + s.host : 'llamagputop';
  if (document.title !== t) document.title = t;
  const cu = s.cpu || {}, mu = s.mem || {};
  $('cpuu').textContent = pc(cu.util);
  $('cpuu').className = 'num ' + (cu.util_state || '');
  $('ramu').textContent = pc(mu.used_pct);
  $('ramu').className = 'num ' + (mu.used_pct == null ? '' : mu.used_pct >= 92 ? 'crit' : mu.used_pct >= 80 ? 'warn' : 'ok');
  $('pwr').textContent = n(s.power && s.power.total_w, 0) + ' W';
  $('wh').textContent = n(s.power && s.power.session_wh, 2) + ' Wh';
  $('up').textContent = dur(s.uptime_s);
  $('clock').textContent = s.time || '—';
  $('err').innerHTML = s.error
    ? `<div class="banner">collector error: ${E(s.error)}</div>` : '';

  skeleton();
  const seen = new Set();

  (s.gpus || []).forEach(g => mount('g-gpu', 'gpu' + g.index, gpuLive(g), gpuExtra(g), seen));
  mount('g-sys', 'cpu', cpuLive(s.cpu || {}), cpuExtra(s.cpu || {}), seen);
  mount('g-sys', 'mem', memLive(s.mem || {}), memExtra(s.mem || {}), seen);
  // the header already carries total power and session energy for the Basic view
  mount('g-sys', 'disk', diskLive(s.disks), '', seen, true);
  mount('g-sys', 'pwr', powerLive(s), '', seen, true);
  (s.llamas || []).forEach(d => mount('g-srv', 'srv' + d.port, (d.flavor === 'vLLM' || d.flavor === 'radiance' || d.flavor === 'Tharel') ? srvVllm(d) : srvLive(d), srvExtra(d), seen));
  prune(seen);

  paint($('g-kpi'), kpiStrip(s));
  paint($('g-ep'), endpointTable(s.endpoints));
  paint($('g-proc'), procTable(s.procs));

  // textContent on the existing <pre>, so the <details> around it is never
  // recreated and stays open across refreshes; scroll is held explicitly
  const raw = JSON.stringify(s, null, 2);
  const pre = $('g-raw');
  if (pre.__t !== raw){
    const st = pre.scrollTop;
    pre.__t = raw;
    pre.textContent = raw;
    pre.scrollTop = st;
  }
}

// Basic shows whether things are working and how fast; Advanced adds every diagnostic row,
// the disk/power/process/raw sections and each card's config and field dump. Remembered
// per browser; ?view=advanced in the URL overrides it for a shared link.
const VIEW_KEY = 'llamagputop.view';
function setView(v, save){
  document.body.classList.toggle('basic', v !== 'advanced');
  document.querySelectorAll('#view button').forEach(b =>
    b.setAttribute('aria-pressed', String(b.dataset.v === v)));
  if (save) try { localStorage.setItem(VIEW_KEY, v); } catch (e) {}
}
let view0 = new URLSearchParams(location.search).get('view');
if (view0 !== 'basic' && view0 !== 'advanced'){
  try { view0 = localStorage.getItem(VIEW_KEY); } catch (e) { view0 = null; }
}
setView(view0 === 'advanced' ? 'advanced' : 'basic', false);
$('view').addEventListener('click', e => {
  const b = e.target.closest('button[data-v]');
  if (b) setView(b.dataset.v, true);
});

// The head script already applied the saved or system theme; this labels the button with
// the theme it switches TO, and saves an explicit choice.
function paintTheme(){
  const next = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
  $('theme').textContent = next === 'light' ? '☀ Light' : '☾ Dark';
  $('theme').setAttribute('aria-label', 'switch to ' + next + ' theme');
}
paintTheme();
$('theme').addEventListener('click', () => {
  const t = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem('llamagputop.theme', t); } catch (e) {}
  paintTheme();
});

let fails = 0;
async function tick(){
  try{
    const r = await fetch('api/metrics', {cache:'no-store'});
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const s = await r.json();
    fails = 0;
    $('dot').className = 'dot up';
    if (!s.ready){
      $('conn').textContent = s.error ? 'collector failed' : (s.message || 'starting');
      $('dot').className = 'dot down';
      if (s.error) $('err').innerHTML = `<div class="banner">${E(s.error)}</div>`;
      return;
    }
    $('conn').textContent = 'live';
    render(s);
  }catch(e){
    if (++fails > 2){
      $('dot').className = 'dot down';
      $('conn').textContent = 'disconnected';
    }
  }
}
tick();
setInterval(tick, 1000);
</script></body></html>
"""


def main():
    global COLLECTOR, HTTP_PORT, BIND
    argv = sys.argv[1:]
    if "-h" in argv or "--help" in argv:
        print(__doc__)
        return
    llama_port = None
    interval = 1.0
    pos = [a for a in argv if a.isdigit()]
    if pos:
        HTTP_PORT = int(pos[0])
    for flag, cast in (("--bind", str), ("--llama-port", str), ("--interval", float)):
        if flag in argv:
            val = argv[argv.index(flag) + 1]
            if flag == "--bind":
                BIND = val
            elif flag == "--llama-port":
                llama_port = val
            else:
                interval = cast(val)

    COLLECTOR = Collector(llama_port=llama_port, interval=interval)
    COLLECTOR.start()
    PCIE.start()

    srv = ThreadingHTTPServer((BIND, HTTP_PORT), Handler)
    srv.daemon_threads = True
    print(f"llamagputop dashboard on http://{BIND}:{HTTP_PORT}  "
          f"(interval {interval}s)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
