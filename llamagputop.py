#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
llamagputop is a terminal GPU and llama.cpp inference monitor for Linux.

What makes it different from other monitors is that besides watching every GPU in the machine, it also reads a running llama.cpp server and shows what actually matters when you serve a model. You get to see the prefill and generation speed, KV cache fill, and speculative decoding metrics like draft head usage and acceptance rates. Those inference stats are tied to the model, so when the model changes they reset.

The design principles are simple. Read at the source. Everything comes from sysfs, proc and the driver, plus a couple of optional helpers used only when present. There are no Python dependencies beyond the standard library. No sensor is believed blindly. Out of range readings are dropped and the last good value is kept. The tool degrades honestly. A missing card or counter shows a dash with a reason, never a fake number.

It is highly portable. It discovers the hardware at runtime, so it runs on any Linux box, not just the one it was written on.

Copyright 2026 XscannedX <xscannedx@gmail.com>. MIT License.
"""
import glob
import json
import math
import os
import re
import struct
import subprocess
import sys
import threading
import time
from collections import deque

# ------------------------------------------------------------------ small utils
def read(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except Exception:
        return default


def read_int(path, default=0):
    v = read(path)
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


_last_good = {}

# How long a held reading stays believable. Holding the last good value across one bad
# tick is the point of sane(); holding it forever is a different thing. With no age at
# all, a single in-range reading meant that a sensor which later died kept replaying
# that number for the rest of the run, styled exactly like a live one. A temperature
# frozen at its last value with nothing on screen saying so is the worst way for an
# overheat display to fail, because the number still looks reasonable.
# Ten seconds: the feed readers further down trust their own caches for six and eight,
# and sane() reads sysfs once per refresh, so ten consecutive refusals are not a blip.
# A module constant rather than a literal, because it is a knob worth turning.
_SANE_TTL = 10.0


def sane(key, value, lo=None, hi=None):
    """A sensor that answers is not a sensor that tells the truth. Out-of-range values are
    dropped in favour of the last good one; if there never was one, or the last one has
    aged past _SANE_TTL, None, which the display turns into a dash, not a misleading
    zero, and not a number the sensor stopped producing minutes ago."""
    if value is not None and (lo is None or value >= lo) and (hi is None or value <= hi):
        _last_good[key] = (value, time.monotonic())
        return value
    held = _last_good.get(key)
    if held is None or time.monotonic() - held[1] > _SANE_TTL:
        return None
    return held[0]


def norm_name(s):
    """Product names for the SAME card differ only in punctuation between sources: lspci
    gives 'TigerLake-H GT1 [UHD Graphics]' and nvtop gives that string with round brackets.
    Comparing on a vendor substring instead ('Arc', 'DG2', 'Intel') was measured on
    2026-08-27 to miss integrated graphics entirely, the nvtop name contains none of the
    three, so its utilisation figure was thrown away while it sat there for the taking.
    A vendor word is a proxy for identity; the product name IS the identity. Letters and
    digits only, so bracket style and spacing cannot separate two names for one card."""
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def which(name):
    return any(os.access(os.path.join(p, name), os.X_OK)
               for p in os.environ.get("PATH", "").split(os.pathsep) if p)


# ------------------------------------------------------------------ PCIe chain
# The real link a card has to the rest of the system is not the card's own node:
# both may sit behind a switch whose inner segment reads wider than the negotiated
# link to the chipset. What matters is the narrowest hop between the card and the
# root, and the root port itself, the only stable value. Re-read every tick; it
# rises under load and drops back at idle.
_PCIE_EFF = {2.5: 0.8, 5.0: 0.8, 8.0: 128 / 130, 16.0: 128 / 130,
             32.0: 128 / 130, 64.0: 242 / 256}


def _pcie_link(path):
    v = read(f"{path}/current_link_speed") or ""
    m = re.match(r"([\d.]+)\s*GT/s", v)
    w = read_int(f"{path}/current_link_width", 0)
    return (float(m.group(1)), w) if m and w else None


def _pcie_link_max(path):
    v = read(f"{path}/max_link_speed") or ""
    m = re.match(r"([\d.]+)\s*GT/s", v)
    w = read_int(f"{path}/max_link_width", 0)
    return (float(m.group(1)), w) if m and w else None


def pcie_chain(dev_path):
    nodes = []
    p = os.path.realpath(dev_path)
    for _ in range(8):
        cur = _pcie_link(p)
        if cur:
            nodes.append((cur, _pcie_link_max(p) or cur, p))
        parent = os.path.dirname(p)
        if not re.search(r"/\d{4}:[0-9a-f]{2}:", p) or parent == p:
            break
        p = parent
    if not nodes:
        return None
    band = lambda gw: gw[0] * gw[1] * _PCIE_EFF.get(gw[0], 128 / 130) / 8
    narrow = min(nodes, key=lambda n: band(n[0]))
    root = nodes[-1]
    # Inside a VM the root is QEMU's emulated port (Red Hat 1b36), whose link speed and
    # width are whatever QEMU chose to advertise, not the slot. Measured 2026-09-29 on two
    # passed-through R9700s: the root ports read 16 GT/s x16, the cards' own nodes 32 GT/s
    # x16, and the physical slots are 32 GT/s x8. Flag it so nobody reads it as the slot.
    virtual = (read(f"{root[2]}/vendor") or "").strip() == "0x1b36"
    return {"gts": root[0][0], "width": root[0][1], "gbs": band(root[0]),
            "max_gts": root[1][0], "max_width": root[1][1], "max_gbs": band(root[1]),
            "narrow_gbs": band(narrow[0]), "bottleneck": band(narrow[0]) < band(root[0]) * 0.9,
            "narrow_gts": narrow[0][0], "narrow_width": narrow[0][1], "virtual": virtual}


def pcie_text(link):
    if not link:
        return ""
    t = f"PCIe {link['gts']:g} GT/s x{link['width']} · {link['gbs']:.1f} GB/s"
    if link["bottleneck"]:
        t += f" (link {link['narrow_gts']:g}x{link['narrow_width']})"
    notes = []
    if link.get("virtual"):
        notes.append("virtual root port")
    if link.get("fw_width"):
        notes.append(f"card firmware reports x{link['fw_width']}")
    if notes:
        t += f" ({'; '.join(notes)})"
    return t


# ---------------------------------------------------------- pci product naming
_PCI_IDS_PATHS = ("/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids",
                  "/usr/share/pci.ids")
_VENDOR = {"0x1002": "AMD", "0x8086": "Intel", "0x10de": "NVIDIA"}


def _name_from_lspci(pci_addr):
    """lspci -mm gives the marketing device string, e.g. 'Navi 22 [Radeon RX 6750
    XT]'. It is the most human-readable source and needs no ID database."""
    if not which("lspci"):
        return None
    try:
        out = subprocess.run(["lspci", "-mm", "-s", pci_addr], capture_output=True,
                             text=True, timeout=3).stdout.strip()
    except Exception:
        return None
    # fields are quoted: slot "class" "vendor" "device" ...
    fields = re.findall(r'"([^"]*)"', out)
    return fields[2] if len(fields) >= 3 else None


_pci_ids_cache = {}


def _name_from_pci_ids(vendor_id, device_id):
    """Fallback when lspci is missing: look the device up in the pci.ids database
    that ships with most distributions."""
    vid = vendor_id.replace("0x", "").lower()
    did = device_id.replace("0x", "").lower()
    path = next((p for p in _PCI_IDS_PATHS if os.path.isfile(p)), None)
    if not path:
        return None
    try:
        cur_vendor = None
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                if not line.startswith("\t"):
                    cur_vendor = line[:4]
                elif line.startswith("\t") and not line.startswith("\t\t") and cur_vendor == vid:
                    if line[1:5] == did:
                        return line[5:].strip()
    except Exception:
        return None
    return None


def gpu_product_name(dev_path, pci_addr, vendor_id):
    name = _name_from_lspci(pci_addr)
    if name:
        return re.sub(r"\s+", " ", name).strip()
    did = read(f"{dev_path}/device")
    if did:
        name = _name_from_pci_ids(vendor_id, did)
        if name:
            return name
    return f"{_VENDOR.get(vendor_id, 'Unknown')} GPU"


# ----------------------------------------------------------- Vulkan device order
_vulkan_map = None


def vulkan_device_map():
    """Map each GPU's PCI address to its Vulkan device index. vulkaninfo enumerates
    devices in the same order the ggml Vulkan backend does, so index N here is the
    'VulkanN' that appears on a llama.cpp `-dev`/`-ts` command line, which is how you
    tell which physical card llama assigned to which slot. Cached; {} without vulkaninfo
    or on any other backend (CUDA/ROCm/SYCL name their devices differently)."""
    global _vulkan_map
    if _vulkan_map is not None:
        return _vulkan_map
    _vulkan_map = {}
    if not which("vulkaninfo"):
        return _vulkan_map
    try:
        out = subprocess.run(["vulkaninfo"], capture_output=True, text=True, timeout=8).stdout
    except Exception:
        return _vulkan_map
    dom = bus = dev = None
    for line in out.splitlines():
        m = re.search(r"pciDomain\s*=\s*(\d+)", line)
        if m:
            dom = int(m.group(1)); continue
        m = re.search(r"pciBus\s*=\s*(\d+)", line)
        if m:
            bus = int(m.group(1)); continue
        m = re.search(r"pciDevice\s*=\s*(\d+)", line)
        if m:
            dev = int(m.group(1)); continue
        m = re.search(r"pciFunction\s*=\s*(\d+)", line)
        if m and None not in (dom, bus, dev):
            addr = f"{dom:04x}:{bus:02x}:{dev:02x}.{int(m.group(1)):x}"
            if addr not in _vulkan_map:           # first occurrence = device order
                _vulkan_map[addr] = len(_vulkan_map)
            dom = bus = dev = None
    return _vulkan_map


# -------------------------------------------------------------------- AMD GPUs
# gpu_metrics is a small binary blob amdgpu exposes with data hwmon does not have
# (VRM temperatures, real memory clock, and the throttle reason). Its layout is
# versioned in the header, so we read the version and only decode what we know.
_AMD_THROTTLE = {
    0: "board power (PPT0)", 1: "power (PPT1)", 2: "power (PPT2)", 3: "power (PPT3)",
    16: "gpu current", 17: "soc current", 18: "mem current", 19: "vdd current",
    32: "gpu temp", 33: "core temp", 34: "mem temp", 35: "edge temp",
    36: "junction temp", 37: "soc temp", 38: "vrm gpu temp", 39: "vrm soc temp",
    40: "vrm mem temp", 46: "cpu prochot", 47: "gpu prochot",
}


def _amd_gpu_metrics(card):
    try:
        with open(f"{card}/device/gpu_metrics", "rb") as f:
            d = f.read()
    except Exception:
        return {}
    if len(d) < 8:
        return {}
    fmt_rev, content_rev = d[2], d[3]      # header: [size_lo, size_hi, format, content]
    out = {"metrics_version": f"{fmt_rev}.{content_rev}"}
    # v1.x (Navi2x/RDNA2) layout, the fields we use sit at stable offsets.
    if fmt_rev == 1 and len(d) >= 120:
        u16 = lambda o: struct.unpack_from("<H", d, o)[0]
        u32 = lambda o: struct.unpack_from("<I", d, o)[0]
        u64 = lambda o: struct.unpack_from("<Q", d, o)[0]
        good = lambda x: None if x in (0xFFFF, 0) else x
        # Clocks, validated against a Radeon RX 6750 XT (Navi 22, content_rev 3): read at
        # the same moment as pp_dpm_sclk and pp_dpm_mclk across three different loads, the
        # pairs matched exactly (2490/1124, 2245/675, 500/96). These are the current
        # clocks; the averages live at other offsets and rightly do not agree.
        out["mem_clock"] = good(u16(58))
        out["gfx_clock"] = good(u16(54))
        # Offsets 10 and 12 are temperatures, not voltages. In gpu_metrics_v1_3 they are
        # temperature_vrgfx and temperature_vrsoc, in degrees Celsius, and printing them
        # as millivolts is the kind of mislabel that survives because the numbers look
        # plausible. On a Navi 22 card they held steady at 47 and 45 while hwmon's
        # in0_input swung between 806 and 1043 mV with the clocks: a voltage that does not
        # follow the clocks is not a voltage, and 47 beside an edge temperature of 50 is
        # not a coincidence. The real core voltage comes from hwmon in0_input, which this
        # file already reads. The blob's own voltage fields sit at 104, 106 and 108
        # (soc, gfx, mem; 96 is the u64 firmware_timestamp) and are not decoded here.
        # Offset 14 is the third of the set, temperature_vrmem, the regulator feeding the
        # memory. hwmon does not publish it, so without this read it appeared nowhere but
        # in amdgpu_top. Checked 2026-09-30 on two R9700s (content_rev 3) against
        # amdgpu_top's decode of the same blob: 34-35 idle, 56-64 under sustained vLLM
        # decode, climbing with the memory temperature beside it.
        out["vrm_temp_gfx"] = good(u16(10))
        out["vrm_temp_soc"] = good(u16(12))
        out["vrm_temp_mem"] = good(u16(14))
        # pcie_link_width at 74 is the width the card's own firmware sees on its upstream
        # link. In a VM it is the only place the physical width shows: sysfs has QEMU's
        # emulated values. Checked 2026-09-29 on an R9700 (content_rev 3) passed through on a
        # Gen5 x8 slot: 8, where both sysfs nodes read x16. The neighbouring pcie_link_speed
        # at 76 read 25 (2.5 GT/s) under full load on that card, so it is not used.
        if content_rev >= 3:
            w = u16(74)
            out["pcie_fw_width"] = w if w in (1, 2, 4, 8, 12, 16, 32) else None
        media = u16(20)                           # media engine activity, 0 is valid
        out["media_activity"] = None if media == 0xFFFF else media
        # Throttle. Zero is a valid reading here: it means nothing is throttling, which is
        # the normal state of a healthy card. Treating it as "field not present" sent
        # every idle card down the fallback path, where a 32-bit field at a different
        # offset was read as a throttle bitmask and produced an invented reason to worry.
        # Offset 112 is structurally sound on v1_3: indep_throttle_status is the last u64
        # and ends exactly at 120, which is the size the blob declares for itself. Only
        # the all-ones sentinel means "not supported" and earns the older field.
        bits = u64(112)
        if bits == 0xFFFFFFFFFFFFFFFF:
            bits = u32(68)                         # older 32-bit field, pre-v1_3 layouts
            if bits == 0xFFFFFFFF:
                bits = 0
        out["throttle"] = [_AMD_THROTTLE.get(i, f"bit {i}") for i in range(64) if bits >> i & 1]
    return out


def _hwmon_of(card):
    hw = glob.glob(f"{card}/device/hwmon/hwmon*")
    return hw[0] if hw else None


def _hwmon_temp_labels(hw):
    out = {}
    for f in sorted(glob.glob(f"{hw}/temp*_label")) if hw else []:
        n = os.path.basename(f).replace("_label", "")
        out[read(f) or n] = n
    return out


class _AmdPowerFeed(threading.Thread):
    """Average each AMD card's power over the refresh interval instead of taking one read.

    power1_average is the SMU's own short average and changes about every 50 ms. Read once
    per refresh it lands on whatever that window held: on two R9700s capped at 240 W under
    sustained decode the single reads ranged 201 to 290 W around a true mean of 238.5, one
    read in a second was a median 1.7 W and at worst 9.6 W off that second's mean, and the
    power peak, a running max, kept the spikes. There is no energy counter to difference
    (no energy1_input, and gpu_metrics' energy_accumulator reads 0), so the mean is built
    the way amdgpu_top builds its figure: sample often, average what the interval saw.
    """
    PERIOD = 0.1

    def __init__(self, hwmons):
        super().__init__(daemon=True)
        self.hwmons = list(hwmons)
        self.stop = False
        self._lock = threading.Lock()
        self._acc = {h: [0.0, 0] for h in self.hwmons}

    def run(self):
        while not self.stop:
            for h in self.hwmons:
                v = read_int(f"{h}/power1_average", None)
                if v is not None:
                    with self._lock:
                        a = self._acc[h]
                        a[0] += v / 1e6
                        a[1] += 1
            time.sleep(self.PERIOD)

    def take(self, hw):
        """Mean power since the last take for this card, or None when nothing was read."""
        with self._lock:
            a = self._acc.get(hw)
            if not a or not a[1]:
                return None
            mean = a[0] / a[1]
            a[0], a[1] = 0.0, 0
        return mean


class AmdGpu:
    vendor = "AMD"

    def __init__(self, card, name, power_feed=None):
        self.card = card
        self.name = name
        self.dev = f"{card}/device"
        self.hw = _hwmon_of(card)
        self.power_feed = power_feed
        # the fan's top speed as the driver declares it (5100 rpm on an R9700); absent or 0
        # on cards that do not publish it, and then the percentage falls back to pwm duty
        self.fan_max = read_int(f"{self.hw}/fan1_max", 0) if self.hw else 0
        self.temp_labels = _hwmon_temp_labels(self.hw)
        # per-sensor critical and emergency thresholds declared by the driver, better
        # than an invented number for colouring the temperatures
        self.temp_crit = {}
        for label, key in self.temp_labels.items():
            self.temp_crit[label] = (read_int(f"{self.hw}/{key}_crit") // 1000,
                                      read_int(f"{self.hw}/{key}_emergency") // 1000)
        self._guide = ("junction" if "junction" in self.temp_labels
                       else next(iter(self.temp_labels), None))

    def sample(self):
        d = {"vendor": "AMD", "name": self.name, "temp_crit": self.temp_crit}
        # read_int() answers 0 for a file that is not there, because that is its default,
        # and the six readings below used to take it bare. A card whose driver does not
        # publish gpu_busy_percent therefore reported 0 % utilisation, and one without
        # mem_info_vram_* reported 0 MiB: not a dash, but a full empty bar drawn at zero,
        # which is the one thing sane()'s own docstring forbids. Against a sysfs tree with
        # those files absent the sample came back as util 0, mem_util 0, vram_total 0 and
        # gtt_total 0, with no reason recorded anywhere. Passing None as the default is
        # the whole fix, since read_int already accepts one.
        def mib(f):
            v = read_int(f"{self.dev}/{f}", None)
            return None if v is None else v // 1048576
        d["vram_used"] = mib("mem_info_vram_used")
        d["vram_total"] = mib("mem_info_vram_total")
        d["gtt_used"] = mib("mem_info_gtt_used")
        d["gtt_total"] = mib("mem_info_gtt_total")
        d["vram_free"] = ((d["vram_total"] - d["vram_used"])
                          if d["vram_total"] and d["vram_used"] is not None else None)
        d["util"] = read_int(f"{self.dev}/gpu_busy_percent", None)
        d["mem_util"] = read_int(f"{self.dev}/mem_busy_percent", None)

        def dpm(f):
            for line in (read(f"{self.dev}/{f}") or "").splitlines():
                if "*" in line:
                    m = re.search(r"(\d+)\s*Mhz", line, re.I)
                    if m:
                        return int(m.group(1))
            return None
        d["sclk"] = sane(f"{self.card}.sclk", dpm("pp_dpm_sclk"), 1, 6000)
        d["mclk"] = sane(f"{self.card}.mclk", dpm("pp_dpm_mclk"), 1, 6000)
        d["fclk"] = sane(f"{self.card}.fclk", dpm("pp_dpm_fclk"), 1, 6000)
        d["socclk"] = sane(f"{self.card}.socclk", dpm("pp_dpm_socclk"), 1, 6000)
        d["temp"] = {}
        for label, key in self.temp_labels.items():
            d["temp"][label] = sane(f"{self.card}.t.{label}",
                                    read_int(f"{self.hw}/{key}_input") // 1000, 1, 130)
        d["temp_main"] = d["temp"].get(self._guide) if self._guide else None
        # which sensor the headline figure is: junction runs ~25 °C above edge under load,
        # and nvtop shows edge, so an unlabelled "91 °C" beside nvtop's "66 °C" reads as a bug
        d["temp_main_label"] = self._guide
        if self.hw:
            # the interval mean when the feed has samples, one read when it has none (first
            # tick, or a caller that built the card without a feed)
            _w = self.power_feed.take(self.hw) if self.power_feed else None
            if _w is None:
                _w = read_int(f"{self.hw}/power1_average") / 1e6
            d["power"] = sane(f"{self.card}.w", _w, 0.1, 800)
            d["power_cap"] = read_int(f"{self.hw}/power1_cap") // 1000000 or None
            # vddgfx has been seen at 6 mV while the card drew 8 W: below 400 it is
            # not a reading
            d["voltage"] = sane(f"{self.card}.mv", read_int(f"{self.hw}/in0_input"), 400, 1400)
            # A card in zero-fan mode reads 0 RPM, and 0 is a reading, not an absence:
            # recent cards park their fans when cool, so this is the commonest idle state
            # and not an edge case. `or None` reported it as "no sensor", and the panel's
            # guard compounded it by testing truthiness, so the row disappeared entirely,
            # a stopped fan and a card with no tachometer looked exactly alike. The same
            # line stood in the Intel reader; both are fixed, both are covered by a test.
            d["fan_rpm"] = read_int(f"{self.hw}/fan1_input", None)
            # The percentage beside the rpm is the share of the fan's top speed, the same
            # thing the rpm measures. pwm1 is the duty cycle the SMU commands, a different
            # quantity: on an R9700 it ran 1 to 3 points above rpm/fan1_max and the gap grew
            # with speed (38.8 % duty at 35.5 % of 5100 rpm), because fan speed is not linear
            # in duty. Duty remains the answer only where no top speed is declared.
            if d["fan_rpm"] is not None and self.fan_max > 0:
                d["fan_pct"] = round(d["fan_rpm"] * 100 / self.fan_max)
            else:
                _pwm = read_int(f"{self.hw}/pwm1", -1)      # 0–255 duty cycle → percent
                d["fan_pct"] = round(_pwm * 100 / 255) if _pwm >= 0 else None
        d.update(_amd_gpu_metrics(self.card))
        if d.get("mem_clock"):
            d["mclk"] = d["mem_clock"]
        if d.get("gfx_clock"):
            d["sclk"] = d["gfx_clock"]
        # the VRM temperatures join the others rather than getting a line of their own: the
        # panel already iterates `temp` and colours each against its driver-declared limits.
        # hwmon declares no limit for these two, so they fall back to the fixed 80/90 °C,
        # which is the same treatment any unlabelled sensor gets, not a special case.
        for _k, _lbl in (("vrm_temp_gfx", "vrm gfx"), ("vrm_temp_soc", "vrm soc"),
                         ("vrm_temp_mem", "vrm mem")):
            if d.get(_k) is not None:
                d.setdefault("temp", {})[_lbl] = d[_k]
        d["pcie"] = pcie_chain(self.dev)
        fw = d.get("pcie_fw_width")
        if d["pcie"] and fw and fw < d["pcie"]["width"]:
            d["pcie"]["fw_width"] = fw
        # Why a field is empty. On AMD the answers are of a different kind than on
        # the other two vendors, which is why the wording is not shared with them. Intel
        # and NVIDIA are usually missing a program, so their reasons name a binary
        # (intel_gpu_top, nvtop, nvidia-smi) and installing it clears the dash. AMD reads
        # almost everything straight from sysfs, so the honest answer is about the driver
        # and the card: an attribute this kernel module does not publish, a card with no
        # hwmon node, a hwmon node missing one of its optional entries. Telling an AMD
        # user to install something would send them after a package that changes nothing.
        # The five keys are the closed set _gpu_rows iterates; a sixth would be written
        # here and never rendered.
        needs = {}
        if d.get("util") is None:
            needs["util"] = "gpu_busy_percent not exposed by this driver"
        if d.get("vram_total") is None:
            needs["vram"] = "mem_info_vram_* not exposed by this driver"
        if all(d.get(k) is None for k in ("sclk", "mclk", "fclk", "socclk")):
            needs["clocks"] = "no pp_dpm_* table and no clocks in gpu_metrics"
        if not self.hw:
            needs["temp"] = needs["power"] = "no hwmon node on this card"
        else:
            # Having the node is not having its files. hwmon exposes an optional set,
            # and partial hardware is the shape that slips through a check written for
            # missing hardware: an Arc A770 reports temperature but no energy counter.
            if d.get("power") is None:
                needs["power"] = "no power1_average on this hwmon node"
            if not d.get("temp"):
                needs["temp"] = "no temperature input on this hwmon node"
        if needs:
            d["needs"] = needs
        return d


# ------------------------------------------------------------------ Intel GPUs
# The i915/xe drivers expose frequencies and an energy counter in sysfs; there is
# no wattmeter, so power is the derivative of the energy counter (same trick nvtop
# uses). Engine utilisation and VRAM are not in sysfs: intel_gpu_top has the
# engines, nvtop has the VRAM. Both are optional; without them those fields are
# dashes, everything else still works.
class _IntelEngineFeed(threading.Thread):
    def __init__(self, card_index):
        super().__init__(daemon=True)
        self.card_index = card_index
        self.data = {"engines": {}, "freq": 0, "alive": False, "ts": 0.0}
        self.stop = False
        # recorded at construction so a panel can say which program is missing instead of
        # printing a bare dash. `which` is cheap and the answer cannot change mid-run.
        self.tool_ok = which("intel_gpu_top")

    def run(self):
        if not self.tool_ok:
            return
        while not self.stop:
            try:
                p = subprocess.Popen(
                    ["intel_gpu_top", "-d", f"drm:/dev/dri/card{self.card_index}",
                     "-l", "-s", "1000"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
            except Exception:
                return
            names = []
            try:
                for line in p.stdout:
                    if self.stop:
                        break
                    # engine names in the header. Modern intel_gpu_top prints them bare
                    # ("RCS BCS VCS VECS CCS"); older builds used an "RCS/0" suffix; accept both.
                    t = re.findall(r"\b(RCS|BCS|VCS|VECS|CCS)(?:/\d+)?\b", line)
                    if t:
                        names = t
                        continue
                    cols = line.split()
                    if len(cols) < 6 or not re.match(r"^\d+$", cols[0]):
                        continue
                    try:
                        engines = {}
                        for i, nm in enumerate(names):
                            j = 4 + i * 3
                            if j < len(cols):
                                engines[nm] = float(cols[j])
                        self.data = {"engines": engines, "freq": int(cols[1]),
                                     "alive": True, "ts": time.monotonic()}
                    except (ValueError, IndexError):
                        continue
            except Exception:
                pass
            try:
                p.terminate()
            except Exception:
                pass
            time.sleep(3.0)


class _NvtopVramFeed(threading.Thread):
    """nvtop (built with CAP_PERFMON) is the only reader that sees Intel Arc VRAM.
    It is slow to spawn, so it runs in its own thread and the panel takes the last
    value without ever waiting."""
    def __init__(self):
        super().__init__(daemon=True)
        self.by_key = {}      # device_name substring -> (used_mib, total_mib, ts)
        self.stop = False
        # recorded at construction so a panel can say which program is missing instead of
        # printing a bare dash. `which` is cheap and the answer cannot change mid-run.
        self.tool_ok = which("nvtop")
        # `nvtop -s` takes seconds to answer the first time, and during that window an empty
        # by_key is not the same fact as "nvtop does not report this card": saying the
        # second while the first is true prints something false for the first few ticks.
        self.answered = False

    def run(self):
        import json
        if not self.tool_ok:
            return
        while not self.stop:
            try:
                out = subprocess.run(["nvtop", "-s"], capture_output=True, text=True,
                                     timeout=8).stdout
                for g in json.loads(out):
                    nm = g.get("device_name", "")
                    mu, mt = g.get("mem_used"), g.get("mem_total")
                    gu = g.get("gpu_util")               # e.g. "44%"
                    util = None
                    if isinstance(gu, str):
                        try:
                            util = float(gu.rstrip("%").strip())
                        except ValueError:
                            util = None
                    self.by_key[nm] = (
                        int(mu) // 1048576 if mu else None,
                        int(mt) // 1048576 if mt else 0, time.monotonic(), util)
                self.answered = True
            except Exception:
                pass
            time.sleep(2.0)


class IntelGpu:
    vendor = "Intel"

    def __init__(self, card, name, card_index, engine_feed, vram_feed):
        self.card = card
        self.name = name
        self.dev = f"{card}/device"
        self.hw = _hwmon_of(card)
        self.gt = f"{card}/gt/gt0" if os.path.isdir(f"{card}/gt/gt0") else None
        self.card_index = card_index
        self.engine_feed = engine_feed
        self.vram_feed = vram_feed
        self._energy = {"t": 0.0, "j": 0, "w": None}

    def _power(self):
        if not self.hw:
            return None
        j = read_int(f"{self.hw}/energy1_input", -1)
        if j < 0:
            # A counter that stops answering is not a steady load. This returned the last
            # computed wattage with no age check, so a card whose energy attribute became
            # unreadable displayed a frozen number for the rest of the session, styled
            # exactly like a live one. `t` is already the timestamp of the last good
            # counter read, so the age was available all along and simply not consulted,
            # the same defect sane() carried, in the same file, on a different cache.
            if time.monotonic() - self._energy["t"] > _SANE_TTL:
                return None
            return self._energy["w"]
        t = time.monotonic()
        if self._energy["j"] and t > self._energy["t"]:
            dt = t - self._energy["t"]
            if dt > 0.4:
                dj = j - self._energy["j"]
                # A counter that went backwards has wrapped, and clamping the negative
                # delta to zero printed that as "0 W": a fabricated reading, and on screen
                # no different from a card drawing nothing. The CPU path can correct the
                # same event by adding max_energy_range_uj back, because intel-rapl
                # publishes that range. hwmon declares no equivalent for energy1_input, so
                # the wrap cannot be undone here. Keeping the last good figure and
                # re-baselining costs one stale tick instead of one false one, and the
                # tick after it reads correctly again.
                if dj >= 0:
                    self._energy["w"] = dj / dt / 1e6
                self._energy["t"], self._energy["j"] = t, j
        else:
            self._energy["t"], self._energy["j"] = t, j
        return self._energy["w"]

    def sample(self):
        d = {"vendor": "Intel", "name": self.name}
        ef = self.engine_feed.data if self.engine_feed else {}
        if ef.get("alive") and time.monotonic() - ef.get("ts", 0) < 6:
            eng = ef["engines"]
            # utilisation = the busiest engine (RCS render / CCS compute are what LLM work hits)
            d["util"] = max(list(eng.values()) or [0])
            d["engines"] = eng
            d["sclk"] = ef.get("freq") or None
        if self.gt:
            # Not setdefault. The line above inserts "sclk" whenever the engine feed is
            # alive, whatever its frequency column held, None and 0 included, and
            # setdefault only fills a key that is absent, never one that is merely falsy.
            # From that point it was a guaranteed no-op and the sysfs reading below was
            # computed and discarded: with a card holding a good 1350 in sysfs and a feed
            # reporting 0, the sample came out with no clock at all. A key being present
            # is not the same fact as a key having a value.
            if d.get("sclk") is None:
                # rps_act_freq_mhz is the actual frequency, and an idle i915 is power
                # gated at 0: ten reads in three seconds return zero while the panel is
                # polling, and the setpoint files beside it read 350, 600 and 1450 because
                # they describe other things. Four layers used to agree in hiding that
                # reading. A floor of 1 refused it, a trailing `or None` would have killed
                # it even if the floor had let it through, read_int with no default hands
                # back 0 for a file that is not there, and the panel guarded the row on
                # truthiness. The default matters most: without it, absent and gated
                # collapse into the same value, so the floor could not simply be lowered.
                d["sclk"] = sane(f"{self.card}.f",
                                 read_int(f"{self.gt}/rps_act_freq_mhz", None), 0, 4000)
            d["freq_min"] = read_int(f"{self.gt}/rps_RPn_freq_mhz") or None
            d["freq_eff"] = read_int(f"{self.gt}/rps_RP1_freq_mhz") or None
            d["freq_max"] = read_int(f"{self.gt}/rps_RP0_freq_mhz") or None
            d["freq_req"] = read_int(f"{self.gt}/punit_req_freq_mhz") or None
            d["throttle"] = [t for f, t in
                             (("pl1", "PL1 power"), ("pl2", "PL2 power"), ("pl4", "PL4 current"),
                              ("thermal", "thermal"), ("ratl", "RATL avg temp"),
                              ("vr_tdc", "VRM current"), ("vr_thermalert", "VRM thermal"),
                              ("prochot", "prochot"))
                             if read_int(f"{self.gt}/throttle_reason_{f}")]
        st = read(f"{self.card}/power/runtime_status", "")
        d["suspended"] = st == "suspended"
        if self.hw:
            d["temp_main"] = sane(f"{self.card}.t",
                                  read_int(f"{self.hw}/temp1_input") // 1000, 1, 130)
            d["temp"] = {"gpu": d["temp_main"]} if d["temp_main"] is not None else {}
            # A card in zero-fan mode reads 0 RPM, and 0 is a reading, not an absence:
            # recent cards park their fans when cool, so this is the commonest idle state
            # and not an edge case. `or None` reported it as "no sensor", and the panel's
            # guard compounded it by testing truthiness, so the row disappeared entirely,
            # a stopped fan and a card with no tachometer looked exactly alike. The same
            # line stood in the Intel reader; both are fixed, both are covered by a test.
            d["fan_rpm"] = read_int(f"{self.hw}/fan1_input", None)
            _pwm = read_int(f"{self.hw}/pwm1", -1)      # 0–255 duty cycle → percent
            d["fan_pct"] = round(_pwm * 100 / 255) if _pwm >= 0 else None
            d["power"] = self._power()
            d["power_cap"] = read_int(f"{self.hw}/power1_max") // 1000000 or None
        d["pcie"] = pcie_chain(self.dev)
        # VRAM from nvtop if available
        if self.vram_feed:
            mine = norm_name(self.name)
            rows = list(self.vram_feed.by_key.items())
            # identity first; the old vendor-substring test is kept as a fallback for a
            # card whose two sources genuinely disagree on the name (a discrete Arc reads
            # 'DG2 [Arc A770]' from lspci and 'Intel Arc A770 Graphics' from nvtop)
            hit = next((v for nm, v in rows if norm_name(nm) == mine), None)
            if hit is None:
                hit = next((v for nm, v in rows
                            if "Arc" in nm or "DG2" in nm or "Intel" in nm), None)
            if hit is not None:
                used, total, ts, nvutil = hit
                if time.monotonic() - ts < 8:
                    # An integrated GPU has no memory of its own, and the test for that is
                    # the total, not the used figure. An earlier version of this guard
                    # rested on the idea that nvtop reports no used figure for integrated
                    # graphics, which turns out to be false at least some of the time: on a
                    # TigerLake-H iGPU it answers with a real used figure alongside a total
                    # of 33412202496 bytes, which is 31864 MiB and exactly what
                    # /proc/meminfo reports as MemTotal. The guard therefore never fired,
                    # the pair was taken, and the panel drew a half-full VRAM bar whose
                    # denominator was the machine's RAM. The numerator matched nothing in
                    # /proc/meminfo either, so it was a number under a label that did not
                    # describe it.
                    # Comparing the totals is a measurement rather than a guess at the
                    # card's nature: a discrete Arc reports its own 16 GiB against the
                    # machine's RAM total and keeps its bar.
                    if total and total == RAM_TOTAL_MIB:
                        d["vram_shared"] = True
                    elif used is not None and total:
                        d["vram_used"], d["vram_total"] = used, total
                    elif total:
                        # the older signature: a total with no used figure at all
                        d["vram_shared"] = True
                    if d.get("util") is None and nvutil is not None:
                        d["util"] = nvutil       # fallback when intel_gpu_top can't read the PMU
        # Why a field is empty. On Intel the answer differs per field because the sources
        # do: engine load comes from intel_gpu_top with nvtop as a fallback, VRAM only from
        # nvtop, and temperature and power from the card's own hwmon node, which an
        # integrated GPU may simply not have. The reason names the binary and never the
        # package, since the same tools ship as intel-gpu-tools on some distributions and
        # igt-gpu-tools on others while the binary name stays put.
        needs = {}
        _eng = self.engine_feed
        if d.get("util") is None:
            if _eng is not None and not _eng.tool_ok:
                needs["util"] = ("needs intel_gpu_top or nvtop"
                                 if (self.vram_feed and not self.vram_feed.tool_ok)
                                 else "needs intel_gpu_top")
            elif self.vram_feed is not None and self.vram_feed.tool_ok and not self.vram_feed.answered:
                needs["util"] = "waiting for nvtop"
            else:
                needs["util"] = "no engine data from intel_gpu_top"
        if not d.get("vram_total"):
            if d.get("vram_shared"):
                needs["vram"] = "memory is shared with system RAM"
            elif self.vram_feed is not None and not self.vram_feed.tool_ok:
                needs["vram"] = "needs nvtop"
            elif self.vram_feed is not None and not self.vram_feed.answered:
                needs["vram"] = "waiting for nvtop"
            else:
                needs["vram"] = "not reported by nvtop for this card"
        if not self.hw:
            needs["temp"] = needs["power"] = "no hwmon node on this card"
        else:
            # Having the node is not having its files. hwmon is a directory of optional
            # entries, and the check above only covered the case where the whole node is
            # absent. On an Arc A770 the temperature reads fine, so the node is plainly
            # there, while power stays empty because that card exposes no energy1_input
            # for the derivative to work on. A field left empty for an unexplained reason
            # is exactly what this mechanism exists to prevent, and it survived here in
            # the shape the check did not cover: partial hardware rather than missing
            # hardware.
            if d.get("power") is None:
                needs["power"] = "no energy counter (energy1_input) on this card"
            if not d.get("temp"):
                needs["temp"] = "no temperature input on this hwmon node"
        if needs:
            d["needs"] = needs
        return d


# ----------------------------------------------------------------- NVIDIA GPUs
# NVIDIA does not expose the useful counters in sysfs; nvidia-smi is the source.
# One background query per second feeds every NVIDIA card at once.
_NVSMI_FIELDS = ("index", "name", "utilization.gpu", "utilization.memory",
                 "memory.used", "memory.total", "temperature.gpu", "power.draw",
                 "power.limit", "clocks.sm", "clocks.mem")

# Per-process memory, which fdinfo does not carry on NVIDIA. The DRM readers below look
# for drm-memory-vram / drm-memory-gtt, which amdgpu and i915 export and the NVIDIA driver
# does not, so every CUDA process reads as a dash. Across three CUDA servers there were 21
# open file descriptors to the nvidia device and no fdinfo file carrying the counter, while
# nvidia-smi reported real figures for the same pids. nvidia-smi already runs once a second
# here for the card-level stats, so this costs one more query on a thread that is already
# awake. Keyed by pid string, which is what walking /proc gives, and stamped, because a
# value from a process that has since exited is not a current value.
_NV_PROC_MEM = {}


class _LlamaFeed(threading.Thread):
    """llama.cpp is read over HTTP, and that read does not belong on the draw path.
    Every other reader in this file is either instant (sysfs, /proc) or already threaded
    (_IntelEngineFeed, _NvtopVramFeed, _NvidiaFeed); the llama probe alone blocked the
    key/redraw loop for up to servers × endpoints × timeout, which is why its numbers
    lagged behind every other stat on screen while the rest kept ticking once a second.
    MEASURED 2026-08-25: :8181 answered NOTHING for the 78 s of a CPU prefill (three 20 s
    timeouts back to back), so the panel could not have been kept live from the draw
    loop at any timeout setting. Here a silent server costs the interface nothing: the
    loop reads whatever snapshot is on hand and never waits for it."""
    def __init__(self, port=None):
        super().__init__(daemon=True)
        self.port = port
        self.data = []
        self.at = 0.0
        self.stop = False

    def run(self):
        while not self.stop:
            try:
                self.data = sample_llama_fleet(self.port)
                self.at = time.monotonic()
            except Exception:
                pass
            time.sleep(0.4)


class _NvidiaFeed(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.by_index = {}
        self.stop = False
        # recorded at construction so a panel can say which program is missing instead of
        # printing a bare dash. `which` is cheap and the answer cannot change mid-run.
        self.tool_ok = which("nvidia-smi")

    def run(self):
        if not self.tool_ok:
            return
        query = "--query-gpu=" + ",".join(_NVSMI_FIELDS)
        while not self.stop:
            try:
                out = subprocess.run(
                    ["nvidia-smi", query, "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5).stdout
                for line in out.strip().splitlines():
                    c = [x.strip() for x in line.split(",")]
                    if len(c) < len(_NVSMI_FIELDS):
                        continue
                    def num(x):
                        try:
                            return float(x)
                        except ValueError:
                            return None
                    self.by_index[int(c[0])] = {
                        "name": c[1], "util": num(c[2]), "mem_util": num(c[3]),
                        "vram_used": num(c[4]), "vram_total": num(c[5]),
                        "temp_main": num(c[6]), "power": num(c[7]), "power_cap": num(c[8]),
                        "sclk": num(c[9]), "mclk": num(c[10]), "ts": time.monotonic()}
            except Exception:
                pass
            # second query: memory per compute process. Separate from the one above because
            # it is a different table with a different key (pid, not card index), and folding
            # them would make one failing take the other down with it.
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5).stdout
                now = time.monotonic()
                for line in out.strip().splitlines():
                    c = [x.strip() for x in line.split(",")]
                    if len(c) < 2:
                        continue
                    try:
                        _NV_PROC_MEM[c[0]] = (int(float(c[1])), now)
                    except ValueError:
                        continue
                # drop entries for processes that have exited, or the dict grows for the
                # whole run. The panel already ignores them by age; this only bounds memory
                for pid in [k for k, (_m, t) in _NV_PROC_MEM.items() if now - t > 60]:
                    _NV_PROC_MEM.pop(pid, None)
            except Exception:
                pass
            time.sleep(1.0)


class NvidiaGpu:
    vendor = "NVIDIA"

    def __init__(self, name, index, feed):
        self.name = name
        self.index = index
        self.feed = feed

    def sample(self):
        d = {"vendor": "NVIDIA", "name": self.name}
        f = self.feed.by_index.get(self.index)
        if f and time.monotonic() - f.get("ts", 0) < 6:
            d.update({k: f.get(k) for k in
                      ("util", "mem_util", "vram_used", "vram_total", "temp_main",
                       "power", "power_cap", "sclk", "mclk")})
            d["temp"] = {"gpu": d.get("temp_main")} if d.get("temp_main") is not None else {}
        else:
            # NVIDIA exposes none of this in sysfs, so nvidia-smi is the only source there
            # is and its absence takes out every field at once. Saying so beats five dashes
            # that each leave the reader to guess whether the card is idle or unread.
            why = ("needs nvidia-smi" if not self.feed.tool_ok
                   else "nvidia-smi returned nothing for this card")
            d["needs"] = {f: why for f in ("util", "vram", "temp", "power", "clocks")}
        return d


# ------------------------------------------------------------- GPU discovery
def discover_gpus():
    """Enumerate every render node under /sys/class/drm and build the right kind of
    monitor for each driver. NVIDIA cards are correlated to nvidia-smi by index."""
    gpus, feeds = [], {}
    intel_vram = None
    amd_power = None
    nvidia_feed = None
    nvidia_seen = 0
    for card in sorted(glob.glob("/sys/class/drm/card[0-9]*")):
        if "-" in os.path.basename(card):        # connector, not a card
            continue
        dev = f"{card}/device"
        drv_link = f"{dev}/driver"
        if not os.path.exists(drv_link):
            continue
        driver = os.path.basename(os.path.realpath(drv_link))
        pci_addr = os.path.basename(os.path.realpath(dev))
        vendor_id = read(f"{dev}/vendor", "")
        name = gpu_product_name(dev, pci_addr, vendor_id)
        idx = int(re.search(r"card(\d+)", card).group(1))
        g = None
        if driver == "amdgpu":
            if amd_power is None:
                amd_power = _AmdPowerFeed([])
                feeds["amdpower"] = amd_power
            g = AmdGpu(card, name, amd_power)
            if g.hw:
                amd_power.hwmons.append(g.hw)
                amd_power._acc[g.hw] = [0.0, 0]
        elif driver in ("i915", "xe"):
            if intel_vram is None:
                intel_vram = _NvtopVramFeed()
                feeds["nvtop"] = intel_vram
            ef = _IntelEngineFeed(idx)
            feeds[f"intel{idx}"] = ef
            g = IntelGpu(card, name, idx, ef, intel_vram)
        elif driver in ("nvidia", "nvidia-drm"):
            if nvidia_feed is None:
                nvidia_feed = _NvidiaFeed()
                feeds["nvidia"] = nvidia_feed
            g = NvidiaGpu(name, nvidia_seen, nvidia_feed)
            nvidia_seen += 1
        if g is not None:
            g.pci_addr = pci_addr
            gpus.append(g)
    # label each card with the Vulkan device index llama.cpp would assign it
    vk = vulkan_device_map()
    for g in gpus:
        i = vk.get(getattr(g, "pci_addr", None))
        g.backend_dev = f"Vulkan{i}" if i is not None else None
    return gpus, feeds


# --------------------------------------------------------------------- the CPU
_CPU = {"tot": 0, "idle": 0, "util": None}
_CPU_E = {"t": 0.0, "j": 0, "w": None}


def _cpu_hwmon():
    for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        if read(f"{h}/name") in ("k10temp", "coretemp", "zenpower"):
            return h
    return None


def _rapl_package():
    for d in sorted(glob.glob("/sys/class/powercap/intel-rapl:*")):
        if (read(f"{d}/name") or "").startswith("package") and os.path.isfile(f"{d}/energy_uj"):
            return d
    return None


HW_CPU = _cpu_hwmon()
# preferred CPU temperature label: the control/package sensor
T_CPU = None
if HW_CPU:
    for f in sorted(glob.glob(f"{HW_CPU}/temp*_label")):
        if (read(f) or "") in ("Tctl", "Tdie", "Package id 0", "Tccd1"):
            T_CPU = os.path.basename(f).replace("_label", "")
            break
    if not T_CPU:
        g = sorted(glob.glob(f"{HW_CPU}/temp*_input"))
        T_CPU = os.path.basename(g[0]).replace("_input", "") if g else None
RAPL_CPU = _rapl_package()
RAPL_MAX = read_int(f"{RAPL_CPU}/max_energy_range_uj", 0) if RAPL_CPU else 0

# every temperature the CPU sensor exposes (Tctl, Tccd1, Tccd2, Package, Core N...)
CPU_TEMPS = {}
if HW_CPU:
    for f in sorted(glob.glob(f"{HW_CPU}/temp*_label")):
        CPU_TEMPS[read(f) or os.path.basename(f)] = os.path.basename(f).replace("_label", "")

CPU_NAME = ""
NCPU = 0
for _r in (read("/proc/cpuinfo", "") or "").splitlines():
    if _r.lower().startswith("model name") and not CPU_NAME:
        CPU_NAME = re.sub(r"\s+\d+-Core Processor$", "", _r.split(":", 1)[1].strip())
    if _r.startswith("processor"):
        NCPU += 1


def cpu_sample():
    la = (read("/proc/loadavg", "0 0 0") or "0 0 0").split()
    d = {"name": CPU_NAME, "ncpu": NCPU, "util": _CPU["util"], "temp": None,
         "temps": {}, "freq": None, "power": None, "rapl_present": RAPL_CPU is not None,
         "load": la[:3], "loadavg": la[0] if la else "0"}
    if HW_CPU:
        for label, key in CPU_TEMPS.items():
            d["temps"][label] = sane(f"cpu.{label}",
                                     read_int(f"{HW_CPU}/{key}_input") // 1000, 1, 130)
    try:
        c = [int(x) for x in (read("/proc/stat", "") or "").splitlines()[0].split()[1:]]
        tot, idle = sum(c), c[3] + (c[4] if len(c) > 4 else 0)
        dt, di = tot - _CPU["tot"], idle - _CPU["idle"]
        if _CPU["tot"] and dt > 0:
            _CPU["util"] = max(0.0, min(100.0, 100.0 * (dt - di) / dt))
        _CPU["tot"], _CPU["idle"] = tot, idle
        d["util"] = _CPU["util"]
    except Exception:
        pass
    if HW_CPU and T_CPU:
        d["temp"] = sane("cpu.t", read_int(f"{HW_CPU}/{T_CPU}_input") // 1000, 1, 130)
    try:
        mhz = [float(r.split(":")[1]) for r in (read("/proc/cpuinfo", "") or "").splitlines()
               if r.lower().startswith("cpu mhz")]
        if mhz:
            d["freq"] = int(sum(mhz) / len(mhz))
    except Exception:
        pass
    if RAPL_CPU:
        j = read_int(f"{RAPL_CPU}/energy_uj", -1)
        if j >= 0:
            t = time.monotonic()
            if _CPU_E["j"] and t > _CPU_E["t"]:
                dt = t - _CPU_E["t"]
                if dt > 0.4:
                    dj = j - _CPU_E["j"]
                    if dj < 0 and RAPL_MAX:
                        dj += RAPL_MAX
                    _CPU_E["w"] = max(0.0, dj / dt / 1e6)
                    _CPU_E["t"], _CPU_E["j"] = t, j
            else:
                _CPU_E["t"], _CPU_E["j"] = t, j
        # unconditional until now: the line ran whether or not the counter had been read
        # this tick, so an unreadable RAPL node froze the CPU wattage forever. Same age
        # check as the GPU path above and as sane(), from the timestamp already kept here.
        d["power"] = (_CPU_E["w"]
                      if time.monotonic() - _CPU_E["t"] <= _SANE_TTL else None)
    return d


# ------------------------------------------------------------------- memory
def mem_sample():
    m = {}
    for r in (read("/proc/meminfo", "") or "").splitlines():
        c = r.split()
        if len(c) >= 2 and c[0].endswith(":"):
            try:
                m[c[0][:-1]] = int(c[1]) // 1024
            except ValueError:
                pass
    d = {"free": m.get("MemAvailable", 0), "total": m.get("MemTotal", 0),
         "cached": m.get("Cached", 0), "buffers": m.get("Buffers", 0),
         "committed": m.get("Committed_AS", 0), "dirty": m.get("Dirty", 0),
         "shmem": m.get("Shmem", 0)}
    # swap split by destination: zram stays compressed in RAM, a swapfile leaves it
    zram_used = zram_total = disk_used = disk_total = 0
    for r in (read("/proc/swaps", "") or "").splitlines()[1:]:
        c = r.split()
        if len(c) < 4:
            continue
        used, total = int(c[3]) // 1024, int(c[2]) // 1024
        if "zram" in c[0]:
            zram_used += used; zram_total += total
        else:
            disk_used += used; disk_total += total
    d["swap_used"], d["swap_total"] = zram_used + disk_used, zram_total + disk_total
    d["zram_swap"], d["disk_swap"], d["disk_swap_total"] = zram_used, disk_used, disk_total
    # how much RAM zram actually holds those pages in (compressed)
    z_orig = z_compr = 0
    for z in glob.glob("/sys/block/zram*/mm_stat"):
        c = (read(z, "") or "").split()
        if len(c) >= 2:
            try:
                z_orig += int(c[0]) // 1048576
                z_compr += int(c[1]) // 1048576
            except ValueError:
                pass
    d["zram_orig"], d["zram_compr"] = z_orig, z_compr
    d["zram_ratio"] = (z_orig / z_compr) if z_compr else 0
    return d


# MemTotal does not change for the life of a boot, so it is read once, and it is read
# through mem_sample() rather than through a second parser of /proc/meminfo, a second
# parser is a second place the same number can drift. It exists because it is the only
# honest way to tell an integrated GPU from a discrete one: not the vendor (Arc is Intel
# and discrete), not the name, but the measurable fact that the "VRAM total" a helper
# reports for the card is the machine's RAM. A 0 here means unreadable, and 0 never
# equals a real total, so the comparison simply never fires.
RAM_TOTAL_MIB = mem_sample().get("total") or 0


# ------------------------------------------------------------------- disks
# Paths are module constants so the tests can point them at a fake tree.
SYS_BLOCK = "/sys/block"
SYS_CLASS_BLOCK = "/sys/class/block"
PROC_DISKSTATS = "/proc/diskstats"
PROC_MOUNTS = "/proc/mounts"
# Real storage only. tmpfs, overlay, squashfs, proc and the like hold no data a model
# server reads, and listing them buries the two numbers that matter: whether the model
# drive is busy and whether a filesystem is about to fill.
_REAL_FS = {"ext2", "ext3", "ext4", "xfs", "btrfs", "f2fs", "vfat", "exfat", "ntfs", "ntfs3",
            "zfs", "bcachefs", "fuseblk"}
_NET_FS = {"nfs", "nfs4", "cifs", "smb3", "9p", "fuse.sshfs"}
_disk_prev = {}                         # name -> (monotonic, sect_r, sect_w, reads, writes, io_ms)
_disk = {"last": None}                  # the latest disk_sample(), for draw() and the dashboard


def _is_physical(name):
    """A whole drive, not a partition and not a virtual layer. Device-mapper (LVM, LUKS,
    thin pools) and md are views onto drives; counting their I/O beside the drive's own
    would show every byte twice."""
    return not name.startswith(("loop", "ram", "zram", "dm-", "md", "sr", "fd", "nbd"))


def _disk_of(dev, depth=0):
    """The physical drive(s) under a block device: a partition maps to its parent, a
    device-mapper or md device to its slaves, recursively. An LVM volume on an LVM thin
    pool sits several layers above the NVMe it lives on."""
    p = f"{SYS_CLASS_BLOCK}/{dev}"
    if depth > 8 or not os.path.exists(p):
        return set()
    if os.path.exists(f"{p}/partition"):
        return {os.path.basename(os.path.dirname(os.path.realpath(p)))}
    slaves = glob.glob(f"{p}/slaves/*")
    if slaves:
        out = set()
        for sl in slaves:
            out |= _disk_of(os.path.basename(sl), depth + 1)
        return out
    return {dev} if _is_physical(dev) else set()


def _disk_temp(name):
    """Drive temperature and its critical limit in C, or (None, None). NVMe publishes it on
    the controller's hwmon, SATA through the drivetemp driver when it is loaded."""
    for h in glob.glob(f"{SYS_BLOCK}/{name}/device/hwmon*/temp1_input") + \
            glob.glob(f"{SYS_BLOCK}/{name}/device/device/hwmon/hwmon*/temp1_input"):
        t = read_int(h, None)
        if t is None:
            continue
        crit = read_int(h.replace("temp1_input", "temp1_crit"), None)
        return t // 1000, (crit // 1000 if crit else None)
    return None, None


def disk_sample():
    """Every physical drive with its I/O over the last interval, and every real filesystem
    with its space and the drive(s) it lives on.

    Rates come from /proc/diskstats deltas, so the first sample has none: a rate needs two
    points, and printing 0 MB/s for "not measured yet" is the zero this program refuses to
    invent. busy is the share of wall time the device had I/O in flight (io_ticks), which
    on NVMe reads high long before the drive is saturated, so it is a "doing something"
    meter and the MB/s and IOPS beside it are the load."""
    now = time.monotonic()
    stats = {}
    for line in (read(PROC_DISKSTATS, "") or "").splitlines():
        c = line.split()
        if len(c) >= 13:
            try:
                stats[c[2]] = (int(c[3]), int(c[5]), int(c[7]), int(c[9]), int(c[12]))
            except ValueError:
                continue
    disks = []
    for path in sorted(glob.glob(f"{SYS_BLOCK}/*")):
        name = os.path.basename(path)
        if not _is_physical(name) or name not in stats:
            continue
        size = read_int(f"{path}/size", 0) * 512
        if not size:
            continue                        # an empty card reader slot, an absent medium
        reads, sect_r, writes, sect_w, io_ms = stats[name]
        model = (read(f"{path}/device/model", "") or "").strip() or name
        temp, crit = _disk_temp(name)
        d = {"name": name, "model": model, "size": size,
             "rotational": read(f"{path}/queue/rotational", "0").strip() == "1",
             "temp": temp, "temp_crit": crit,
             "read_mbs": None, "write_mbs": None, "read_iops": None, "write_iops": None,
             "busy": None, "read_total": sect_r * 512, "write_total": sect_w * 512}
        prev = _disk_prev.get(name)
        if prev and now > prev[0] and sect_r >= prev[1] and sect_w >= prev[2]:
            dt = now - prev[0]
            d["read_mbs"] = (sect_r - prev[1]) * 512 / dt / 1e6
            d["write_mbs"] = (sect_w - prev[2]) * 512 / dt / 1e6
            d["read_iops"] = (reads - prev[3]) / dt
            d["write_iops"] = (writes - prev[4]) / dt
            d["busy"] = min(100.0, max(0.0, (io_ms - prev[5]) / (dt * 1000.0) * 100.0))
        _disk_prev[name] = (now, sect_r, sect_w, reads, writes, io_ms)
        disks.append(d)
    models = {d["name"]: d["model"] for d in disks}
    fs, seen = [], set()
    for line in (read(PROC_MOUNTS, "") or "").splitlines():
        c = line.split()
        if len(c) < 3:
            continue
        src, target, fstype = c[0], c[1].replace("\\040", " "), c[2]
        net = fstype in _NET_FS
        if fstype not in _REAL_FS and not net:
            continue
        if src in seen:                     # a bind mount of something already listed
            continue
        seen.add(src)
        try:
            st = os.statvfs(target)
        except OSError:
            continue
        total = st.f_blocks * st.f_frsize
        if not total:
            continue
        used = (st.f_blocks - st.f_bfree) * st.f_frsize
        # /dev/mapper/vg-lv and /dev/disk/by-* are symlinks to the kernel name, which _disk_of reads;
        # a network source (host:/export) is not a path at all
        on = sorted(_disk_of(os.path.basename(os.path.realpath(src)))) if src.startswith("/") else []
        fs.append({"mount": target, "source": src, "fstype": fstype, "total": total,
                   "used": used, "avail": st.f_bavail * st.f_frsize,
                   # as df computes it: of what non-root users can use, the root-reserved blocks aside
                   "used_pct": 100.0 * used / max(1, used + st.f_bavail * st.f_frsize), "network": net,
                   "disks": on, "on": ", ".join(models.get(x, x) for x in on) or None})
    return {"disks": disks, "fs": fs}


def _gib(b):
    return "—" if b is None else f"{b / 1073741824:.0f}" if b >= 10 * 1073741824 else f"{b / 1073741824:.1f}"


# ----------------------------------------------------- llama.cpp server probe
def _port_of(cmd):
    """The --port a llama-server was started with (default 8080)."""
    for i, a in enumerate(cmd):
        if a == "--port" and i + 1 < len(cmd):
            return cmd[i + 1]
    return "8080"


def _host_of(cmd):
    """The --host it binds to, normalised to an address reachable from here."""
    for i, a in enumerate(cmd):
        if a == "--host" and i + 1 < len(cmd):
            return "127.0.0.1" if cmd[i + 1] in ("0.0.0.0", "::") else cmd[i + 1]
    return "127.0.0.1"


def discover_llama_servers():
    """Every running llama-server that serves a model directly, keyed by the port it
    listens on, read from the process list, so a server is found on ANY port and ALL
    of them are found when several run at once, with nothing to configure.

    A router (--models-dir / --models-preset) is NOT returned: it is a proxy that
    forwards to per-model children and does not answer /metrics, /slots or /props
    the way a model server does. Its /metrics needs a ?model= query and /props
    reports model_path=none, and --api-key makes its endpoints answer 401 when the
    probe's key lookup is empty for a tick, spamming the router's own log. The
    children it spawns are the real servers and are discovered on their own ports."""
    out, seen = [], set()
    for p in glob.glob("/proc/[0-9]*"):
        if (read(f"{p}/comm", "") or "") != "llama-server":
            continue
        cmd = [c for c in (read(f"{p}/cmdline", "") or "").split("\x00") if c]
        if "--models-dir" in cmd or "--models-preset" in cmd:
            continue
        port = _port_of(cmd)
        if port in seen:
            continue
        seen.add(port)
        model = ""
        if "-m" in cmd:
            try:
                model = os.path.basename(cmd[cmd.index("-m") + 1]).replace(".gguf", "")
            except IndexError:
                pass
        executable = os.path.basename(cmd[0]) if cmd else "llama-server"
        flavor = "llama.cpp" if executable == "llama-server" else executable
        out.append({"pid": os.path.basename(p), "port": port,
                    "host": _host_of(cmd), "model_hint": model, "flavor": flavor})
    for srv in (discover_vllm_servers() + discover_radiance_servers()
                + discover_tharel_servers()):
        if srv["port"] not in seen:
            seen.add(srv["port"])
            out.append(srv)
    return sorted(out, key=lambda s: s["port"])


# ------------------------------------------------------------ vLLM server probe
def _is_vllm(comm, cmd):
    """The API server of a vLLM deployment, and only that process. `vllm serve` renames
    its process to `vllm`; the engine core and the tensor-parallel workers rename
    themselves `VLLM::EngineCore` and `VLLM::Worker_TP0`, answer no HTTP and must not be
    probed. The older module entry point keeps `python3` as its name, so it is matched
    by argument instead."""
    if comm == "vllm" and "serve" in cmd:
        return True
    return "vllm.entrypoints.openai.api_server" in cmd


def vllm_from_cmd(cmd, pid="?"):
    """Server entry for a vLLM command line: port, model, host. Split from the /proc walk
    so a command line that no process is running can be read. vLLM's default port is
    8000, not llama.cpp's 8080, and its model is a positional argument after `serve`
    (or --model on the module entry point), where --served-model-name is what the API
    reports and so what the panel should call it."""
    flags = dict(_parse_cmdline_flags(cmd))
    port = str(flags.get("--port") or "8000")
    host = flags.get("--host")
    host = "127.0.0.1" if (not isinstance(host, str) or host in ("0.0.0.0", "::")) else host
    model = flags.get("--served-model-name") or flags.get("--model")
    if not isinstance(model, str):
        model = ""
        if "serve" in cmd:
            i = cmd.index("serve")
            if i + 1 < len(cmd) and not cmd[i + 1].startswith("-"):
                model = cmd[i + 1]
    return {"pid": str(pid), "port": port, "host": host, "flavor": "vLLM", "kind": "vllm",
            "model_hint": os.path.basename(model.rstrip("/"))}


def discover_vllm_servers():
    """Every vLLM API server, from the process list like llama-server.

    A vLLM in a container is still in the host's process list, so it is found the same
    way, but its port is the one INSIDE the container. That is right for host networking
    and for the usual `-p 8000:8000`, and wrong when the host port differs, which no
    unprivileged reader can see (it is in Docker's config, not in /proc). For that case,
    and for a server on another machine, LLAMAGPUTOP_VLLM takes a comma list of
    host:port entries, which are probed whether or not a process is found."""
    out, seen = [], set()
    for p in glob.glob("/proc/[0-9]*"):
        comm = read(f"{p}/comm", "") or ""
        if comm not in ("vllm", "python", "python3") and not comm.startswith("python3."):
            continue
        cmd = [c for c in (read(f"{p}/cmdline", "") or "").split("\x00") if c]
        if not _is_vllm(comm, cmd):
            continue
        srv = vllm_from_cmd(cmd, os.path.basename(p))
        if srv["port"] not in seen:
            seen.add(srv["port"])
            out.append(srv)
    for ent in (os.environ.get("LLAMAGPUTOP_VLLM") or "").split(","):
        ent = ent.strip()
        if not ent:
            continue
        host, _, port = ent.rpartition(":")
        if port.isdigit() and port not in seen:
            seen.add(port)
            out.append({"pid": "?", "port": port, "host": host or "127.0.0.1",
                        "flavor": "vLLM", "kind": "vllm", "model_hint": ""})
    return out


# ------------------------------------------------------------ radiance server probe
def _is_radiance(comm, cmd):
    """The radiance server process. In a container the host's process list also carries
    the init wrapper (`docker-init -- radiance --model ...`), whose command line looks
    the same but whose name is not `radiance`, so the name decides. Radiance 1.x was
    started with its model on the command line (`--model`); 2.0 takes nothing but a YAML
    file (`--config`, "the server binary takes no other flags", docs/MULTIMODEL.md 4.1),
    so either one marks the server. Without the second half a 2.0 server dropped out of
    discovery entirely: no panel, no endpoint row, and nothing on screen saying why."""
    return comm == "radiance" and ("--model" in cmd or "--config" in cmd)


def _yaml_scalar(tok):
    """One YAML scalar, the way radiance's own loader reads the plain ones: quotes
    stripped, true/false as booleans, integers and floats as numbers, `null`/`~`/empty
    as None (absent, not zero), everything else verbatim. Flow sequences `[a, b]` become
    lists; a flow mapping `{...}` stays its text, since nothing here reads inside one
    (the fleet keys `flex` and `park` are shown as written)."""
    t = tok.strip()
    if t in ("", "~", "null", "Null", "NULL"):
        return None
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        return t[1:-1]
    if t in ("true", "True", "TRUE"):
        return True
    if t in ("false", "False", "FALSE"):
        return False
    if t.startswith("[") and t.endswith("]"):
        inner = t[1:-1].strip()
        return [_yaml_scalar(x) for x in inner.split(",")] if inner else []
    for conv in (int, float):
        try:
            return conv(t)
        except ValueError:
            pass
    return t


def _yaml_strip_comment(line):
    """The line without a trailing `# comment`. A `#` inside quotes is text, and so is one
    not preceded by whitespace (`a#b` is a plain scalar in YAML), so only ` #` outside
    quotes starts a comment."""
    q = None
    for i, ch in enumerate(line):
        if q:
            if ch == q:
                q = None
        elif ch in "\"'":
            q = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i]
    return line


def _mini_yaml(text):
    """The block-mapping subset of YAML that a radiance configuration is written in, read
    with the standard library only (the program's rule: no dependencies, so no PyYAML).

    Supported: nested `key: value` mappings by indentation, comments, quoted and plain
    scalars, flow lists, and `- item` sequences of scalars. Not supported, and not used by
    radiance's configuration: anchors, multi-line strings, block sequences of mappings.
    A line this reader does not understand is skipped rather than guessed at, so a
    configuration that uses something exotic loses that one key, never the server.
    Returns {} for unreadable text, which callers treat as "nothing known"."""
    root = {}
    stack = [(-1, root)]                   # (indent, container)
    pending = None                         # (indent, parent dict, key) awaiting a block
    for raw in (text or "").splitlines():
        line = _yaml_strip_comment(raw).rstrip()
        if not line.strip() or line.lstrip().startswith(("---", "...")):
            continue
        indent = len(line) - len(line.lstrip(" "))
        body = line.strip()
        if pending is not None:
            p_indent, p_parent, p_key = pending
            pending = None
            if indent > p_indent:
                child = [] if body.startswith("- ") or body == "-" else {}
                p_parent[p_key] = child
                stack.append((p_indent, child))
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        cont = stack[-1][1]
        if body.startswith("- ") or body == "-":
            if isinstance(cont, list):
                cont.append(_yaml_scalar(body[1:]))
            continue
        if not isinstance(cont, dict):
            continue
        key, sep, val = body.partition(":")
        if not sep or (val and not val.startswith((" ", "\t"))):
            continue                       # not `key: value` (a URL-ish scalar, say)
        key = _yaml_scalar(key)
        if not isinstance(key, str):
            key = str(key)
        if val.strip() == "":
            cont[key] = None               # a block follows, or the value is empty
            pending = (indent, cont, key)
        else:
            cont[key] = _yaml_scalar(val)
    return root


_RADIANCE_CFG_CACHE = {}
_RADIANCE_CFG_TTL = 10.0


def _radiance_config(pid, cmd):
    """The parsed YAML configuration a radiance 2 server was started with, or {} for a 1.x
    server (no --config) and for a file that cannot be read.

    The path on the command line is the CONTAINER's path (/etc/radiance/radiance.yaml
    under the published compose files). From the host that file is reachable through
    /proc/<pid>/root, the process's own root, which works for the same user that can
    already read its cmdline (radiance runs as the host user under its compose files).
    The bare path is the fallback for a server run straight on the host.

    Cached per pid for a few seconds: the panel asks several times a tick, and a SIGHUP
    reload changes the file, which a short TTL picks up without a restart here."""
    flags = dict(_parse_cmdline_flags(cmd or []))
    path = flags.get("--config")
    if not isinstance(path, str):
        return {}
    key = (str(pid), path)
    hit = _RADIANCE_CFG_CACHE.get(key)
    if hit and time.monotonic() - hit[1] < _RADIANCE_CFG_TTL:
        return hit[0]
    text = None
    for cand in ((f"/proc/{pid}/root{path}",) if str(pid).isdigit() else ()) + (path,):
        text = read(cand, None)
        if text:
            break
    cfg = _mini_yaml(text) if text else {}
    if not isinstance(cfg, dict):
        cfg = {}
    # A miss is not cached, for the reason api_key_for gives: a server mid-restart.
    if cfg:
        _RADIANCE_CFG_CACHE[key] = (cfg, time.monotonic())
    return cfg


def _radiance_models(cfg):
    """The configuration's model entries, in file order: {name: merged keys}, each entry's
    own keys over `defaults:` (the merge radiance documents, "a model's own keys win")."""
    models = cfg.get("models") if isinstance(cfg, dict) else None
    if not isinstance(models, dict):
        return {}
    base = cfg.get("defaults") if isinstance(cfg.get("defaults"), dict) else {}
    return {name: {**base, **(entry if isinstance(entry, dict) else {})}
            for name, entry in models.items()}


def _radiance_api_key(pid, cfg):
    """The API key a radiance 2 server checks: `server.api-key` when the file carries it,
    else the environment variable `server.api-key-env` names, read from the process's own
    environment (the published compose files pass the key that way precisely so it is not
    written into the configuration). None when neither can be read."""
    srv = cfg.get("server") if isinstance(cfg.get("server"), dict) else {}
    if isinstance(srv.get("api-key"), str):
        return srv["api-key"]
    var = srv.get("api-key-env")
    if isinstance(var, str) and str(pid).isdigit():
        for kv in (read(f"/proc/{pid}/environ", "") or "").split("\x00"):
            name, sep, val = kv.partition("=")
            if sep and name == var:
                return val
    return None


def radiance_argv_from_config(cfg, model=None, pid="?"):
    """A radiance 2 configuration as the radiance 1.x command line it replaces, for one
    model: `--host`/`--port`/`--api-key` from `server:`, and every key of the chosen entry
    (over `defaults:`) as `--key=value`, which is literally the 2.0 rule ("every former flag
    is a YAML key with the same name and no leading dashes"). The entry name goes in as
    --served-model-name, since 2.0 dropped that flag and made the name the model id.

    Everything downstream that reads a radiance command line (the config panel's groups,
    the context, the speculation depth, the API key) then works unchanged for both major
    versions, instead of growing a second reader per field.

    `model` picks the entry; None, or a name the file does not have, takes the first one.
    Returns [] when the configuration names no models."""
    models = _radiance_models(cfg)
    if not models:
        return []
    name = model if model in models else next(iter(models))
    srv = cfg.get("server") if isinstance(cfg.get("server"), dict) else {}
    argv = ["radiance"]
    if srv.get("host") is not None:
        argv.append(f"--host={srv['host']}")
    argv.append(f"--port={srv.get('port') if srv.get('port') is not None else 8000}")
    key = _radiance_api_key(pid, cfg)
    if key is not None:
        argv.append(f"--api-key={key}")
    argv.append(f"--served-model-name={name}")
    for k, v in models[name].items():
        if v is None or v is False:
            continue                       # unset, or a switch turned off: not on a command line
        if v is True:
            argv.append(f"--{k}")
        elif isinstance(v, list):
            argv.append(f"--{k}={','.join(str(x) for x in v)}")
        else:
            argv.append(f"--{k}={v}")
    return argv


def radiance_from_cmd(cmd, pid="?"):
    """Server entry for a radiance command line. radiance's default port is 8000 like
    vLLM's; `--host ::` is how the published compose files bind both stacks, and is
    probed on loopback. The model is a .rad container path unless --served-model-name
    renames it, which is what /v1/models and the metrics then report.

    A radiance 2 server (`--config`) is one process serving several models; its port and
    host come from the configuration's `server:` section, and the hint lists every entry,
    since which of them is on the cards is a live fact the probe reads, not a launch one."""
    flags = dict(_parse_cmdline_flags(cmd))
    hint = None
    if "--model" not in flags and isinstance(flags.get("--config"), str):
        cfg = _radiance_config(pid, cmd)
        srv = cfg.get("server") if isinstance(cfg.get("server"), dict) else {}
        flags = {"--port": srv.get("port"), "--host": srv.get("host")}
        hint = ", ".join(_radiance_models(cfg))
    port = str(flags.get("--port") or "8000")
    host = flags.get("--host")
    host = "127.0.0.1" if (not isinstance(host, str) or host in ("0.0.0.0", "::", "[::]")) else host
    if hint is None:
        model = flags.get("--served-model-name") or flags.get("--model")
        hint = os.path.basename(model.rstrip("/")).replace(".rad", "") if isinstance(model, str) else ""
    return {"pid": str(pid), "port": port, "host": host, "flavor": "radiance",
            "kind": "radiance", "model_hint": hint}


def _radiance_procs():
    for p in glob.glob("/proc/[0-9]*"):
        comm = read(f"{p}/comm", "") or ""
        if comm != "radiance":
            continue
        cmd = [c for c in (read(f"{p}/cmdline", "") or "").split("\x00") if c]
        if _is_radiance(comm, cmd):
            yield os.path.basename(p), cmd


def discover_radiance_servers():
    """Every radiance server, from the process list. Its port is the one it binds, which
    is the host's own port under host networking, the way its compose files run it."""
    out, seen = [], set()
    for pid, cmd in _radiance_procs():
        srv = radiance_from_cmd(cmd, pid)
        if srv["port"] not in seen:
            seen.add(srv["port"])
            out.append(srv)
    return out


def _radiance_cmd_for_port(port, model=None):
    """The command line of the radiance server on `port`. For a 2.0 server that is the
    equivalent 1.x command line of one of its models (radiance_argv_from_config): `model`
    when the caller knows which one is on the cards (the probe does), else the one
    resident right now by its unauthenticated /health, else the file's first entry."""
    for pid, cmd in _radiance_procs():
        if radiance_from_cmd(cmd, pid)["port"] != str(port):
            continue
        if "--model" in cmd or "--config" not in cmd:
            return cmd
        cfg = _radiance_config(pid, cmd)
        if model is None:
            srv = radiance_from_cmd(cmd, pid)
            resident = _radiance_resident(srv["host"], srv["port"])
            model = resident[0] if resident else None
        return radiance_argv_from_config(cfg, model, pid) or cmd
    return None


_RADIANCE_HEALTH_CACHE = {}
_RADIANCE_HEALTH_TTL = 3.0


def _radiance_fleet_states(health):
    """{model: state} from a radiance 2 /health body ({"models": {...}}), or None for a
    1.x body (one model, no states) and for anything unreadable."""
    try:
        js = json.loads(health) if isinstance(health, str) else health
    except ValueError:
        return None
    models = js.get("models") if isinstance(js, dict) else None
    if not isinstance(models, dict):
        return None
    return {str(k): str(v) for k, v in models.items()}


def _radiance_resident(host, port):
    """Names of the models resident on the cards of the radiance 2 server at host:port,
    in the server's order, from /health (which needs no key). [] when none is resident or
    the server does not answer; cached for a few seconds."""
    key = (host, str(port))
    hit = _RADIANCE_HEALTH_CACHE.get(key)
    if hit and time.monotonic() - hit[1] < _RADIANCE_HEALTH_TTL:
        return hit[0]
    try:
        import urllib.request
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=1.0) as r:
            states = _radiance_fleet_states(r.read().decode("utf-8", "replace"))
    except Exception:
        states = None
    names = [n for n, s in (states or {}).items() if s == "resident"]
    _RADIANCE_HEALTH_CACHE[key] = (names, time.monotonic())
    return names


def radiance_spec_from_cmd(cmd):
    """(method, head, depth) of radiance's speculative decoding. The drafter is merged
    into the container at convert time (--draft-model is not implemented), so the head is
    always the container's own; --num-speculative-tokens 0 turns it off, and leaving it
    unset is `auto`, the drafter's own operating point."""
    flags = dict(_parse_cmdline_flags(cmd or []))
    n = flags.get("--num-speculative-tokens")
    if isinstance(n, str) and n.strip() == "0":
        return None, None, None
    return "mtp", "in container", (n if isinstance(n, str) else "auto")


def _vllm_cmd_for_port(port):
    for p in glob.glob("/proc/[0-9]*"):
        comm = read(f"{p}/comm", "") or ""
        if comm not in ("vllm", "python", "python3") and not comm.startswith("python3."):
            continue
        cmd = [c for c in (read(f"{p}/cmdline", "") or "").split("\x00") if c]
        if _is_vllm(comm, cmd) and vllm_from_cmd(cmd)["port"] == str(port):
            return cmd
    return None


def vllm_spec_from_cmd(cmd):
    """(method, head, n-max) of a vLLM server's speculative decoding, from
    --speculative-config (JSON) or the older separate flags. A draft model is named by
    its basename; MTP with no model is the head inside the checkpoint."""
    flags = dict(_parse_cmdline_flags(cmd or []))
    cfg = {}
    raw = flags.get("--speculative-config") or flags.get("--speculative_config")
    if isinstance(raw, str):
        try:
            cfg = json.loads(raw)
        except ValueError:
            cfg = {}
    method = cfg.get("method")
    model = cfg.get("model") or flags.get("--speculative-model")
    n = cfg.get("num_speculative_tokens") or flags.get("--num-speculative-tokens")
    if not method and not model:
        return None, None, None
    if not isinstance(model, str):
        model = None
    head = os.path.basename(model.rstrip("/")) if model else (
        "native (in model)" if method and "mtp" in method else
        "prompt lookup" if method in ("ngram", "ngram_gpu") else None)
    return method or "draft", head, (str(n) if n is not None else None)


# ------------------------------------------------------------ Tharel server probe
def _is_tharel(comm, cmd):
    """The Tharel server process. The same binary also runs `eval`, `quantize` and the
    GPU benchmarks, which answer no HTTP, so the command decides. In a container the
    host's process list carries a `docker-init` or `docker run` with a similar command
    line, and their names are not `tharel`."""
    return comm == "tharel" and cmd[1:2] == ["serve"]


def _tharel_procs():
    for p in glob.glob("/proc/[0-9]*"):
        comm = read(f"{p}/comm", "") or ""
        if comm != "tharel":
            continue
        cmd = [c for c in (read(f"{p}/cmdline", "") or "").split("\x00") if c]
        if _is_tharel(comm, cmd):
            yield os.path.basename(p), cmd


def tharel_from_cmd(cmd, pid="?"):
    """Server entry for a Tharel command line. Its defaults are port 8000 and loopback.
    The model is --name, else the model folder, which in a container is often just the
    mount point; /v1/models has the served name once the server answers."""
    flags = dict(_parse_cmdline_flags(cmd))
    port = str(flags.get("--port") or "8000")
    host = flags.get("--host")
    if not isinstance(host, str) or host == "0.0.0.0":
        host = "127.0.0.1"
    elif ":" in host:                  # IPv6 needs brackets in a URL
        host = "[::1]" if host == "::" else f"[{host}]"
    model = flags.get("--name") or flags.get("--model")
    return {"pid": str(pid), "port": port, "host": host, "flavor": "Tharel", "kind": "tharel",
            "model_hint": os.path.basename(model.rstrip("/")) if isinstance(model, str) else ""}


def discover_tharel_servers():
    """Every Tharel server, from the process list. As for vLLM, a container's port is
    the one inside it, which is the host's own under --network host."""
    out, seen = [], set()
    for pid, cmd in _tharel_procs():
        srv = tharel_from_cmd(cmd, pid)
        if srv["port"] not in seen:
            seen.add(srv["port"])
            out.append(srv)
    return out


def _tharel_proc_for_port(port):
    for pid, cmd in _tharel_procs():
        if tharel_from_cmd(cmd)["port"] == str(port):
            return pid, cmd
    return None, None


def _tharel_api_key(pid):
    """Tharel takes its key from THAREL_API_KEY only, never from the command line, so it
    is read from the process's environment. None when there is none, and when the
    process belongs to another user: then LLAMAGPUTOP_API_KEY is the way."""
    for kv in (read(f"/proc/{pid}/environ", "") or "").split("\x00"):
        name, sep, val = kv.partition("=")
        if sep and name == "THAREL_API_KEY" and val:
            return val
    return None


def tharel_saved_format(cmd, pid="?"):
    """The weight format a Tharel server runs, for the time before /metrics says it:
    --format, else the `quantization_config` of a folder that `tharel quantize` wrote,
    else w8a8. The folder is the container's path, read through the process's own root.
    None when its config.json cannot be read."""
    flags = dict(_parse_cmdline_flags(cmd))
    if isinstance(flags.get("--format"), str):
        return flags["--format"]
    model = flags.get("--model")
    if not isinstance(model, str):
        return None
    path = os.path.join(model, "config.json")
    roots = [f"/proc/{pid}/root{path}"] if str(pid).isdigit() and path.startswith("/") else []
    for cand in roots + [path]:
        try:
            cfg = json.loads(read(cand, "") or "")
        except ValueError:
            continue
        if not isinstance(cfg, dict):
            continue
        q = cfg.get("quantization_config")
        if not q:
            return "w8a8"
        if isinstance(q, dict) and q.get("quant_method") == "tharel":
            return q.get("format")
        return None
    return None


_PROM_LINE = re.compile(r'^([A-Za-z_:][\w:]*)(?:\{(.*)\})?\s+(\S+)')
_PROM_LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def prom_parse(text):
    """Prometheus text exposition to {name: [(labels, value), ...]}. vLLM labels every
    series (engine, model_name, position, ...), which the llama.cpp parser, splitting
    on the first space, would have kept inside the name."""
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        mt = _PROM_LINE.match(line)
        if not mt:
            continue
        try:
            v = float(mt.group(3))
        except ValueError:
            continue
        labels = dict(_PROM_LABEL.findall(mt.group(2) or ""))
        out.setdefault(mt.group(1), []).append((labels, v))
    return out


def llama_spec_from_cmdline(port=None):
    """Which speculative head a server uses, read from its command line, no endpoint
    reports it. -md absent with an mtp type means the head is native. With `port`
    given, only the server on that port is inspected."""
    for p in glob.glob("/proc/[0-9]*"):
        if (read(f"{p}/comm", "") or "") != "llama-server":
            continue
        cmd = (read(f"{p}/cmdline", "") or "").split("\x00")
        if port is not None and _port_of([c for c in cmd if c]) != str(port):
            continue
        typ = head = nmax = None
        if "--spec-type" in cmd:
            try:
                typ = cmd[cmd.index("--spec-type") + 1]
            except IndexError:
                pass
        for flag in ("-md", "--model-draft", "--spec-draft-model"):
            if flag in cmd:
                try:
                    head = os.path.basename(cmd[cmd.index(flag) + 1]).replace(".gguf", "")
                    break
                except IndexError:
                    pass
        # Same aliases as the config panel, and they used to differ. This list carried
        # `-n-max`, which is not a llama.cpp flag at all: dead code holding the place of
        # the real ones, while the panel's `speculative` group knew `--draft-max` and
        # `--draft`. Two readers of one flag with two lists is a divergence that ages
        # badly: the panel would show the value and this line would not. Checked against
        # llama.cpp's own arg.cpp: `--spec-draft-n-max` is the live flag, and
        # `--draft` / `--draft-n` / `--draft-max` were removed upstream (they now abort
        # with "use --spec-draft-n-max"). The removed ones are kept on purpose, because a
        # server running an older build still carries them on its command line.
        for flag in ("--spec-draft-n-max", "--draft-max", "--draft-n", "--draft"):
            if flag in cmd:
                try:
                    nmax = cmd[cmd.index(flag) + 1]
                    break
                except IndexError:
                    pass
        return typ, head, nmax
    return None, None, None


def llama_ctx_from_cmdline(port=None):
    """The context a server was ALLOCATED, read from its -c. The authoritative source for
    the total, and the reason it is not derived instead: multiplying the per-slot context
    from /slots by total_slots is right on one build and wrong on another. MEASURED
    2026-08-25 across the four servers here, :7795 (-c 12288 -np 2) reports 6144 a slot,
    so per×slots recovers 12288 and agrees; :7797 (-c 4096, --reranking) reports 4096 a
    slot across FOUR slots, so the same arithmetic invents 16384 for a server that
    allocated 4096. The command line does not need the inference."""
    for p in glob.glob("/proc/[0-9]*"):
        if (read(f"{p}/comm", "") or "") != "llama-server":
            continue
        cmd = [c for c in (read(f"{p}/cmdline", "") or "").split("\x00") if c]
        if port is not None and _port_of(cmd) != str(port):
            continue
        for flag in ("-c", "--ctx-size"):
            if flag in cmd:
                try:
                    return int(cmd[cmd.index(flag) + 1])
                except (IndexError, ValueError):
                    return None
        return None
    return None


def llama_devices_from_cmdline(port=None):
    """The GPU backend devices a server was told to run on (-dev / --device), e.g.
    ['Vulkan0', 'Vulkan1']. An empty list means the flag was absent, which in llama.cpp
    means 'use every available device'. Read at runtime from the process, named after
    nothing: it just returns whatever labels the command line carries. Used to charge a
    server's energy line to the cards IT actually uses, not the whole box."""
    for p in glob.glob("/proc/[0-9]*"):
        if (read(f"{p}/comm", "") or "") != "llama-server":
            continue
        cmd = [c for c in (read(f"{p}/cmdline", "") or "").split("\x00") if c]
        if port is not None and _port_of(cmd) != str(port):
            continue
        for flag in ("-dev", "--device"):
            if flag in cmd:
                try:
                    return [x for x in cmd[cmd.index(flag) + 1].split(",") if x and x != "none"]
                except IndexError:
                    return []
        return []
    return []


# Every flag llama-server accepts, grouped for reading. This list is the order and the
# labels; it is not the filter. Whatever it does not name still reaches the panel through
# the "other" group below, computed as the complement of what these entries consumed. That
# inversion is the whole point: the previous version showed a hardcoded subset, so a run
# started with --dry-multiplier, --pooling, --jinja or --load-mode simply had no line
# anywhere, and nothing said so: across four servers only six to eight settings appeared
# out of the fifteen to eighteen flags actually passed. A curated list also ages against
# llama.cpp, since every flag added upstream stays invisible until someone edits this
# file, which is the same defect one release later.
_LLAMA_FLAG_GROUPS = (
    ("loading", (
        ("model", ("-m", "--model")), ("alias", ("-a", "--alias")),
        ("ctx", ("-c", "--ctx-size")),
        ("ngl", ("-ngl", "--gpu-layers", "--n-gpu-layers")),
        ("split", ("-sm", "--split-mode")), ("tensor-split", ("-ts", "--tensor-split")),
        ("devices", ("-dev", "--device")), ("main-gpu", ("-mg", "--main-gpu")),
        ("rpc", ("--rpc",)),
        ("flash-attn", ("-fa", "--flash-attn")),
        ("threads", ("-t", "--threads")), ("threads-batch", ("-tb", "--threads-batch")),
        ("batch", ("-b", "--batch-size")), ("ubatch", ("-ub", "--ubatch-size")),
        ("slots", ("-np", "--parallel")),
        ("mmap", ("--no-mmap", "--mmap")), ("mlock", ("--mlock",)),
        # the label of a negating switch is the concept, never the flag: "no-warmup off"
        # says warmup is on, which is the opposite of what --no-warmup did
        ("load-mode", ("--load-mode",)), ("warmup", ("--no-warmup", "--warmup")),
        ("numa", ("--numa",)),
        ("override-tensor", ("-ot", "--override-tensor")),
        ("override-kv", ("--override-kv",)),
        ("lora", ("--lora", "--lora-scaled")),
        ("control-vector", ("--control-vector", "--control-vector-scaled")),
        ("rope", ("--rope-scaling", "--rope-freq-base", "--rope-freq-scale")),
        ("yarn", ("--yarn-orig-ctx", "--yarn-ext-factor", "--yarn-attn-factor",
                  "--yarn-beta-slow", "--yarn-beta-fast")),
    )),
    ("cache", (
        ("kv k", ("-ctk", "--cache-type-k")), ("kv v", ("-ctv", "--cache-type-v")),
        ("cache-ram", ("--cache-ram",)), ("kv-unified", ("--kv-unified", "-kvu")),
        ("cache-reuse", ("--cache-reuse",)), ("defrag", ("-dt", "--defrag-thold")),
        ("context-shift", ("--context-shift", "--no-context-shift")),
        ("cont-batching", ("-cb", "--cont-batching", "--no-cont-batching")),
        ("keep", ("--keep",)), ("swa-full", ("--swa-full",)),
    )),
    ("sampling", (
        ("temp", ("--temp", "--temperature")),
        ("dynatemp", ("--dynatemp-range", "--dynatemp-exp")),
        ("top-k", ("--top-k",)), ("top-p", ("--top-p",)), ("min-p", ("--min-p",)),
        ("typical", ("--typical", "--typical-p")), ("top-nsigma", ("--top-nsigma",)),
        ("xtc", ("--xtc-probability", "--xtc-threshold")),
        ("repeat", ("--repeat-penalty",)), ("repeat-last-n", ("--repeat-last-n",)),
        ("presence", ("--presence-penalty",)), ("frequency", ("--frequency-penalty",)),
        # DRY (Do not Repeat Yourself), the repetition sampler that works on n-grams
        # instead of a flat token penalty. Five separate flags, none of which had a line.
        ("dry-multiplier", ("--dry-multiplier",)), ("dry-base", ("--dry-base",)),
        ("dry-allowed-length", ("--dry-allowed-length",)),
        ("dry-penalty-last-n", ("--dry-penalty-last-n",)),
        ("dry-breaker", ("--dry-sequence-breaker",)),
        ("mirostat", ("--mirostat",)), ("mirostat-lr", ("--mirostat-lr",)),
        ("mirostat-ent", ("--mirostat-ent",)),
        ("seed", ("-s", "--seed")), ("samplers", ("--samplers", "--sampling-seq")),
        ("ignore-eos", ("--ignore-eos",)), ("logit-bias", ("-l", "--logit-bias")),
        ("grammar", ("--grammar", "--grammar-file")), ("json-schema", ("-j", "--json-schema")),
        ("n-predict", ("-n", "--predict", "--n-predict")),
    )),
    ("reasoning", (
        ("format", ("--reasoning-format",)), ("budget", ("--reasoning-budget",)),
        ("effort", ("--reasoning-effort",)),
        ("jinja", ("--jinja",)),
        ("chat-template", ("--chat-template", "--chat-template-file")),
    )),
    ("role", (
        ("pooling", ("--pooling",)),
        ("embedding", ("--embedding", "--embeddings")),
        ("reranking", ("--reranking", "--rerank")),
    )),
    ("speculative", (
        ("type", ("--spec-type",)),
        ("head", ("-md", "--model-draft", "--spec-draft-model")),
        # --draft/--draft-n/--draft-max were removed upstream in favour of the first;
        # kept for older builds, and deliberately identical to llama_spec_from_cmdline
        ("n-max", ("--spec-draft-n-max", "--draft-max", "--draft-n", "--draft")),
        ("n-min", ("--spec-draft-n-min", "--draft-min")),
        # p-min is the adaptive cut-off: the draft stops proposing once its own
        # confidence drops below it (default 0.00 = never cut). One of the biggest,
        # most-tuned knobs: it reshapes the acceptance curve.
        ("p-min", ("--spec-draft-p-min", "--draft-p-min")),
        ("p-split", ("--spec-draft-p-split", "--draft-p-split")),
        ("draft-dev", ("-devd", "--device-draft")),
        ("draft-kv k", ("-ctkd", "--cache-type-k-draft", "--spec-draft-type-k")),
        ("draft-kv v", ("-ctvd", "--cache-type-v-draft", "--spec-draft-type-v")),
        ("draft-ngl", ("-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft")),
        ("draft-ctx", ("-cd", "--ctx-size-draft")),
    )),
    ("server", (
        ("host", ("--host",)), ("port", ("--port",)), ("path", ("--path",)),
        ("api-key", ("--api-key", "--api-key-file")),
        ("threads-http", ("--threads-http",)), ("timeout", ("-to", "--timeout")),
        ("metrics", ("--metrics",)), ("slots endpoint", ("--slots", "--no-slots")),
        ("props", ("--props",)), ("webui", ("--no-webui",)),
        ("ssl", ("--ssl-key-file", "--ssl-cert-file")),
    )),
)

# Values that must never be painted on a screen someone may screenshot. The tool is meant
# to be run in front of other people and its README carries a panel dump.
_SECRET_FLAGS = ("--api-key",)


def _mask(flag, value):
    if isinstance(value, str) and value and any(flag == s for s in _SECRET_FLAGS):
        return "•" * 8 + f" ({len(value)} chars)"
    return value


def _parse_cmdline_flags(cmd):
    """Command line to an ordered list of (flag, value) pairs, value True for a bare
    switch. A token starting with '-' is a NEW FLAG only when it is not a number: the
    previous parser had no such test, so `-np -1` read as a bare switch and the panel
    printed `slots on` for a server running with automatic parallelism (measured on
    :7799). `-1`, `-0.05` and `-1e-3` are values; `-np` and `--top-k` are flags."""
    def is_flag(tok):
        if not tok.startswith("-"):
            return False
        try:
            float(tok)
        except ValueError:
            return True
        return False

    out, i = [], 0
    while i < len(cmd):
        a = cmd[i]
        # `--flag=value` is one token carrying both. vLLM's argparse accepts it and a
        # compose file tends to use it; without the split `--port=8000` read as a bare
        # switch named "port=8000" and the probe could not find the port or the key.
        # Only for a long flag: a llama.cpp value such as `-ot blk=CPU` is its own token.
        if a.startswith("--") and "=" in a:
            flag, _, val = a.partition("=")
            out.append((flag, val)); i += 1
            continue
        if is_flag(a):
            if i + 1 < len(cmd) and not is_flag(cmd[i + 1]):
                out.append((a, cmd[i + 1])); i += 2
            else:
                out.append((a, True)); i += 1
        else:
            i += 1
    return out


_API_KEY_CACHE = {}
_API_KEY_TTL = 30.0


def _cmd_for_port(port):
    """The argv of the llama-server, vLLM, radiance or Tharel server listening on `port`,
    or None."""
    for p in glob.glob("/proc/[0-9]*"):
        if (read(f"{p}/comm", "") or "") != "llama-server":
            continue
        cmd = [c for c in (read(f"{p}/cmdline", "") or "").split("\x00") if c]
        if cmd and _port_of(cmd) == str(port):
            return cmd
    return (_vllm_cmd_for_port(port) or _radiance_cmd_for_port(port)
            or _tharel_proc_for_port(port)[1])


def api_key_for(port):
    """The API key a local llama-server was started with, so the probe can authenticate.

    A server started with --api-key answers 401 to /metrics, /slots and /props, and an
    unauthenticated probe cannot tell "unauthorized" from "endpoint disabled": a
    key-protected server therefore read as one started without --metrics, its panel
    showed dashes with the wrong reason beside them, and every poll wrote a warning to
    that server's own log (measured on :8080, ~15 lines a second with the web dashboard
    running).

    The key is already on the server's command line, which this program reads anyway to
    build the config panel and masks before display, so the same source authenticates
    the probe. Nothing new is exposed: /proc/<pid>/cmdline is readable here only because
    the server runs as this user, and the key never reaches the screen unmasked.

    Cached per port with a short TTL so a server restarted under a different key is
    picked up without a scan of /proc on every request. LLAMAGPUTOP_API_KEY overrides,
    for a server whose command line cannot be read (another user's process) or one
    reached over the network.
    """
    env = os.environ.get("LLAMAGPUTOP_API_KEY")
    if env:
        return env
    port = str(port)
    hit = _API_KEY_CACHE.get(port)
    if hit and time.monotonic() - hit[1] < _API_KEY_TTL:
        return hit[0]
    key = None
    cmd = _cmd_for_port(port)
    if cmd:
        for flag, val in _parse_cmdline_flags(cmd):
            if flag == "--api-key" and isinstance(val, str):
                key = val
                break
            if flag == "--api-key-file" and isinstance(val, str):
                lines = (read(val, "") or "").strip().splitlines()
                key = lines[0].strip() if lines else None
                break
    if key is None and cmd and os.path.basename(cmd[0]) == "tharel":
        pid, _cmd = _tharel_proc_for_port(port)
        key = _tharel_api_key(pid) if pid else None
    # A miss is not cached: the process may simply not be up yet (a server
    # restarting), and pinning None for the TTL would make the probe hammer it
    # with unauthenticated 401s until the cache expired. Only a found key is
    # worth remembering; a miss is re-checked on the next tick.
    if key is not None:
        _API_KEY_CACHE[port] = (key, time.monotonic())
    return key


def llama_settings_from_cmdline(port=None):
    """The active server configuration, read from its command line and organized by theme.
    EVERY flag it was launched with appears: the themed groups above give the known ones a
    label and a place, and anything they do not name lands in `other`, verbatim, so a flag
    this file has never heard of is still on screen. Nothing that was left at its default
    appears (it is not on the command line). With `port` given, only that server is read.

    NOTE ON THE SAMPLING GROUP, because the word is narrower than it looks: what is here is
    the server's DEFAULT, applied only when a request does not carry its own. A client that
    sends temperature or repeat_penalty in the request body overrides it, and the panel
    cannot see that from /proc, the live values are in the slot, not the command line."""
    for p in glob.glob("/proc/[0-9]*"):
        if (read(f"{p}/comm", "") or "") != "llama-server":
            continue
        cmd = [c for c in (read(f"{p}/cmdline", "") or "").split("\x00") if c]
        if port is not None and _port_of(cmd) != str(port):
            continue
        return settings_from_cmd(cmd)
    if port is not None:
        cmd = _vllm_cmd_for_port(port)
        if cmd:
            return vllm_settings_from_cmd(cmd)
        cmd = _radiance_cmd_for_port(port)
        if cmd:
            return settings_from_cmd(cmd, _RADIANCE_FLAG_GROUPS)
        cmd = _tharel_proc_for_port(port)[1]
        if cmd:
            return settings_from_cmd(cmd, _THAREL_FLAG_GROUPS)
    return None


# Tharel's `serve` options (src/main.rs), grouped the same way.
_THAREL_FLAG_GROUPS = (
    ("loading", (
        ("model", ("--model",)), ("served-name", ("--name",)),
        ("backend", ("--backend",)), ("format", ("--format",)),
        ("device", ("--device",)), ("kernels", ("--kernels",)),
    )),
    ("cache", (
        ("type", ("--cache",)), ("context", ("--context",)), ("cache-gib", ("--cache-gib",)),
    )),
    ("server", (
        ("host", ("--host",)), ("port", ("--port",)),
    )),
)

# vLLM's flags, grouped the same way and with the same rule: this is an ordering, not a
# filter, and anything it does not name lands in "other".
_VLLM_FLAG_GROUPS = (
    ("loading", (
        ("model", ("--model",)), ("served-name", ("--served-model-name",)),
        ("quantization", ("--quantization", "-q")), ("dtype", ("--dtype",)),
        ("tensor-parallel", ("--tensor-parallel-size", "-tp")),
        ("pipeline-parallel", ("--pipeline-parallel-size", "-pp")),
        ("data-parallel", ("--data-parallel-size", "-dp")),
        ("max-model-len", ("--max-model-len",)),
        ("gpu-mem-util", ("--gpu-memory-utilization",)),
        ("attention", ("--attention-backend",)),
        ("language-only", ("--language-model-only",)),
        ("trust-remote-code", ("--trust-remote-code",)),
        ("compilation", ("--compilation-config", "-O")),
        ("eager", ("--enforce-eager",)),
    )),
    ("cache", (
        ("kv dtype", ("--kv-cache-dtype",)), ("kv memory", ("--kv-cache-memory",)),
        ("prefix-caching", ("--enable-prefix-caching", "--no-enable-prefix-caching")),
        ("mamba-cache", ("--mamba-cache-mode",)), ("block-size", ("--block-size",)),
        ("cpu-offload", ("--cpu-offload-gb",)), ("swap", ("--swap-space",)),
    )),
    ("scheduling", (
        ("max-seqs", ("--max-num-seqs",)),
        ("batched-tokens", ("--max-num-batched-tokens",)),
        ("chunked-prefill", ("--enable-chunked-prefill", "--no-enable-chunked-prefill")),
        ("async", ("--async-scheduling", "--no-async-scheduling")),
    )),
    ("reasoning", (
        ("parser", ("--reasoning-parser",)),
        ("tool-parser", ("--tool-call-parser",)),
        ("auto-tool", ("--enable-auto-tool-choice",)),
        ("chat-template", ("--chat-template",)),
        ("generation-config", ("--generation-config", "--override-generation-config")),
    )),
    ("speculative", (
        ("config", ("--speculative-config",)),
    )),
    ("server", (
        ("host", ("--host",)), ("port", ("--port",)),
        ("api-key", ("--api-key",)),
    )),
)


# radiance's flags, same rule: an ordering, not a filter. Its pools are budgeted
# explicitly (the engine never re-optimises them quietly), so the memory group is the one
# to read when a number moves.
_RADIANCE_FLAG_GROUPS = (
    ("loading", (
        ("model", ("--model",)), ("served-as", ("--served-model-name",)),
        ("context", ("--max-model-len",)), ("kv-dtype", ("--kv-cache-dtype",)),
        ("vision", ("--mm-max-patches",)), ("template", ("--override-chat-template",)),
    )),
    ("parallel", (
        ("tp", ("--tp",)), ("wire", ("--tp-wire",)), ("wire-min", ("--tp-wire-min-kb",)),
        ("p2p", ("--p2p",)), ("kernels", ("--kernels",)),
    )),
    ("memory", (
        ("placement", ("--placement",)), ("expert/cache", ("--expert-vs-cache-ratio",)),
        ("host-pool", ("--host-pool-mib",)), ("headroom", ("--gpu-headroom-mib",)),
        ("vram-weights", ("--vram-weights-mib",)), ("vram-kv", ("--vram-kv-mib",)),
        ("disk-tier", ("--weights-disk-tier",)), ("pinned", ("--deterministic",)),
    )),
    ("scheduling", (
        ("max-seqs", ("--max-num-seqs",)), ("max-batched", ("--max-num-batched-tokens",)),
        ("queue", ("--max-queued-requests",)),
    )),
    ("prefix cache", (
        ("host", ("--prefix-cache-mib", "--prefix-cache-host-mib",)), ("ttl", ("--prefix-cache-ttl",)),
        ("disk", ("--prefix-cache-disk-mib",)),
        ("dir", ("--prefix-cache-dir",)), ("off", ("--no-prefix-cache",)),
        ("ckpt-every", ("--checkpoint-interval",)), ("ckpt-slots", ("--checkpoint-slots",)),
        ("ckpt-policy", ("--checkpoint-policy",)),
    )),
    ("speculative", (
        ("depth", ("--num-speculative-tokens",)),
    )),
    ("sampling", (
        ("reasoning", ("--reasoning-effort",)), ("temp", ("--temp",)), ("top-k", ("--top-k",)),
        ("top-p", ("--top-p",)), ("min-p", ("--min-p",)),
        ("presence", ("--presence-penalty",)), ("repetition", ("--repetition-penalty",)),
        ("max-tokens", ("--default-max-tokens",)), ("template-kwargs", ("--chat-template-kwargs",)),
    )),
    # radiance 2's fleet keys: how the model shares the cards with the configuration's
    # other entries (docs/MULTIMODEL.md 8). Only ever present for a 2.0 server.
    ("fleet", (
        ("priority", ("--priority",)), ("pin", ("--pin",)), ("idle-ttl", ("--ttl",)),
        ("park", ("--park",)), ("flex", ("--flex",)), ("aliases", ("--aliases",)),
    )),
    ("server", (
        ("host", ("--host",)), ("port", ("--port",)), ("api-key", ("--api-key",)),
    )),
)


def vllm_settings_from_cmd(cmd):
    """The config panel for a vLLM command line. The model is a positional argument
    after `serve`, which the flag parser skips, so it is handed over as --model."""
    cmd = list(cmd)
    if "serve" in cmd:
        i = cmd.index("serve")
        if i + 1 < len(cmd) and not cmd[i + 1].startswith("-"):
            cmd[i + 1:i + 2] = ["--model", cmd[i + 1]]
    return settings_from_cmd(cmd, _VLLM_FLAG_GROUPS)


def settings_from_cmd(cmd, groups=None):
    """The grouping itself, split out from the /proc walk so it can be exercised on a
    command line that no process is running, including flags this build has never seen."""
    pairs = _parse_cmdline_flags(cmd)
    base = lambda v: os.path.basename(v.rstrip("/")).replace(".gguf", "") if isinstance(v, str) else v
    used = set()                       # indices of pairs a themed entry claimed
    out = {}
    for group, entries in (groups or _LLAMA_FLAG_GROUPS):
        rows = []
        for label, aliases in entries:
            hits = [(k, (flag, val)) for k, (flag, val) in enumerate(pairs)
                    if flag in aliases]
            if not hits:
                continue
            shown = []
            for k, (flag, val) in hits:
                used.add(k)
                v = _mask(flag, val)
                if label in ("model", "head") or flag in ("--lora", "--lora-scaled",
                                                          "--control-vector"):
                    v = base(v)
                # a negating switch says what it turns off, so print the flag itself
                # rather than a bare "on" that reads as the opposite
                if v is True:
                    v = "off" if flag.startswith("--no-") else "on"
                shown.append(str(v))
            rows.append((label, " ".join(shown)))
        if rows:
            out[group] = rows
    # The complement, and it is what makes this list an ordering instead of a filter
    leftover = [(flag, val) for k, (flag, val) in enumerate(pairs) if k not in used]
    if leftover:
        out["other"] = [(flag.lstrip("-"),
                         ("on" if val is True else str(_mask(flag, val))))
                        for flag, val in leftover]
    return out


# File capabilities put a binary in "secureexec" mode, which the kernel marks
# non-dumpable; from then on its fdinfo/maps need CAP_SYS_PTRACE and the per-process
# memory becomes unreadable. That is the usual reason a llama process shows dashes.
_CAP_NAMES = {14: "cap_ipc_lock", 19: "cap_sys_ptrace", 21: "cap_sys_admin",
              23: "cap_sys_nice", 24: "cap_sys_resource", 38: "cap_perfmon", 39: "cap_bpf"}


def _capabilities(status):
    for r in status.splitlines():
        if r.startswith("CapPrm:"):
            try:
                b = int(r.split()[1], 16)
            except (IndexError, ValueError):
                return []
            return [_CAP_NAMES.get(i, f"cap {i}") for i in range(64) if b >> i & 1]
    return []


def _nv_proc_fill(v):
    """Last resort for a process whose DRM counters were not readable: NVIDIA's own view.
    Only tried when fdinfo gave nothing AND the process holds a descriptor on the nvidia
    device, so it never invents a card for a CPU-only server.

    THE SOURCE IS RECORDED, not blended, because the two do not answer the same question.
    fdinfo splits device memory from the host-side GTT spill, which is the whole point of
    this panel; nvidia-smi reports one figure for memory ON THE CARD and does not split it.
    So `gtt` is set to None, UNKNOWN, instead of staying 0, because a 0 here reads as
    "nothing spilled" about a thing nobody measured. That is the same defect this file
    already fixed on prefill speed, one field along."""
    if v["read"] or not v["gpu_accel"]:
        return v
    mem = _NV_PROC_MEM.get(v["pid"])
    if mem and time.monotonic() - mem[1] < 6:
        v["vram"], v["gtt"], v["read"], v["vram_src"] = mem[0], None, True, "nvidia-smi"
    return v


def llama_processes():
    """Every llama.cpp process, with its resident memory and, read straight from
    fdinfo, how much of it is on the card (VRAM) versus spilled into host memory
    (GTT), which is the read-via-PCIe overflow that quietly tanks tokens/s. NVIDIA does
    not export those DRM counters at all, so there is a documented fallback to nvidia-smi
    (see _nv_proc_fill) that carries its own, narrower, meaning."""
    out = []
    for p in glob.glob("/proc/[0-9]*"):
        name = read(f"{p}/comm", "") or ""
        # vLLM is several processes: the `vllm` API server, `VLLM::EngineCore`, and one
        # `VLLM::Worker_TPn` per GPU, and it is the workers that hold the VRAM
        if not (name.startswith("llama-") or name in ("vllm", "radiance", "tharel")
                or name.startswith("VLLM::")):
            continue
        v = {"pid": os.path.basename(p), "name": name, "rss": 0, "model": "",
             "vram": 0, "gtt": 0, "read": False, "caps": [], "error": None, "gpu_accel": False,
             "vram_src": None, "uid": None}
        status = read(f"{p}/status", "") or ""
        for r in status.splitlines():
            if r.startswith("VmRSS:"):
                v["rss"] = int(r.split()[1]) // 1024
            elif r.startswith("Uid:"):
                try:
                    v["uid"] = int(r.split()[1])
                except (IndexError, ValueError):
                    pass
        cmd = (read(f"{p}/cmdline", "") or "").split("\x00")
        if name == "vllm":
            v["model"] = vllm_from_cmd([c for c in cmd if c])["model_hint"]
        elif name == "tharel":
            v["model"] = tharel_from_cmd([c for c in cmd if c])["model_hint"]
        elif name == "radiance":
            # the pid, so a 2.0 server's configuration is read through its own /proc root
            v["model"] = radiance_from_cmd([c for c in cmd if c], os.path.basename(p))["model_hint"]
        elif "-m" in cmd:
            try:
                v["model"] = os.path.basename(cmd[cmd.index("-m") + 1]).replace(".gguf", "")
            except IndexError:
                pass
        try:
            fds = os.listdir(f"{p}/fd")
            for fd in fds:
                try:
                    target = os.readlink(f"{p}/fd/{fd}")
                    if "nvidia" in target or "renderD" in target:
                        v["gpu_accel"] = True
                        break
                except OSError:
                    pass
        except OSError:
            pass
        try:
            files = os.listdir(f"{p}/fdinfo")
        except OSError:
            v["caps"] = _capabilities(status)
            v["error"] = "oserror"
            out.append(_nv_proc_fill(v))
            continue
        for f in files:
            t = read(f"{p}/fdinfo/{f}", "") or ""
            if "drm-memory-vram" not in t and "drm-memory-local" not in t:
                continue
            for r in t.splitlines():
                if ":" not in r:
                    continue
                k, _, rest = r.partition(":")
                m = re.search(r"(\d+)", rest)
                if not m:
                    continue
                kb = int(m.group(1))
                k_strip = k.strip()
                if k_strip in ("drm-memory-vram", "drm-memory-local"):
                    v["vram"] = kb // 1024
                elif k_strip in ("drm-memory-gtt", "drm-memory-system"):
                    v["gtt"] = kb // 1024
            v["read"] = True
            break
        out.append(_nv_proc_fill(v))
    return sorted(out, key=lambda x: -x["rss"])


class LlamaProbe:
    """Reads a llama.cpp server: /metrics for the cumulative counters (t/s, KV,
    speculative acceptance), /slots for the live phase, /props for the model. The
    counters only advance when a request finishes, so the live phase comes from
    /slots. Speed histories are kept per model and reset when the model changes."""
    def __init__(self, port="8080", host="127.0.0.1"):
        self.port = port
        self.host = host or "127.0.0.1"
        self.state = {"alive": False}
        self.cnt = {}
        # None means not measurable and is drawn as a dash with the reason. 0.0 would be
        # a claim ("this server prefills at zero tokens a second") that no source ever
        # made, and with /metrics off, which is the default, that claim was the only
        # thing the prefill field ever showed.
        self.tg = self.pp = None
        self.tg_last = self.pp_last = None   # rate of the last COMPLETED request
        # Time to first token of the last completed request, in seconds, as the server
        # timed it. It was already being computed and discarded: pp_last is prompt tokens
        # over prompt seconds, and that denominator is the wait before the first token.
        # Timing it here instead, by watching /slots, would carry the poll interval as its
        # error bar (0.4 s on a 1.94 s prefill is 20%), manufacturing precision when the
        # exact figure is already in hand, which is the defect this file fixed on prefill
        # speed. `_ttft_slots` records how many slots were working over that interval,
        # because with two the counters advanced for two requests and the sum is not a TTFT.
        self.ttft_last = None
        self._ttft_slots = 0
        # Request latency for the endpoints table. llama.cpp keeps no latency histogram, so a
        # request's latency is its prompt seconds plus its predicted seconds, taken on the
        # tick its counters move and only when at most one slot was working (with two, the
        # deltas are two requests summed). Server-timed, so queueing is not in it. Averaged
        # over the requests this process saw, since there is no lifetime figure to read.
        self.e2e_last = self.e2e_peak = None
        self._e2e = [0.0, 0]               # sum, count
        self.reuse_recent = None
        self._reuse_prev = None            # (cached, new) prompt tokens last tick
        # 6 s of trail at the fastest refresh (0.5 s) needs 13 slots, not 12: the old cap
        # silently shortened the window at the very rate a user picks to watch it closely.
        self._dhist = deque(maxlen=32)       # (time, n_decoded), generation
        self._phist = deque(maxlen=32)       # (time, n_prompt_processed), prefill
        self._dlast = self._plast = 0
        self._busy = False
        self.ctx = self.ctx_total = self.slots = None   # server FACTS, survive a bad tick
        self.model = ""
        self.model_at = 0.0
        self._rf = None                    # reasoning format (from /slots, survives ticks)

    def _get(self, path, timeout=2.5):
        import urllib.request
        import urllib.error
        req = urllib.request.Request(f"http://{self.host}:{self.port}{path}")
        # a server behind --api-key answers 401 to every endpoint this class reads;
        # without the header the probe cannot tell that apart from the endpoint
        # being switched off, and says the wrong thing about a working server
        key = api_key_for(self.port)
        if key:
            req.add_header("Authorization", f"Bearer {key}")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode()
        except urllib.error.HTTPError as e:
            return e.read().decode()
        except urllib.error.URLError as e:
            if isinstance(getattr(e, 'reason', None), TimeoutError):
                raise TimeoutError()
            raise

    def _backoff(self):
        """A server that stopped answering must not be drawn as a server answering
        ZEROS. Arm the 60 s countdown and hand back the LAST GOOD state, marked stale:
        ctx, kv and model stay on screen and only the two speeds go to "not measurable".
        Rebuilding the dict from defaults here is what made the context appear to reset."""
        # A fixed sixty seconds was wrong in both directions at once: far too long a
        # penalty for one slow answer, and useless against a server that will stay silent
        # for longer than that anyway. During a 78-second prefill on CPU, /slots did not
        # answer at all: three consecutive 20-second timeouts, then a 13.8-second reply
        # the moment the prefill ended, and nothing under 1.2 seconds in between. No
        # timeout value would have helped, and the blackout hid the whole run. Hence:
        # retry immediately once, then back away geometrically, and never for long.
        # capped so the ladder below never computes 2**700 on a long outage just to throw
        # it away at the min(): the wait is bounded at 5 s from the fourth failure on
        self._fails = min(getattr(self, "_fails", 0) + 1, 8)
        # capped low on purpose: with the fan-out above, a probe that keeps failing no
        # longer slows anything else down, so there is nothing to buy by waiting longer,
        # and every second of wait is a second of missing the recovery
        self._timeout_until = time.monotonic() + (
            0 if self._fails < 2 else min(2 ** (self._fails - 1), 5))
        s = self._blank()
        s.update(self.state)               # keep whatever the last good tick knew
        s.update(phase="not answering", stale=True, pp=None, tg=None,
                 pp_last=self.pp_last, tg_last=self.tg_last)
        self.state = s
        return s

    # A prefill that lasts about as long as the poll interval cannot be measured by
    # polling: a 4001-token prefill running in 1.94 s leaves two usable samples, and the
    # slope through them reads around 790 t/s against the 2065 the server timed for the
    # same work. So the live prefill rate is published only once it has been running
    # longer than this. A large prompt on CPU takes a minute and is genuinely samplable;
    # a prefill on a GPU is over before the second tick. Below the threshold the
    # completed-request figure from /metrics is used instead, and it is exact. Publishing
    # the slope anyway would be manufacturing precision.
    _PREFILL_MIN_SPAN = 2.0

    @staticmethod
    def _slope(hist, cur, prev, minspan=0.6, window=6.0, anchor_zero=False):
        """Tokens per second from a (time, counter) trail, or None while the trail is
        too short to say. Called only while the slot is BUSY, that restriction is the
        fix, not a detail. Feeding it a finished request's counter, which llama.cpp
        leaves standing in the slot, makes the window slide off the end of the work: the
        numerator shrinks while the denominator stays ~6 s, so the reading decays, and
        once the window is entirely past the request the delta is 0 and the guard stops
        updating, leaving the last decayed value frozen on screen. MEASURED 2026-08-25
        on :8181, whose own timings reported 29.93 t/s: 29.7, 27.8, 24.7, 21.1, 17.7,
        14.2, 12.7, 9.4, 5.4, 1.606, then 1.606 for as long as anyone watched."""
        now = time.monotonic()
        if cur < prev:                     # counter restarted: a new request began
            hist.clear()
        # Where the trail starts is not the same question for the two rates, and using one
        # answer for both is wrong in opposite directions. Prefill starts at zero tokens
        # processed, so the zero is the anchor and dropping it loses the start of the work.
        # Generation also starts at zero decoded, but that zero sits at the end of prefill:
        # anchoring there would divide the generated tokens by generation time plus prefill
        # time and report a speed the model never ran at.
        if cur <= 0 and not anchor_zero:
            return None
        hist.append((now, cur))
        while len(hist) >= 2 and now - hist[0][0] > window:
            hist.popleft()
        t0, c0 = hist[0]
        if len(hist) >= 2 and now - t0 >= minspan and cur - c0 > 0:
            return (cur - c0) / (now - t0)
        return None

    def _blank(self):
        """The full SHAPE of a sample. Server FACTS (context, slot count, model) describe
        the SERVER and not this tick, so they are seeded from the last good sample: one
        failed request must not be able to make the panel read "ctx 0". Only the per-tick
        MEASUREMENTS start empty. Every exit from sample() returns this shape, handing
        back a partial dict pushes the job of inventing defaults onto nine render sites,
        which is how a missing key becomes a zero on screen."""
        return {"alive": False, "phase": "off", "pp": None, "tg": None,
             "pp_last": self.pp_last, "tg_last": self.tg_last, "kv": None,
             "ttft_last": self.ttft_last, "ttft_slots": self._ttft_slots,
             "ctx": self.ctx, "ctx_total": self.ctx_total, "slots": self.slots,
             "model": self.model, "spec": None, "tok_step": None,
             "spec_acc": 0, "spec_draft": 0, "spec_pos": [], "active": None, "queued": None,
             "pp_life": None, "tg_life": None, "spec_type": None, "spec_head": None,
             "spec_nmax": None, "spec_stale": False, "cache_hit": 0, "prompt_new": 0,
             "max_tok": None, "reuse": None, "budget": 0, "decoded": 0, "kv_used": 0,
             "metrics_off": False, "slots_off": False, "stale": False, "kv_cap": None,
             "active_metric": None, "e2e_avg": self._e2e_avg(), "e2e_last": self.e2e_last,
             "e2e_peak": self.e2e_peak, "reuse_recent": self.reuse_recent,
             "outcomes": None, "resp_rate": None, "cached_total": None}

    def _e2e_avg(self):
        return self._e2e[0] / self._e2e[1] if self._e2e[1] else None

    def _e2e_add(self, seconds):
        self.e2e_last = seconds
        self.e2e_peak = max(self.e2e_peak or 0.0, seconds)
        self._e2e[0] += seconds
        self._e2e[1] += 1

    def sample(self):
        import json, time
        now = time.monotonic()
        timeout_until = getattr(self, '_timeout_until', 0)
        if now < timeout_until:
            s = self._blank()
            s.update(self.state)
            s.update(phase=f"not answering ({int(timeout_until - now) + 1}s)",
                     stale=True, pp=None, tg=None)
            self.state = s
            return s
        d = self._blank()
        metrics_ok = False
        try:
            m = {}
            raw = self._get("/metrics")
            # A build started without --metrics answers 501 with a JSON error body. That
            # is not "every counter reads zero", it is "no counter exists", and reading it
            # as zeros is what pinned prefill, active, queued and prompt reuse to 0 on
            # every server at once.
            if raw.lstrip().startswith("{"):
                d["alive"] = True
                d["metrics_off"] = True
            else:
                for line in raw.splitlines():
                    if line.startswith("#") or " " not in line:
                        continue
                    k, _, v = line.partition(" ")
                    try:
                        m[k] = float(v)
                    except ValueError:
                        pass
                d["alive"] = True
                metrics_ok = bool(m)
                d["metrics_off"] = not metrics_ok
            if metrics_ok:
                d["active"] = int(m.get("llamacpp:requests_processing", 0))
                d["queued"] = int(m.get("llamacpp:requests_deferred", 0))
                # prompt-cache reuse (how well --cache-reuse pays off) and the largest
                # context ever seen against what -c allocated
                d["cache_hit"] = int(m.get("llamacpp:prompt_tokens_cached_total", 0))
                d["prompt_new"] = int(m.get("llamacpp:prompt_tokens_total", 0))
                d["max_tok"] = int(m.get("llamacpp:n_tokens_max", 0)) or None
                # a build that does not export the cache counter is not a build with zero
                # reuse. Forks differ here: ik_llama exports ten counters where mainline
                # exports fifteen, and reading the gap as a value would print a confident
                # "prompt reuse 0.0%" about something nothing measured
                _tot = d["cache_hit"] + d["prompt_new"]
                d["reuse"] = (d["cache_hit"] / _tot) if (
                    _tot and "llamacpp:prompt_tokens_cached_total" in m) else None
                # the cached share of the prompts that finished since the last tick that had any
                if "llamacpp:prompt_tokens_cached_total" in m:
                    cur = (d["cache_hit"], d["prompt_new"])
                    pv = self._reuse_prev
                    if pv and cur[0] >= pv[0] and cur[1] >= pv[1]:
                        dh, dn = cur[0] - pv[0], cur[1] - pv[1]
                        if dh + dn > 0:
                            self.reuse_recent = {"frac": dh / (dh + dn), "tokens": dh + dn,
                                                 "at": time.time()}
                    self._reuse_prev = cur
                d["reuse_recent"] = self.reuse_recent
                draft = m.get("llamacpp:spec_decode_num_draft_tokens_total", 0)
                acc = m.get("llamacpp:spec_decode_num_accepted_tokens_total", 0)
                d["spec_draft"], d["spec_acc"] = draft, acc
                d["spec"] = (acc / draft) if draft else None
                drafts = m.get("llamacpp:spec_decode_num_drafts_total", 0)
                if drafts:
                    i, pos = 0, []
                    while True:
                        v = m.get(f'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="{i}"}}')
                        if v is None:
                            break
                        pos.append(v / drafts)
                        i += 1
                    d["spec_pos"] = pos
                    d["tok_step"] = 1.0 + acc / drafts
                C = ("llamacpp:prompt_tokens_total", "llamacpp:prompt_seconds_total",
                     "llamacpp:tokens_predicted_total", "llamacpp:tokens_predicted_seconds_total")
                c = {k: m.get(k, 0.0) for k in C}
                # a finished request moves these counters; their delta is the rate of the
                # request that just ended, which is the last rate, never the current one
                if self.cnt:
                    if c[C[0]] - self.cnt[C[0]] > 0 and c[C[1]] - self.cnt[C[1]] > 0:
                        _pdt = c[C[1]] - self.cnt[C[1]]
                        self.pp_last = (c[C[0]] - self.cnt[C[0]]) / _pdt
                        # keep the denominator too. `_bids` still holds the previous tick's
                        # busy slots at this point (the /slots block that refreshes it runs
                        # below), which is exactly the window these counters cover.
                        self.ttft_last = _pdt
                        self._ttft_slots = len(getattr(self, "_bids", ()) or ())
                    if c[C[2]] - self.cnt[C[2]] > 0 and c[C[3]] - self.cnt[C[3]] > 0:
                        self.tg_last = (c[C[2]] - self.cnt[C[2]]) / (c[C[3]] - self.cnt[C[3]])
                        if len(getattr(self, "_bids", ()) or ()) <= 1:
                            self._e2e_add(max(0.0, c[C[1]] - self.cnt[C[1]])
                                          + (c[C[3]] - self.cnt[C[3]]))
                self.cnt = c
                d["pp_life"] = c[C[0]] / c[C[1]] if c[C[1]] else None
                d["tg_life"] = c[C[2]] / c[C[3]] if c[C[3]] else None
                d["pp_last"], d["tg_last"] = self.pp_last, self.tg_last
        except TimeoutError:
            return self._backoff()
        except Exception:
            pass
        x = {}
        _am = d["active"]                  # what /metrics claimed, kept for comparison
        try:
            s = json.loads(self._get("/slots"))
            if not isinstance(s, list):
                # /slots disabled (--no-slots) or an error body: there is no live phase to
                # read. Say so; do not let ctx, kv and the phase fall through as zeros.
                d["slots_off"] = True
                raise ValueError("slots endpoint unavailable")
            x = s[0] if s else {}
            # Every slot, not slot 0. A server started with -np N hands a request to
            # whichever slot is free, so reading s[0] alone makes the panel say "idle"
            # while the server generates on another slot, and show that slot's leftover
            # n_decoded, which then sits frozen on screen. With two slots a request can
            # run to completion on slot 1 while slot 0 reports state 0 and holds
            # n_decoded from an older run, which makes roughly half the work invisible.
            def _slot_busy(sl):
                # new builds: is_processing (bool). old builds: state (int),
                # 0=idle 1=started/prefill 2=prompt_done 3=gen
                stx = sl.get("state")
                return bool(sl.get("is_processing")) or (stx is not None and stx != 0)

            def _slot_next(sl):
                nx = sl.get("next_token")
                return nx[0] if isinstance(nx, list) and nx else nx if isinstance(nx, dict) else {}

            busy_slots = [sl for sl in s if _slot_busy(sl)]
            busy = bool(busy_slots)
            # a slot that is not working carries the residue of its last request: it must
            # count towards the KV fill (those cells are occupied) and never towards a rate
            dec = sum((_slot_next(sl).get("n_decoded") or sl.get("n_decoded") or 0)
                      for sl in busy_slots)
            d["decoded"] = dec
            # n_remain is the budget left (n_predict - generated), -1 when unlimited;
            # near its ceiling means the model is not stopping on its own
            _bn = _slot_next(busy_slots[0]) if busy_slots else {}
            resta = _bn.get("n_remain")
            _bdec = (_bn.get("n_decoded") or 0) if busy_slots else 0
            d["budget"] = (_bdec + resta) if isinstance(resta, int) and resta >= 0 else 0
            _nproc = sum((sl.get("n_prompt_tokens_processed") or 0) for sl in busy_slots)
            # the number of slots actually working is a live reading of the queue depth,
            # and unlike llamacpp:requests_processing it needs no --metrics
            # Direct observation beats a counter here: the number of slots actually
            # working is read from the slots themselves, needs no --metrics, and cannot
            # disagree with the phase drawn one line above it
            d["active"] = len(busy_slots)
            d["active_metric"] = _am
            # the set of working slots changing mid-window would step the summed counter
            # and inflate one slope reading; close the trail instead of publishing it
            _ids = tuple(sorted(sl.get("id") for sl in busy_slots))
            if _ids != getattr(self, "_bids", ()):
                self._dhist.clear(); self._phist.clear()
                self._dlast = self._plast = 0
            self._bids = _ids
            # ---- live rates, and only while the slot is busy ----------------------
            # The /metrics counters move only when a request finishes, so during a stream
            # the slot's own progress is the sole live source. When the slot goes idle
            # llama.cpp leaves the counters standing, so the trail must be closed here,
            # not left to age out: what stands after a request is the last rate, and it
            # is labelled as such rather than dressed up as the current one.
            if busy:
                r = self._slope(self._dhist, dec, self._dlast)
                if r is not None:
                    self.tg = r
                r = self._slope(self._phist, _nproc, self._plast,
                                minspan=self._PREFILL_MIN_SPAN, anchor_zero=True)
                if r is not None:
                    self.pp = r
            elif self._busy:               # the tick the request ended: latch and close
                if self.tg is not None:
                    self.tg_last = self.tg
                if self.pp is not None:
                    self.pp_last = self.pp
                self._dhist.clear(); self._phist.clear()
                self.tg = self.pp = None
            else:
                self.tg = self.pp = None
            self._dlast, self._plast, self._busy = dec, _nproc, busy
            d["phase"] = "generating" if (busy and dec > 0) else "prefill" if busy else "idle"
            nctx = x.get("n_ctx", 0) or 0
            if not isinstance(nctx, int) or nctx < 0:
                nctx = 0                       # a negative context is not a context
            if nctx:
                self.ctx = nctx            # per-SLOT context; the total comes from /props
                d["ctx"] = nctx
            # New builds have n_prompt_tokens*; old builds do not, so fall back to
            # the decoded count alone (incomplete but honest). Summed over every slot,
            # busy or not, because an idle slot still holds its conversation in the cache.
            occupied = 0
            for sl in s:
                _npt = sl.get("n_prompt_tokens", 0) or 0
                _npc = (sl.get("n_prompt_tokens_cache", 0) or 0) \
                     + (sl.get("n_prompt_tokens_processed", 0) or 0)
                _sd = _slot_next(sl).get("n_decoded") or sl.get("n_decoded") or 0
                occupied += (max(_npt, _npc) + _sd) if (_npt or _npc) else _sd
            d["kv_used"] = occupied
            # denominator: the whole allocation when several slots share it, so the sum
            # above is compared against the capacity it was actually drawn from
            _cap = d["ctx_total"] or ((d["ctx"] or 0) * (d["slots"] or 1)) or d["ctx"]
            if _cap:
                d["kv"] = min(1.0, occupied / _cap)
                d["kv_cap"] = _cap
            d["alive"] = True
            d["spec_stale"] = busy
            self._fails = 0                # it answered: the retry ladder resets
        except TimeoutError:
            return self._backoff()
        except Exception:
            if not d["slots_off"]:
                d["stale"] = True          # kept last-good ctx/kv rather than zeroing them
        d["pp"], d["tg"] = self.pp, self.tg
        d["pp_last"], d["tg_last"] = self.pp_last, self.tg_last
        d["ttft_last"], d["ttft_slots"] = self.ttft_last, self._ttft_slots
        d["e2e_avg"], d["e2e_last"], d["e2e_peak"] = self._e2e_avg(), self.e2e_last, self.e2e_peak
        # reasoning format is in the slot data itself (both old and new builds).
        # Guarded, and the guard was removed once and put back: `x` is seeded to {} above,
        # which covers "/slots failed", but not "/slots answered with a list whose items are
        # not objects", there `.get` raises and takes the whole sample down with it, so a
        # server that is merely odd gets drawn as one that is not answering.
        try:
            _rf = (x.get("params", {}) or {}).get("reasoning_format") \
                  or x.get("reasoning_format")
        except Exception:
            _rf = None
        if _rf:
            self._rf = _rf
        d["reasoning_format"] = self._rf
        if d["alive"] and (not self.model or time.monotonic() - self.model_at > 15):
            self.model_at = time.monotonic()
            try:
                p = json.loads(self._get("/props"))
                self.model = (os.path.basename(p.get("model_path", "")).replace(".gguf", "")
                              or p.get("model_name", ""))
                # /slots reports the per-slot context (-c divided by -np); the config panel
                # reads -c off the command line. Both are true and they are different
                # numbers under the same word, :7795 shows 6144 here and 12288 there.
                # Carry both so the panel can say which is which instead of picking one.
                _sl = p.get("total_slots")
                _per = (p.get("default_generation_settings") or {}).get("n_ctx")
                # the total comes from -c, never from per-slot × slots (see
                # llama_ctx_from_cmdline for the two builds that disagree)
                _tot = llama_ctx_from_cmdline(self.port) or p.get("n_ctx")
                if isinstance(_sl, int) and _sl > 0:
                    self.slots = _sl
                if _tot:
                    self.ctx_total = _tot
                if not self.ctx and _per:
                    self.ctx = _per
            except TimeoutError:
                return self._backoff()
            except Exception:
                pass
        d["model"] = self.model
        d["ctx"] = d["ctx"] or self.ctx
        d["ctx_total"], d["slots"] = self.ctx_total, self.slots
        if d["alive"]:
            d["spec_type"], d["spec_head"], d["spec_nmax"] = llama_spec_from_cmdline(self.port)
        self.state = d
        return d


class VllmProbe(LlamaProbe):
    """Reads a vLLM server into the same sample shape LlamaProbe produces, so the panel,
    the trends, the medians and the power attribution treat it as one more server.

    Everything comes from /metrics, which vLLM always serves, plus /v1/models for the
    served name and max_model_len. Two differences from llama.cpp decide the design, and
    both were measured on a live server (0.27, TP=2) by scraping every 0.5 s through a
    6000-token request:

    * generation_tokens_total advances on every engine step, so unlike llama.cpp's
      counters, which move only when a request finishes, it IS the live source: the
      generation rate is its slope while requests are running. There is no /slots.
    * prompt_tokens_total jumps by the whole prompt in one step when prefill completes
      (+6031 between two scrapes), so a live prefill slope does not exist here either,
      and the completed-request figure is used, as it is for llama.cpp on a GPU.

    The completed-request rates come from vLLM's per-request histograms, which time
    each phase exactly: prefill is computed prompt tokens (prefix-cache hits excluded,
    since they cost nothing) over prefill seconds, decode is generated tokens after the
    first over decode seconds, and TTFT is the mean over the requests whose first token
    landed in the interval. Every counter is summed across `engine` labels, so a
    data-parallel deployment reads as one server."""

    _CMD_TTL = 30.0
    # The counter whose slope is the live generation rate. vLLM's advances every engine
    # step; an engine whose compatibility counter only moves when a request finishes
    # names its own per-step counter here (RadianceProbe).
    _GEN_COUNTER = "vllm:generation_tokens_total"
    # Prompt tokens served from the prefix cache. radiance exports no such vLLM counter and
    # names its own (RadianceProbe).
    _CACHED_COUNTER = "vllm:prompt_tokens_cached_total"
    # How often /v1/models is re-read. The served model changes only on a restart here;
    # a server that swaps models while it runs (radiance 2) asks more often.
    _MODEL_TTL = 15.0

    @staticmethod
    def _pick_model(data):
        """The /v1/models entry this panel describes: vLLM serves one model, the first."""
        return data[0] if data and isinstance(data[0], dict) else {}

    def __init__(self, port="8000", host="127.0.0.1"):
        super().__init__(port, host)
        self._m = {}                       # this tick's parsed /metrics, for subclasses
        self.hc = {}                       # previous tick's counter/histogram totals
        self._glast = None                 # generation_tokens_total last tick
        self.pool = None                   # KV pool size in tokens (cache_config_info)
        self._cmd = None
        self._cmd_at = 0.0
        self.ttft_n = None
        self.run = None                    # the run in progress, see _run_summary
        self.run_last = None               # the last finished run
        self.prun_last = None              # the last finished run that completed a prefill
        self._run_tick = None
        self._pt = None                    # (prompt_tokens, cached, monotonic) last tick
        self.reuse_recent = None
        self._e2e_prev = None              # e2e latency histogram (sum, count) last tick

    def _blank(self):
        d = super()._blank()
        d.update(kv_pool=self.pool, preemptions=None, ttft_n=self.ttft_n,
                 spec_stale=False, decoded=None, budget=0,
                 run=None, prun=None, reuse_recent=self.reuse_recent, ingest=None,
                 ttft_avg=None, tpot_avg=None, e2e_avg=None, prompt_avg=None,
                 answer_avg=None, gen_total=None, prompt_total=None, req_total=None)
        return d

    @staticmethod
    def _run_summary(r, now, live):
        avg = r["gen"] / r["gen_t"] if r["gen_t"] > 0 else None
        p_avg = r["p_tok"] / r["p_time"] if r["p_time"] > 0 else None
        return {"live": live, "dur": now - r["t0"], "tokens": int(r["gen"]), "avg": avg,
                # a run shorter than the slope window never gets a live rate: its average
                # is then the only rate there is, and it is the peak too
                "peak": r["peak"] if r["peak"] else avg,
                "p_tok": int(r["p_tok"]), "p_time": r["p_time"], "p_avg": p_avg,
                "p_peak": r["p_peak"], "ended": None if live else time.time()}

    # Responses the server failed on, beyond request_success_total's own `error` reason.
    _REJECT_COUNTERS = ()

    def _outcomes(self, m):
        """Finished requests by how they finished, and the response rate: the share of
        requests the server answered. `abort` is the client hanging up (a stop button, a
        closed tab), so it is counted and shown but not held against the server. A build
        that exports no failure reason at all has no response rate: every request it
        reports is a success by construction, and 100% would be a claim nothing measured."""
        rows = m.get("vllm:request_success_total")
        if not rows:
            return None, None
        o = {"ok": 0.0, "error": 0.0, "abort": 0.0, "rejected": 0.0}
        failure_known = False
        for labels, v in rows:
            why = labels.get("finished_reason")
            if why == "error":
                o["error"] += v
                failure_known = True
            elif why == "abort":
                o["abort"] += v
            else:
                o["ok"] += v
        for name in self._REJECT_COUNTERS:
            for _labels, v in m.get(name) or ():
                o["rejected"] += v
                failure_known = True
        o = {k: int(v) for k, v in o.items()}
        answered = o["ok"] + o["error"] + o["rejected"]
        return o, (o["ok"] / answered if failure_known and answered else None)

    def _parse_metrics(self, raw):
        """/metrics under vLLM's names, which is what sample() reads."""
        return prom_parse(raw)

    def _nothing_new(self, m, now):
        """True if this read cannot say more than the last one, which then stands."""
        return False

    def _cmdline(self):
        if self._cmd is None or time.monotonic() - self._cmd_at > self._CMD_TTL:
            self._cmd = _vllm_cmd_for_port(self.port) or []
            self._cmd_at = time.monotonic()
        return self._cmd

    def sample(self):
        now = time.monotonic()
        timeout_until = getattr(self, "_timeout_until", 0)
        if now < timeout_until:
            s = self._blank()
            s.update(self.state)
            s.update(phase=f"not answering ({int(timeout_until - now) + 1}s)",
                     stale=True, pp=None, tg=None)
            self.state = s
            return s
        d = self._blank()
        try:
            raw = self._get("/metrics")
        except TimeoutError:
            return self._backoff()
        except Exception:
            # refused: nothing is listening. Not a stale server, an absent one.
            self.tg = self.pp = None
            self._busy = False
            self.state = d
            return d
        self._fails = 0
        d["alive"] = True
        m = self._m = self._parse_metrics(raw)

        def tot(name):
            rows = m.get(name)
            return sum(v for _, v in rows) if rows else None

        running = tot("vllm:num_requests_running")
        if running is None:
            # answering, but not with vLLM's counters (--disable-log-stats, or not vLLM)
            d["metrics_off"] = True
            self.state = d
            return d
        if self._nothing_new(m, now):
            return self.state
        waiting = tot("vllm:num_requests_waiting")
        d["active"] = int(running)
        d["queued"] = int(waiting) if waiting is not None else None
        # ---- KV: a fraction of the pool, which is sized in tokens at startup
        kv_rows = m.get("vllm:kv_cache_usage_perc") or m.get("vllm:gpu_cache_usage_perc")
        if kv_rows:
            d["kv"] = sum(v for _, v in kv_rows) / len(kv_rows)
        pool = 0
        for labels, _v in m.get("vllm:cache_config_info") or ():
            try:
                pool += int(labels.get("kv_cache_size_tokens")
                            or int(labels["num_gpu_blocks"]) * int(labels["block_size"]))
            except (KeyError, ValueError):
                pass
        if pool:
            self.pool = pool
        d["kv_pool"] = self.pool
        if d["kv"] is not None and self.pool:
            d["kv_cap"] = self.pool
            d["kv_used"] = int(round(d["kv"] * self.pool))
        # ---- prefix cache: token-level hits over token-level lookups
        q, h = tot("vllm:prefix_cache_queries_total"), tot("vllm:prefix_cache_hits_total")
        d["reuse"] = (h / q) if (q and h is not None) else None
        d["cache_hit"] = int(h) if h is not None else 0
        d["preemptions"] = tot("vllm:num_preemptions_total")
        # ---- speculative decoding, live counters (they advance every step)
        drafts = tot("vllm:spec_decode_num_drafts_total")
        dtok = tot("vllm:spec_decode_num_draft_tokens_total")
        acc = tot("vllm:spec_decode_num_accepted_tokens_total")
        if dtok:
            d["spec_draft"], d["spec_acc"] = dtok, acc or 0
            d["spec"] = (acc or 0) / dtok
        if drafts:
            d["tok_step"] = 1.0 + (acc or 0) / drafts
            pos = {}
            for labels, v in m.get("vllm:spec_decode_num_accepted_tokens_per_pos_total") or ():
                try:
                    i = int(labels.get("position"))
                except (TypeError, ValueError):
                    continue
                pos[i] = pos.get(i, 0.0) + v
            d["spec_pos"] = [pos[i] / drafts for i in sorted(pos)]
        # ---- completed-request rates, from the per-request histograms
        K = ("vllm:request_prefill_kv_computed_tokens_sum", "vllm:request_prompt_tokens_sum",
             "vllm:request_prefill_time_seconds_sum", "vllm:request_prefill_time_seconds_count",
             "vllm:request_generation_tokens_sum", "vllm:request_generation_tokens_count",
             "vllm:request_decode_time_seconds_sum",
             "vllm:time_to_first_token_seconds_sum", "vllm:time_to_first_token_seconds_count")
        c = {k: tot(k) for k in K}
        ptok = K[0] if c[K[0]] is not None else K[1]
        dl = lambda k: (c[k] or 0) - (self.hc.get(k) or 0)
        restarted = any(c[k] is not None and self.hc.get(k) is not None and c[k] < self.hc[k]
                        for k in K)
        if self.hc and not restarted:
            if dl(K[3]) > 0 and dl(K[2]) > 0:
                self.pp_last = dl(ptok) / dl(K[2])
            if dl(K[8]) > 0:
                self.ttft_last = dl(K[7]) / dl(K[8])
                self.ttft_n = int(dl(K[8]))
                self._ttft_slots = 1       # a mean, not a sum: it is a TTFT at any count
            dec = dl(K[4]) - dl(K[5])      # the first token of each request is prefill's
            if dl(K[5]) > 0 and dl(K[6]) > 0 and dec > 0:
                self.tg_last = dec / dl(K[6])
        # prefill that COMPLETED since the last tick: exact, from the per-request timings
        p_tok = p_time = 0.0
        if self.hc and not restarted and dl(K[3]) > 0 and dl(K[2]) > 0:
            p_tok, p_time = dl(ptok), dl(K[2])
        self.hc = c
        if c[K[2]]:
            d["pp_life"] = (c[ptok] or 0) / c[K[2]]
        # ---- lifetime means and totals. Histograms move when a request finishes, so these
        # describe completed requests; the totals are what the server has done since start.

        def mean(stem):
            a, b = tot(stem + "_sum"), tot(stem + "_count")
            return a / b if a is not None and b else None
        d["ttft_avg"] = mean("vllm:time_to_first_token_seconds")
        d["tpot_avg"] = mean("vllm:request_time_per_output_token_seconds")
        d["e2e_avg"] = mean("vllm:e2e_request_latency_seconds")
        # The slowest request: the histogram's buckets only bound it, so the peak is the
        # mean of the requests that finished in one tick, the highest seen. At one request
        # per tick that is the request itself. Reset with the server's counters.
        es, en = tot("vllm:e2e_request_latency_seconds_sum"), tot("vllm:e2e_request_latency_seconds_count")
        if es is not None and en is not None:
            pe = self._e2e_prev
            if pe and en < pe[1]:
                self.e2e_last = self.e2e_peak = None
            elif pe and en > pe[1] and es >= pe[0]:
                self.e2e_last = (es - pe[0]) / (en - pe[1])
                self.e2e_peak = max(self.e2e_peak or 0.0, self.e2e_last)
            self._e2e_prev = (es, en)
        d["e2e_last"], d["e2e_peak"] = self.e2e_last, self.e2e_peak
        d["prompt_avg"] = mean("vllm:request_prompt_tokens")
        d["answer_avg"] = mean("vllm:request_generation_tokens")
        ptot, pcache = tot("vllm:prompt_tokens_total"), tot(self._CACHED_COUNTER)
        d["prompt_total"], d["req_total"] = ptot, tot("vllm:request_success_total")
        d["cached_total"] = pcache
        d["gen_total"] = tot("vllm:generation_tokens_total")
        d["outcomes"], d["resp_rate"] = self._outcomes(m)
        # Ingest and recent reuse. The prompt counters advance once per request, when its
        # prefill completes (vLLM folds PrefillStats in per request, not per chunk), so
        # ingest is a completion rate over the tick, and reuse is the cached share of the
        # prompts that completed prefill in the most recent tick that had any.
        if ptot is not None:
            if self._pt is not None and ptot >= self._pt[0]:
                dp = ptot - self._pt[0]
                d["ingest"] = dp / max(now - self._pt[2], 1e-3)
                # no cached-token counter is no reuse figure, not a reuse of zero
                if dp > 0 and pcache is not None:
                    self.reuse_recent = {
                        "frac": max(0.0, (pcache or 0) - (self._pt[1] or 0)) / dp,
                        "tokens": int(dp), "at": time.time()}
            self._pt = (ptot, pcache, now)
        d["reuse_recent"] = self.reuse_recent
        if c[K[6]] and c[K[4]] is not None and c[K[5]] is not None:
            d["tg_life"] = (c[K[4]] - c[K[5]]) / c[K[6]]
        # ---- live generation rate and phase
        gen = tot(self._GEN_COUNTER) or 0.0
        busy = running > 0
        advanced = self._glast is not None and gen > self._glast
        if busy:
            if advanced:
                r = self._slope(self._dhist, gen, self._dlast)
                if r is not None:
                    self.tg = r
            else:
                # prefill (or a stall): no token came out, so the trail restarts rather
                # than dividing the next tokens by time spent prefilling
                self._dhist.clear()
            self._dlast = gen
        elif self._busy:
            if self.tg_last is None and self.tg is not None:
                self.tg_last = self.tg
            self._dhist.clear()
            self.tg = None
        else:
            self.tg = None
        # ---- runs. A run is a stretch of ticks with work in it: a request running, tokens
        # appearing, or a prefill completing. It ends on the first tick with none of those.
        # Decode avg is the run's tokens over the ticks that produced them, so a wait on a
        # prefill does not dilute it; peak is the highest live rate seen. The prefill half
        # is built from the requests whose prefill completed during the run.
        dgen = gen - self._glast if self._glast is not None and gen >= self._glast else 0.0
        dt = now - self._run_tick if self._run_tick is not None else 0.0
        self._run_tick = now
        if busy or dgen > 0 or p_tok > 0:
            r = self.run
            if r is None:
                r = self.run = {"t0": now - dt if not busy else now, "gen": 0.0, "gen_t": 0.0,
                                "peak": None, "p_tok": 0.0, "p_time": 0.0, "p_peak": None}
            if dgen > 0 and dt > 0:
                r["gen"] += dgen
                r["gen_t"] += dt
            if self.tg:
                r["peak"] = max(r["peak"] or 0.0, self.tg)
            if p_time > 0:
                r["p_tok"] += p_tok
                r["p_time"] += p_time
                r["p_peak"] = max(r["p_peak"] or 0.0, p_tok / p_time)
        elif self.run is not None:
            self.run_last = self._run_summary(self.run, now, live=False)
            if self.run["p_time"] > 0:
                self.prun_last = self.run_last
            self.run = None
        live = self._run_summary(self.run, now, live=True) if self.run else None
        d["run"] = live if live and live["tokens"] else self.run_last
        d["prun"] = live if live and live["p_time"] else self.prun_last
        self._glast, self._busy = gen, busy
        self.pp = None                     # not observable live, see the docstring
        d["phase"] = ("generating" if busy and advanced else "prefill" if busy
                      else "queued" if (waiting or 0) > 0 else "idle")
        d["pp"], d["tg"] = self.pp, self.tg
        d["pp_last"], d["tg_last"] = self.pp_last, self.tg_last
        d["ttft_last"], d["ttft_slots"], d["ttft_n"] = self.ttft_last, self._ttft_slots, self.ttft_n
        # ---- model and context, which change only on restart
        if not self.model or time.monotonic() - self.model_at > self._MODEL_TTL:
            self.model_at = time.monotonic()
            try:
                js = json.loads(self._get("/v1/models"))
                first = self._pick_model(js.get("data") or [{}])
                self.model = first.get("id") or self.model
                if isinstance(first.get("max_model_len"), int):
                    self.ctx = first["max_model_len"]
            except TimeoutError:
                return self._backoff()
            except Exception:
                pass
        cmd = self._cmdline()
        flags = dict(_parse_cmdline_flags(cmd))
        try:
            self.slots = int(flags.get("--max-num-seqs"))
        except (TypeError, ValueError):
            pass
        d["model"], d["ctx"], d["slots"] = self.model, self.ctx, self.slots
        d["spec_type"], d["spec_head"], d["spec_nmax"] = vllm_spec_from_cmd(cmd)
        rp = flags.get("--reasoning-parser")
        d["reasoning_format"] = rp if isinstance(rp, str) else None
        self.state = d
        return d


class RadianceProbe(VllmProbe):
    """Reads Deadcode's radiance engine. It exports vLLM's metric names as a compatibility
    set, so everything VllmProbe computes applies, plus a `radiance:` family and /stats with
    what only this engine has. Measured on 1.0.6 (TP=2, Flash-Next) by scraping every 0.5 s:

    * vllm:generation_tokens_total moves only when a request FINISHES (59 -> 114 at the
      end of a 55-token answer), so its slope is no live rate. radiance:decode_tokens_total
      advances every step (+60 to +80 per 0.5 s at ~140 tok/s) and is used instead.
    * Prefill IS observable live: radiance:prefill_tokens_per_second read ~6,950 tok/s in
      the middle of a 15K-token prefill. It is an engine-side moving average that decays
      for seconds after the work stops (2,069 -> 719 -> 264 ... with nothing running), so
      it is believed only while a request is in prefill, and kept as `last` afterwards.
    * /metrics and /stats need the API key, unlike vLLM's /metrics; the key comes from the
      command line like every other server's.
    * /v1/models carries no max_model_len, so the context is --max-model-len.

    The engine-only figures: the decode step time from the step-seconds and step counters
    (wall-clock over steps would charge idle and prefill to it, the docs' own warning), the
    expected tokens per drafting step from the per-position acceptance (the headline
    acceptance ratio is conditional on having drafted and can read healthy while
    tokens-per-step collapses), and from /stats the expert plane, the PCIe traffic, the
    KV held for the next turn, the version and the uptime."""

    _GEN_COUNTER = "radiance:decode_tokens_total"
    # prompt tokens whose attention KV came from the prefix cache, against vllm:prompt_tokens_total
    _CACHED_COUNTER = "radiance:attn_cached_tokens_total"
    # turned away at the HTTP queue (--queue-cap full) before reaching the engine
    _REJECT_COUNTERS = ("radiance:http_admission_rejected_total",)
    _STATS_TTL = 2.0
    # radiance 2 swaps models on the cards by itself (a request names one and it is brought
    # on, another parked), so which one this panel describes is re-read every few seconds
    # instead of every fifteen: a swap otherwise showed the old name over the new model's
    # numbers for up to a quarter of a minute.
    _MODEL_TTL = 2.0

    def __init__(self, port="8000", host="127.0.0.1"):
        super().__init__(port, host)
        self.entry = None                  # radiance 2: the fleet entry described, by name
        self.fleet = None                  # radiance 2: {entry: state}; None on 1.x
        self.stats = {}
        self._stats_at = None
        self._step = None                  # (step seconds, steps) at the last tick
        self.step_ms = None
        self._link = None                  # (h2d bytes, d2h bytes, ar calls, monotonic)
        self.link = None

    def _blank(self):
        d = super()._blank()
        d.update(step_ms=self.step_ms, engine_version=None, uptime_s=None, experts=None,
                 link=self.link, kv_held=None, linear_reuse=None, prefix_evictions=None,
                 rows_unspec=None, fleet=self.fleet)
        return d

    def _pick_model(self, data):
        """The entry this panel describes. A 1.x server lists one model and that is it. A
        2.0 server lists every entry of its configuration with a `state` (resident,
        loading, closing, parked, cold, failed; docs/MULTIMODEL.md 5.4) and only the
        resident ones are running: the engine series in /metrics exist for those alone. So
        the panel follows the resident entry, then one being loaded (the next to serve),
        and only with nothing on the cards falls back to the first, which is the honest
        "nothing running" panel for an idle fleet rather than a parked model's last name.
        Two small models can be resident at once; the name then joins them, while the
        per-model reads (/stats, the configuration) follow the first."""
        rows = [r for r in data if isinstance(r, dict)]
        if not rows or not any("state" in r for r in rows):
            self.fleet, self.entry = None, None
            return rows[0] if rows else {}
        self.fleet = {str(r.get("id")): str(r.get("state")) for r in rows}
        resident = [r for r in rows if r.get("state") == "resident"]
        pick = resident or [r for r in rows if r.get("state") == "loading"] or rows[:1]
        self.entry = pick[0].get("id")
        if len(resident) > 1:
            return dict(pick[0], id=" + ".join(str(r.get("id")) for r in resident))
        return pick[0]

    def _cmdline(self):
        if (self._cmd is None or time.monotonic() - self._cmd_at > self._CMD_TTL
                or getattr(self, "_cmd_entry", None) != self.entry):
            self._cmd = _radiance_cmd_for_port(self.port, self.entry) or []
            self._cmd_at = time.monotonic()
            self._cmd_entry = self.entry
        return self._cmd

    @staticmethod
    def _tokens_per_step(rates):
        """Expected tokens a drafting row emits per step: the bonus token plus each draft
        position, reached only if every earlier one was accepted. `rates` are the
        per-position acceptance ratios, each conditional on its position being reached."""
        exp, reach = 1.0, 1.0
        for r in rates:
            reach *= r
            exp += reach
        return exp

    def _stats(self, now):
        if self._stats_at is not None and now - self._stats_at < self._STATS_TTL:
            return self.stats
        self._stats_at = now
        # a 2.0 server serving several models refuses a bare /stats ("name one with
        # `model`") and answers per entry; 1.x has one model and takes no parameter
        path = "/stats"
        if self.fleet and self.entry:
            import urllib.parse
            path += "?model=" + urllib.parse.quote(str(self.entry), safe="")
        try:
            js = json.loads(self._get(path))
            if isinstance(js, dict) and "error" not in js:
                self.stats = js
        except Exception:
            pass
        return self.stats

    def sample(self):
        d = super().sample()
        if not d.get("alive") or d.get("stale") or d.get("metrics_off"):
            return d
        m = self._m
        now = time.monotonic()

        def tot(name):
            rows = m.get(name)
            return sum(v for _, v in rows) if rows else None

        # ---- live prefill: the engine's gauge, believed only during a prefill
        ptps = tot("radiance:prefill_tokens_per_second")
        if d.get("phase") == "prefill" and ptps:
            self.pp = self.pp_last = ptps
        else:
            self.pp = None
        d["pp"], d["pp_last"] = self.pp, self.pp_last
        # ---- speculative decoding from the engine's own counters
        dt, da = tot("radiance:draft_tokens_total"), tot("radiance:draft_accepted_total")
        if dt:
            d["spec_draft"], d["spec_acc"] = dt, da or 0
            d["spec"] = (da or 0) / dt
        pos = {}
        for labels, v in m.get("radiance:draft_position_acceptance_ratio") or ():
            try:
                pos[int(labels.get("position"))] = v
            except (TypeError, ValueError):
                continue
        if pos and dt:
            d["spec_pos"] = [pos[i] for i in sorted(pos)]
            d["tok_step"] = self._tokens_per_step(d["spec_pos"])
        # ---- decode step time: step seconds over steps, decode steps only
        ss, sn = tot("radiance:engine_step_seconds_decode_total"), tot("radiance:engine_steps_decode_total")
        if ss is not None and sn:
            if self._step and sn > self._step[1] and ss >= self._step[0]:
                self.step_ms = 1000.0 * (ss - self._step[0]) / (sn - self._step[1])
            elif self.step_ms is None:
                self.step_ms = 1000.0 * ss / sn
            self._step = (ss, sn)
        d["step_ms"] = self.step_ms
        # ---- reuse: radiance has no token-level query counter, it publishes the rates
        if d.get("reuse") is None:
            d["reuse"] = tot("vllm:gpu_prefix_cache_hit_rate")
        d["linear_reuse"] = tot("radiance:linear_prefix_cache_hit_rate")
        d["prefix_evictions"] = tot("radiance:prefix_cache_evictions_total")
        d["rows_unspec"] = tot("radiance:decode_rows_unspeculated_total")
        if d.get("preemptions") is None:
            d["preemptions"] = tot("radiance:num_requests_preempted")
        # ---- /stats: pool, held KV, version, uptime, expert plane, link
        st = self._stats(now)
        if st:
            pool = st.get("kv_tokens_total")
            if isinstance(pool, (int, float)) and pool > 0:
                self.pool = int(pool)
                d["kv_pool"] = d["kv_cap"] = self.pool
                used = st.get("kv_tokens_used")
                if isinstance(used, (int, float)):
                    d["kv_used"] = int(used)
                    d["kv"] = used / self.pool
            d["kv_held"] = st.get("kv_tokens_cached")
            d["engine_version"] = st.get("version")
            d["uptime_s"] = st.get("uptime_s")
            ex = st.get("experts") or {}
            if ex.get("routed"):
                d["experts"] = {
                    "resident_hit": (ex.get("routed_res") or 0) / ex["routed"],
                    "promotions": ex.get("promotions"), "demotions": ex.get("demotions"),
                    "tiers": {t.get("name"): t.get("bytes") for t in ex.get("tiers") or ()
                              if isinstance(t, dict)}}
            lk = st.get("link") or {}
            if "h2d_bytes" in lk:
                cur = (lk.get("h2d_bytes") or 0, lk.get("d2h_bytes") or 0, lk.get("ar_calls") or 0, now)
                if self._link and cur[0] >= self._link[0] and now > self._link[3]:
                    span = now - self._link[3]
                    self.link = {"h2d_gbs": (cur[0] - self._link[0]) / span / 1e9,
                                 "d2h_gbs": (cur[1] - self._link[1]) / span / 1e9,
                                 "ar_per_s": (cur[2] - self._link[2]) / span,
                                 "world": lk.get("world")}
                self._link = cur
            d["link"] = self.link
        # ---- what the command line says (VllmProbe read vLLM's flags here)
        cmd = self._cmdline()
        flags = dict(_parse_cmdline_flags(cmd))
        try:
            self.ctx = int(flags.get("--max-model-len"))
        except (TypeError, ValueError):
            pass
        d["ctx"] = self.ctx
        d["spec_type"], d["spec_head"], d["spec_nmax"] = radiance_spec_from_cmd(cmd)
        re_ = flags.get("--reasoning-effort")
        d["reasoning_format"] = f"effort {re_}" if isinstance(re_, str) else None
        d["fleet"] = self.fleet
        self.state = d
        return d


class TharelProbe(VllmProbe):
    """Reads Tharel, a Rust engine. Its `tharel_*` metrics say the same things as vLLM's
    under other names, so they are renamed and everything VllmProbe computes applies.

    * tharel_generated_tokens_total advances every engine step, so its slope is the live
      generation rate. tharel_prompt_tokens_total advances when a request is accepted.
    * The KV cache is counted in blocks of 32 tokens. Available blocks include those
      that only the prefix cache holds, so "used" is what running requests hold.
    * The times (first token, per token, prefill, request) are sums and counts, which
      an older Tharel does not export: those fields are then dashes.
    * The server listens before it loads the model and answers nothing until it has, so
      a server that has never answered and times out is loading, not failing."""

    _GEN_COUNTER = "vllm:generation_tokens_total"
    # The longest a read without a new engine step is taken as "nothing new". A step of
    # the CPU backend takes up to seconds, a GPU's milliseconds.
    _STEP_WAIT = 5.0
    _REJECT_COUNTERS = ("tharel_queue_full_total",)
    _BLOCK = 32                            # tokens (BLOCK in src/model/qwen3.rs)
    # vLLM's name for each of Tharel's
    _NAMES = {
        "tharel_running": "vllm:num_requests_running",
        "tharel_waiting": "vllm:num_requests_waiting",
        "tharel_generated_tokens_total": "vllm:generation_tokens_total",
        "tharel_prompt_tokens_total": ("vllm:prompt_tokens_total",
                                       "vllm:prefix_cache_queries_total",
                                       "vllm:request_prompt_tokens_sum"),
        "tharel_accepted_total": "vllm:request_prompt_tokens_count",
        "tharel_reused_tokens_total": ("vllm:prompt_tokens_cached_total",
                                       "vllm:prefix_cache_hits_total"),
        "tharel_prefill_computed_tokens_total": "vllm:request_prefill_kv_computed_tokens_sum",
        "tharel_prefill_seconds_sum": "vllm:request_prefill_time_seconds_sum",
        "tharel_prefill_seconds_count": "vllm:request_prefill_time_seconds_count",
        "tharel_time_to_first_token_seconds_sum": "vllm:time_to_first_token_seconds_sum",
        "tharel_time_to_first_token_seconds_count": "vllm:time_to_first_token_seconds_count",
        "tharel_time_per_output_token_seconds_sum":
            "vllm:request_time_per_output_token_seconds_sum",
        "tharel_time_per_output_token_seconds_count":
            "vllm:request_time_per_output_token_seconds_count",
        "tharel_request_seconds_sum": "vllm:e2e_request_latency_seconds_sum",
        "tharel_request_seconds_count": "vllm:e2e_request_latency_seconds_count",
    }

    def __init__(self, port="8000", host="127.0.0.1"):
        super().__init__(port, host)
        self._answered = False             # it has answered at least once
        self._auth = False                 # /metrics refused the key
        self._tpot = None                  # per-token (sum, count) last tick
        self._first = None                 # (computed, reused) at first tokens, last tick
        self._reused = None                # recent reuse from those
        self._step = None                  # (step seconds, steps) last tick
        self.step_ms = None
        self._seen = (None, 0.0)           # steps at the last read that counted, and when
        self._info = {}                    # the labels of tharel_info
        self._pid = None
        self.server_pid = None             # the process this probe was made for

    def _blank(self):
        d = super()._blank()
        d.update(loading=False, auth_failed=False, format=None, kv_type=None, backend=None,
                 device=None, gpu_bus=None, refused=None, cancelled=None, step_ms=None,
                 no_prefill_metric=False)
        return d

    def _cmdline(self):
        if self._cmd is None or time.monotonic() - self._cmd_at > self._CMD_TTL:
            self._pid, cmd = _tharel_proc_for_port(self.port)
            self._cmd = cmd or []
            self._cmd_at = time.monotonic()
        return self._cmd

    def _parse_metrics(self, raw):
        self._auth = "invalid_api_key" in raw
        m = prom_parse(raw)
        if "tharel_running" not in m:
            return m
        for ours, theirs in self._NAMES.items():
            if ours in m:
                for name in ((theirs,) if isinstance(theirs, str) else theirs):
                    m[name] = m[ours]
        total, free = m.get("tharel_total_blocks"), m.get("tharel_available_blocks")
        if total and free and total[0][1] > 0:
            m["vllm:kv_cache_usage_perc"] = [({}, 1.0 - free[0][1] / total[0][1])]
            m["vllm:cache_config_info"] = [
                ({"kv_cache_size_tokens": str(int(total[0][1]) * self._BLOCK)}, 1.0)]
        outcomes = [({"finished_reason": why}, v) for name, why in
                    (("tharel_finished_total", "stop"), ("tharel_cancelled_total", "abort"))
                    for _, v in m.get(name) or ()]
        if outcomes:
            m["vllm:request_success_total"] = outcomes
        return m

    def _nothing_new(self, m, now):
        """Tharel's counters and gauges move when a step ends. A read between two steps
        of a busy server would show no new token, which the base class takes for a
        prefill: with steps longer than the refresh there was never a live rate."""
        steps = sum(v for _, v in m.get("tharel_steps_total") or ())
        busy = any(v > 0 for _, v in m.get("tharel_running") or ())
        if (busy and self.state.get("alive") and not self.state.get("stale")
                and steps == self._seen[0] and now - self._seen[1] < self._STEP_WAIT):
            return True
        self._seen = (steps, now)
        return False

    def _backoff(self):
        s = super()._backoff()
        if not self._answered:
            s["loading"], s["phase"] = True, "loading"
        return s

    def sample(self):
        d = super().sample()
        if d.get("loading"):
            # inside the retry wait, the base class names the wait instead
            d["phase"] = "loading"
        cmd = self._cmdline()
        flags = dict(_parse_cmdline_flags(cmd))
        d["auth_failed"] = self._auth and bool(d.get("metrics_off"))
        try:
            self.ctx = self.ctx or int(flags.get("--context"))
        except (TypeError, ValueError):
            pass
        d["ctx"] = self.ctx
        # what the command line says, until the server says it itself
        d["backend"] = self._info.get("backend") or flags.get("--backend") or ("cpu" if cmd else None)
        d["kv_type"] = self._info.get("cache") or flags.get("--cache")
        d["format"] = self._info.get("format") or (
            tharel_saved_format(cmd, self._pid) if cmd else None)
        if d["backend"] == "hip":
            d["device"] = self._info.get("device") or flags.get("--device") or "0"
        d["gpu_bus"] = self._info.get("bus")
        if not d.get("alive") or d.get("stale") or d.get("metrics_off"):
            self.state = d
            return d
        self._answered = True
        m = self._m
        info = m.get("tharel_info")
        if info:
            self._info = info[0][0]
            d["backend"] = self._info.get("backend") or d["backend"]
            d["kv_type"] = self._info.get("cache")
            d["format"] = self._info.get("format")
            d["device"] = self._info.get("device")
            d["gpu_bus"] = self._info.get("bus")

        def tot(name):
            rows = m.get(name)
            return sum(v for _, v in rows) if rows else None

        for key, name in (("refused", "tharel_refused_total"), ("cancelled", "tharel_cancelled_total")):
            v = tot(name)
            d[key] = None if v is None else int(v)
        # the share of hits: an evicted request that starts again counts its hits again
        if d.get("reuse") is not None:
            d["reuse"] = min(1.0, d["reuse"])
        d["no_prefill_metric"] = tot("tharel_prefill_seconds_count") is None
        # ---- the rate and reuse of the requests that just ended or got a first token
        pair = (tot("tharel_time_per_output_token_seconds_sum"),
                tot("tharel_time_per_output_token_seconds_count"))
        if None not in pair:
            if pair[1] and pair[0] > 0:
                d["tg_life"] = pair[1] / pair[0]
            if self._tpot and pair[1] > self._tpot[1] and pair[0] > self._tpot[0]:
                self.tg_last = (pair[1] - self._tpot[1]) / (pair[0] - self._tpot[0])
                d["tg_last"] = self.tg_last
            self._tpot = pair
        first = (tot("tharel_prefill_computed_tokens_total"),
                 tot("tharel_prefill_reused_tokens_total"))
        if None not in first:
            # reused_tokens_total moves a step later than prompt_tokens_total, so the
            # base class would read a fresh prompt as one with no hits. These two move
            # together, when a request gets its first token.
            if self._first and first[0] >= self._first[0] and first[1] >= self._first[1]:
                computed, reused = first[0] - self._first[0], first[1] - self._first[1]
                if computed + reused > 0:
                    self._reused = {"frac": reused / (computed + reused),
                                    "tokens": int(computed + reused), "at": time.time()}
            self._first = first
            self.reuse_recent = d["reuse_recent"] = self._reused
        # ---- mean engine step, all steps
        ss, sn = tot("tharel_step_seconds_total"), tot("tharel_steps_total")
        if ss is not None and sn:
            if self._step and sn > self._step[1] and ss >= self._step[0]:
                self.step_ms = 1000.0 * (ss - self._step[0]) / (sn - self._step[1])
            elif self.step_ms is None or (self._step and sn < self._step[1]):
                self.step_ms = 1000.0 * ss / sn
            self._step = (ss, sn)
        d["step_ms"] = self.step_ms
        d["spec_type"] = d["spec_head"] = d["spec_nmax"] = None
        self.state = d
        return d


def sample_llama_fleet(explicit_port=None):
    """Sample every running llama-server at once. A probe is kept per port and reused
    between ticks (so its rolling rate survives), created when a server appears and
    dropped when it exits. `explicit_port` FOCUSES on one port: only that server is
    probed and returned, and it is probed even if discovery did not find it. Returns one
    state dict per server, tagged with pid, port, and whether more than one server is
    present (which the UI uses to reveal per-server labels)."""
    servers = discover_llama_servers()
    if explicit_port:
        # Focus means focus. This argument used to only ever append: nothing here, in
        # _collect or in the draw loop filtered the list, so asking for one port on a
        # machine running four still drew four panels, and an unrecognised port drew five.
        # The help text has always claimed otherwise, and both halves of what it claims
        # hold together, so nothing has to be traded: filter to the requested port, and if
        # discovery missed it, probe it anyway. This function is the single point all
        # three surfaces pass through, the panel through the feed thread, --once and
        # --line through the collector, and --probe directly, so the filter cannot be
        # bypassed by forgetting a caller.
        # str().strip() because discovery yields ports as strings while a caller may hand
        # in an integer: comparing the wrong types would match nothing and draw an empty
        # panel, which is worse than the defect being fixed.
        want = str(explicit_port).strip()
        servers = [s for s in servers if s["port"] == want] or [
            {"pid": "?", "port": want, "host": "127.0.0.1", "model_hint": ""}]
    active, todo = set(), []
    for srv in servers:
        port = srv["port"]
        active.add(port)
        cls = {"vllm": VllmProbe, "radiance": RadianceProbe,
               "tharel": TharelProbe}.get(srv.get("kind"), LlamaProbe)
        pr = _probes.get(port)
        # A Tharel restarted on its port is a new server: it must read as loading, and
        # keep no rate of the old one. It can restart between two ticks.
        restarted = cls is TharelProbe and pr is not None and pr.server_pid != srv["pid"]
        if pr is None or type(pr) is not cls or restarted:
            pr = _probes[port] = cls(port, srv["host"])
            if cls is TharelProbe:
                pr.server_pid = srv["pid"]
        todo.append((srv, pr))
    # Probe every server at once. Read one after another, a single server that has
    # stopped answering costs every other server its own timeout: one silent server
    # holding each pass for 2.5 s made three healthy ones refresh several times slower
    # than they could. That coupling is also what forced the retry ladder to back away
    # for many seconds at a time, which risks missing the moment the slow one recovers.
    # With the fan-out a failing probe costs nothing but its own thread, so the ladder
    # stays short. Probes are created above, in this thread: each one is then touched by
    # exactly one worker, and the _probes dict itself is never mutated concurrently.
    results = [None] * len(todo)

    def _one(i, pr):
        try:
            results[i] = pr.sample()
        except Exception:
            results[i] = None

    ths = [threading.Thread(target=_one, args=(i, pr), daemon=True)
           for i, (_s, pr) in enumerate(todo)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout=10.0)
    out = []
    for (srv, pr), d in zip(todo, results):
        if d is None:                      # worker still stuck or it raised
            d = dict(pr._blank()); d.update(pr.state or {})
            d["phase"], d["stale"] = "not answering", True
        d["pid"], d["port"] = srv["pid"], srv["port"]
        d["flavor"] = srv.get("flavor", "llama.cpp")
        if not d.get("model"):
            d["model"] = srv["model_hint"]
        out.append(d)
    for k in [k for k in _probes if k not in active]:
        del _probes[k]
    for d in out:
        d["multi"] = len(out) > 1
    return out


def endpoint_row(d):
    """One server as a row of the endpoints table: is it answering, does it answer
    requests, how long do they take, how fast is it, and how much of each prompt the cache
    saved. Every figure keeps the contract: None where nothing measured it, with `why`
    saying so, and a real zero where one was measured.

    Scopes differ by engine and are reported in the row. vLLM, radiance and Tharel keep
    lifetime counters, so their latency average and cache share are since the server started;
    llama.cpp has neither a latency histogram nor a request-outcome counter, so its
    latency is over the requests this process watched finish and it has no response rate.
    The speed avg/max are over this model's generating ticks (or completed prefills) in
    the recorded history, the same series the server panel's median is drawn from."""
    port = d.get("port")
    health = ("loading" if d.get("loading") else "offline" if not d.get("alive")
              else "no answer" if d.get("stale") else "no metrics" if d.get("metrics_off")
              else "healthy")
    _lo, tg_avg, tg_max = _extremes(f"tg_gen@{port}")
    _lo, pp_avg, pp_max = _extremes(f"pp_gen@{port}")
    live = d.get("alive") and not d.get("stale")
    tg_live = d.get("tg") if live else None
    pp_live = d.get("pp") if live else None
    lifetime = d.get("flavor") in ("vLLM", "radiance", "Tharel")
    pt, ct = d.get("prompt_total"), d.get("cached_total")
    if lifetime:
        cache_avg = min(1.0, ct / pt) if pt and ct is not None else d.get("reuse")
    else:
        cache_avg = d.get("reuse")
    rr = d.get("reuse_recent")
    o = d.get("outcomes")
    return {
        "port": port, "name": f"{d.get('flavor') or 'llama.cpp'} :{port}",
        "flavor": d.get("flavor") or "llama.cpp", "model": d.get("model") or "",
        "version": d.get("engine_version"), "health": health, "phase": d.get("phase"),
        "active": d.get("active"), "queued": d.get("queued"),
        "resp_rate": d.get("resp_rate"), "outcomes": o,
        "resp_why": None if d.get("resp_rate") is not None else (
            "llama.cpp exports no request outcomes" if not lifetime
            else "no requests yet" if o is not None and not sum(o.values())
            else "server exports no failure counter" if o is not None
            else "no request counter"),
        "lat_avg": d.get("e2e_avg"), "lat_peak": d.get("e2e_peak"), "lat_last": d.get("e2e_last"),
        "lat_scope": "since server start" if lifetime else "requests seen by llamagputop",
        "tg": tg_live, "tg_last": d.get("tg_last"), "tg_avg": tg_avg, "tg_max": tg_max,
        "pp": pp_live, "pp_last": d.get("pp_last"), "pp_avg": pp_avg, "pp_max": pp_max,
        "cache_recent": rr.get("frac") if rr else None, "cache_recent_at": rr.get("at") if rr else None,
        "cache_avg": cache_avg,             # every engine's cache counters are since server start
    }


# ------------------------------------------------------------------- --probe
def probe():
    """Print everything the data layer sees. Used to validate portability without
    the TUI."""
    gpus, feeds = discover_gpus()
    for f in feeds.values():
        f.start()
    print(f"GPUs discovered: {len(gpus)}")
    time.sleep(2.5)                              # let the feeds warm up
    cpu_sample(); time.sleep(0.5)                # util needs two samples
    for g in gpus:
        s = g.sample()
        vram = (f"{s.get('vram_used')}/{s.get('vram_total')} MiB"
                if s.get("vram_total") else "—")
        print(f"\n[{s['vendor']}] {s['name']}")
        print(f"   util={s.get('util')}%  vram={vram}  temp={s.get('temp_main')}C"
              f"  power={_n(s.get('power'), 1)}W/{s.get('power_cap')}  "
              f"clk={s.get('sclk')}/{s.get('mclk')}MHz")
        if s.get("throttle"):
            print(f"   throttling: {', '.join(s['throttle'])}")
        if s.get("metrics_version"):
            print(f"   gpu_metrics v{s['metrics_version']}")
    c = cpu_sample()
    print(f"\n[CPU] {c['name']}")
    print(f"   util={c['util']:.0f}%  temp={c['temp']}C  freq={c['freq']}MHz  "
          f"power={c['power']}W (rapl:{'yes' if c['rapl_present'] else 'no'})  load={c['loadavg']}")
    m = mem_sample()
    print(f"\n[MEM] free {m['free']} / {m['total']} MiB  swap {m['swap_used']}/{m['swap_total']}")
    port = next((a for a in sys.argv[1:] if a.isdigit()), None)
    fleet = sample_llama_fleet(port)
    if not fleet:
        print("\n[llama.cpp] no server found")
    for ll in fleet:
        print(f"\n[{ll.get('flavor') or 'llama.cpp'} :{ll['port']}] pid={ll['pid']} alive={ll['alive']} "
              f"model={ll['model'] or '—'} phase={ll['phase']} "
              f"pp={_n(ll.get('pp'))}/last {_n(ll.get('pp_last'))} "
              f"tg={_n(ll.get('tg'), 1)}/last {_n(ll.get('tg_last'), 1)} "
              f"ctx={ll.get('ctx')} tot={ll.get('ctx_total')} slots={ll.get('slots')} "
              f"metrics_off={ll.get('metrics_off')} spec={ll['spec']} "
              f"head={ll['spec_head']} type={ll['spec_type']}")
    for f in feeds.values():
        f.stop = True


# =========================================================== history & stats
HIST = {}
_probes = {}            # port -> LlamaProbe, reused across ticks and pruned when a server exits
_model_ports = {}       # port -> last model seen, to reset that server's median on a swap
_last_pp = {}           # port -> last prefill speed recorded, so only fresh prefills are logged
_port_seen = {}         # port -> time a live server was last seen (survives brief restarts)
_session = {"start": None, "t": None, "energy_j": 0.0}   # cumulative energy since launch


def record(key, value):
    """Append one sample to a series. NON-FINITE VALUES NEVER GET IN, and this is the only
    door, so no series can hold one. `float()` accepts the strings "nan" and "inf" without
    raising, and three readers parse external tools that way, intel_gpu_top, nvtop and
    nvidia-smi, so a sensor printing either would put it straight into the history; the
    `num()` helper on the nvidia side only catches ValueError, which those do not raise.
    Downstream a NaN raised ValueError inside the sparkline and an inf raised OverflowError
    in the step ladder, either of which kills the whole interface. The existing `sane()`
    guard does not cover this path: it is applied to clocks, temperatures, watts and
    voltage, not to utilisation or VRAM, which are exactly what is charted.
    A bad sample HOLDS THE PREVIOUS ONE rather than being dropped: this is a fixed-cadence
    series where one column is one tick, so a missing sample still has to occupy its
    column, and holding is what the tool already does elsewhere for an out-of-range read."""
    s = HIST.setdefault(key, deque(maxlen=3600))
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        # Nothing to hold is not a zero. The fallback used to end in 0 when the series
        # was still empty, so the first bad sample became a fabricated zero, and on a
        # source that never answers at all every sample took that branch and the whole
        # row charted as a measured flat line. An empty series is simply not drawn, so
        # the row appears once there is something true to put in it. Holding behaves
        # exactly as before the moment a real sample exists.
        if not s:
            return
        value = s[-1]
    s.append(value)


def median_dev(key, window=60):
    """Median and standard deviation of the RECENT samples (last `window`), not the
    whole history, over thousands of samples the median is so stable it looks
    frozen, and what you want on screen is generation right now."""
    import statistics
    s = HIST.get(key)
    if not s or len(s) < 2:
        return None, None
    from itertools import islice
    v = list(islice(s, max(0, len(s) - window), len(s)))
    if len(v) < 2:
        return None, None
    return statistics.median(v), statistics.pstdev(v)


def _extremes(key):
    """min, mean, max over the whole recorded history of a series, the spread the
    summary tiles and the trend peaks are drawn from. None when nothing is recorded."""
    s = HIST.get(key)
    if not s:
        return None, None, None
    v = list(s)
    return min(v), sum(v) / len(v), max(v)


# =============================================================== curses render
import curses

OK = WARN = CRIT = DIM = SER = 0
# green -> amber -> red for temperatures, filled in when the terminal has 256 colours;
# without it a temperature falls back to OK / WARN / CRIT on the same scale
TEMP_RAMP = []
TEMP_RAMP_256 = (40, 112, 184, 214, 208, 202, 196)   # amber (214) sits at the middle
BLOCKS = "▏▎▍▌▋▊▉█"


def _bar(value, total, width, attr):
    if width <= 0:
        return [("", 0)]
    if not total:
        return [("░" * width, DIM)]
    p = max(0.0, min(1.0, value / total)) * width
    full = int(p)
    s = "█" * full
    if full < width:
        frac = p - full
        s += BLOCKS[int(frac * 8)] if frac > 0.06 else "░"
        s += "░" * (width - full - 1)
    return [(s[:width], attr)]


def _wwidth(s):
    """Display width of a string in terminal cells. Nearly every glyph here is narrow
, box drawing, blocks, sparklines, ·°±→… all take one cell, but the warning sign
    ⚠ (U+26A0) is emoji-class and most terminals draw it two cells wide. Counting it
    as one is what lands a box border a column early. Combining marks and the emoji
    variation selector take no cell. Over-counting a hair is safe (it only opens a
    gap); under-counting corrupts the borders, so ⚠ is treated as the wider case."""
    n = 0
    for ch in s:
        o = ord(ch)
        if o == 0xFE0F or 0x300 <= o <= 0x36F:
            continue
        n += 2 if o == 0x26A0 else 1
    return n


def _wtrim(s, width):
    """Trim a string to at most `width` display cells (not characters)."""
    out, n = [], 0
    for ch in s:
        cw = _wwidth(ch)
        if n + cw > width:
            break
        out.append(ch)
        n += cw
    return "".join(out)


def _cellw(cell):
    """Display width of a cell, a list of (text, attr) segments drawn as a unit."""
    return sum(_wwidth(t) for t, _ in cell)


def _flow(cells, width, sep=" │ "):
    """Pack a list of cells (each a segment list) into as few rows as possible without
    any row exceeding `width` cells, greedily, keeping order. This is what lets a
    section lay its metrics out HORIZONTALLY on a wide terminal, util, vram, temp and
    clock share one line, and reflow onto more lines as the terminal narrows, instead
    of one metric per line wasting the width. Cells are divided by a dim separator so a
    dense row still reads as distinct fields. Empty cells are skipped."""
    cells = [c for c in cells if c and _cellw(c) > 0]
    rows, cur, cw, sw = [], [], 0, _wwidth(sep)
    for cell in cells:
        cwidth = _cellw(cell)
        if cur and cw + sw + cwidth > width:
            rows.append(cur)
            cur, cw = [], 0
        if cur:
            cur.append((sep, DIM))
            cw += sw
        cur.extend(cell)
        cw += cwidth
    if cur:
        rows.append(cur)
    return rows


def _put(w, y, x, segs, limit):
    """Draw a list of (text, attr) segments, clipping at `limit` columns. Column
    bookkeeping is by display width, not character count, so a wide glyph advances
    the cursor by what it actually occupies and the borders stay aligned."""
    h, W = w.getmaxyx()
    limit = min(limit, W - 1)
    for text, attr in segs:
        if x >= limit:
            break
        if not text:
            continue          # an empty segment (e.g. a full sparkline's zero-width pad)
        tw = _wwidth(text)     # is a no-op, NOT a reason to stop drawing the rest of the row
        if x + tw > limit:
            text = _wtrim(text, max(0, limit - x - 1)) + "…"
            tw = _wwidth(text)
        try:
            w.addnstr(y, x, text, limit - x, attr)
        except curses.error:
            pass
        x += tw
    return x


def _box(w, y, x, width, height, title, note=""):
    top = "╭─ " + title + " "
    note = f" {note} " if note else ""
    fill = max(0, width - len(top) - len(note) - 2)
    _put(w, y, x, [(top + "─" * fill, DIM)], x + width)
    if note:
        _put(w, y, x + len(top) + fill, [(note, DIM)], x + width)
    _put(w, y, x + width - 2, [("─╮", DIM)], x + width + 1)
    for i in range(1, height - 1):
        _put(w, y + i, x, [("│", DIM)], x + 1)
        _put(w, y + i, x + width - 1, [("│", DIM)], x + width)
    _put(w, y + height - 1, x, [("╰" + "─" * (width - 2) + "╯", DIM)], x + width + 1)


def _temp_scale(crit=None):
    """(green, amber, red) points of a sensor's colour scale in °C. Red is 90 °C, or 5 °C
    under a declared critical limit that is lower (drives); amber is 10 °C under red and
    green 30 °C under it. The dashboard draws the same scale."""
    hi = min(90, crit - 5) if crit else 90
    return hi - 30, hi - 10, hi


def _temp_heat(t, crit=None):
    """Where t sits on its scale: 0 up to green, 0.5 at amber, 1 from red."""
    lo, mid, hi = _temp_scale(crit)
    if t <= lo:
        return 0.0
    if t >= hi:
        return 1.0
    if t < mid:
        return 0.5 * (t - lo) / (mid - lo)
    return 0.5 + 0.5 * (t - mid) / (hi - mid)


def _temp_attr(t, crit=None):
    if t is None:
        return DIM
    h = _temp_heat(t, crit)
    if TEMP_RAMP:
        a = TEMP_RAMP[round(h * (len(TEMP_RAMP) - 1))]
        return a | curses.A_BOLD if h >= 1 else a
    return CRIT if h >= 1 else WARN if h >= 0.5 else OK


def _temp_attr_th(t, thresholds):
    """Colour a temperature against the driver-declared (critical, emergency) points:
    the critical one pulls the red point down when it is below 95 °C."""
    return _temp_attr(t, (thresholds or (0, 0))[0])


def _gtt_status(gtt, vram_free):
    """High GTT is not automatically 'model evicted from VRAM'. If the free VRAM
    would fit the GTT, the kernel never had a reason to evict, it is host memory by
    choice (pinned transfer buffers, the embedding table) and -ts won't move it."""
    if gtt < 1000:
        return None
    if vram_free is not None and vram_free >= gtt:
        return (f"{gtt} MiB host memory, not eviction", WARN if gtt >= 3000 else OK)
    return (f"⚠ {gtt} MiB read via PCIe (spilled)", CRIT if gtt >= 3000 else WARN)


def _util_attr(u):
    return CRIT if (u or 0) >= 95 else WARN if (u or 0) >= 80 else OK


def _gpu_rows(s, width, idx=0):
    """One GPU, packed horizontally: the activity bars (util, vram) lead, then the
    utilisation average, temperatures, clocks, power, voltage and fan flow onto the
    same line while they fit and wrap onto the next when they don't. The GTT/eviction
    verdict, the PCIe link and any throttle reasons are full sentences, so they keep
    their own lines below."""
    inner = width - 4
    bw = max(8, min(14, inner // 6))
    cells = []
    u = s.get("util")
    cells.append([("util ", DIM)] + _bar(u or 0, 100, bw, _util_attr(u))
                 + [(f" {u:>3.0f}%" if u is not None else " —", 0)])
    _mn, avg, _mx = _extremes(f"gpu{idx}_util")
    if avg is not None:
        cells.append([("avg ", DIM), (f"{avg:.0f}%", DIM)])
    if s.get("mem_util") is not None:
        cells.append([("mem ", DIM), (f"{s['mem_util']:.0f}%", 0)])
    if s.get("media_activity") is not None:
        cells.append([("media ", DIM), (f"{s['media_activity']}%", 0)])
    vt, vu = s.get("vram_total"), s.get("vram_used")
    if vt:
        fr = (vu or 0) / vt
        c = CRIT if fr >= 0.92 else WARN if fr >= 0.80 else OK
        cells.append([("vram ", DIM)] + _bar(vu or 0, vt, bw, c)
                     + [(f" {int(vu or 0)}/{int(vt)} MiB", 0)])
    temps = s.get("temp") or {}
    crit = s.get("temp_crit") or {}
    for label, v in temps.items():
        if v is not None:
            cells.append([(f"{label} ", DIM), (f"{v}°C", _temp_attr_th(v, crit.get(label)))])
    # `is not None`: a gated GPU really does sit at 0 MHz, and a truthy test hid the row
    # entirely, the same shape as the stopped fan a few boxes further down.
    if s.get("sclk") is not None:
        cells.append([("core ", DIM), (f"{s['sclk']} MHz", 0)])
    if s.get("mclk"):
        cells.append([("vmem ", DIM), (f"{s['mclk']} MHz", 0)])
    if s.get("fclk"):
        cells.append([("fclk ", DIM), (f"{s['fclk']} MHz", 0)])
    if s.get("socclk"):
        cells.append([("soc ", DIM), (f"{s['socclk']} MHz", 0)])
    if s.get("power") is not None:
        cap = f"/{s['power_cap']:.0f}" if s.get("power_cap") else ""
        cells.append([("power ", DIM), (f"{s['power']:.0f}{cap} W", 0)])
    if s.get("voltage"):
        cells.append([("vdd ", DIM), (f"{s['voltage']} mV", 0)])
    if s.get("fan_rpm") is not None:      # 0 rpm is a stopped fan, not a missing sensor
        pct = f" ({s['fan_pct']}%)" if s.get("fan_pct") is not None else ""
        cells.append([("fan ", DIM), (f"{s['fan_rpm']} rpm{pct}", 0)])
    if s.get("freq_max"):
        cells.append([("range ", DIM),
                      (f"{s.get('freq_min')}–{s.get('freq_max')} eff {s.get('freq_eff')} MHz", DIM)])
    rows = _flow(cells, inner)
    if s.get("gtt_used") is not None and s.get("gtt_total"):
        st = _gtt_status(s["gtt_used"], s.get("vram_free"))
        if st:
            rows.append([("gtt   ", DIM), (st[0], st[1])])
    if s.get("suspended"):
        rows.append([("state ", DIM), ("runtime suspended", DIM)])
    if s.get("throttle"):
        rows.append([("⚠ ", WARN), ("throttling: " + ", ".join(s["throttle"]), WARN)])
    # Why the empty fields are empty. The README promises "a dash with a reason", and the
    # llama.cpp side keeps that promise (see _why); the card panel did not, and worse, a
    # field with no source did not even leave a dash, the cells are added inside `if vt:`
    # and friends, so they vanished. A silent absence reads worse than a dash: nothing
    # tells you whether the card is idle, a program is missing, or the tool is broken.
    # One line, grouped by reason, not a note per cell: _flow wraps, so every extra cell
    # costs a row on a narrow terminal, and the common case (one missing program taking out
    # every field) collapses to a single short line. Fixed field order, not dict order, so
    # the line does not reshuffle between ticks.
    needs = s.get("needs") or {}
    if needs:
        by_reason = {}
        for f in ("util", "vram", "temp", "power", "clocks"):
            if f in needs:
                by_reason.setdefault(needs[f], []).append(f)
        cells = [[(", ".join(fs), 0), (" — ", DIM), (why, DIM)]
                 for why, fs in by_reason.items()]
        lab = 8
        for i, r in enumerate(_flow(cells, inner - lab)):
            rows.append(([(f"{'no data':<{lab}}", DIM)] if i == 0 else [(" " * lab, 0)]) + r)
    return rows


def _cpu_rows(c, width):
    """The CPU packed onto as few lines as the width allows, utilisation (with its
    session average), frequency, every temperature the sensor exposes, package power
    and the load average, flowing horizontally instead of one metric per line."""
    inner = width - 4
    bw = max(8, min(14, inner // 6))
    u = c.get("util")
    cells = [[("use ", DIM)] + _bar(u or 0, 100, bw, _util_attr(u)) + [(f" {u or 0:>3.0f}%", 0)]]
    _mn, avg, _mx = _extremes("cpu_util")
    if avg is not None:
        cells.append([("avg ", DIM), (f"{avg:.0f}%", DIM)])
    if c.get("freq"):
        cells.append([("freq ", DIM), (f"{c['freq']} MHz", 0)])
    for label, v in (c.get("temps") or {}).items():
        if v is not None:
            cells.append([(f"{label} ", DIM), (f"{v}°C", _temp_attr(v))])
    if c.get("power") is not None:
        cells.append([("power ", DIM), (f"{c['power']:.0f} W", 0)])
    elif c.get("rapl_present"):
        cells.append([("power ", DIM), ("— needs root", DIM)])
    la = c.get("load") or []
    if la:
        cells.append([("load ", DIM), (" ".join(la), 0), (" 1·5·15m", DIM)])
    return _flow(cells, inner)


def _mem_rows(m, width):
    inner = width - 4
    bw = max(8, min(14, inner // 6))
    used = m["total"] - m["free"]
    c = CRIT if m["free"] < 1200 else WARN if m["free"] < 2500 else OK
    cells = [[("ram ", DIM)] + _bar(used, m["total"] or 1, bw, c)
             + [(f" {m['free']} free / {m['total']} MiB", 0)]]
    cells.append([("cached ", DIM), (f"{m['cached']} MiB", 0)])
    cells.append([("buffers ", DIM), (f"{m['buffers']}", 0)])
    cells.append([("dirty ", DIM), (f"{m['dirty']}", 0)])
    cells.append([("committed ", DIM), (f"{m['committed']} MiB", 0)])
    if m["swap_total"]:
        cells.append([("swap ", DIM), (f"{m['swap_used']}/{m['swap_total']} MiB", 0)])
        if m.get("zram_orig"):
            cells.append([("zram ", DIM),
                          (f"{m['zram_orig']}→{m['zram_compr']} MiB ({m['zram_ratio']:.1f}x)", 0)])
        if m.get("disk_swap_total"):
            cells.append([("on-disk ", DIM), (f"{m['disk_swap']}/{m['disk_swap_total']} MiB", 0)])
    return _flow(cells, inner)


def _disk_rows(dk, width):
    """One line per drive (model, I/O, busy, temperature), then one per filesystem with a
    space bar. A drive with no rate yet says so instead of drawing zeros."""
    inner = width - 4
    if not dk or (not dk.get("disks") and not dk.get("fs")):
        return [[("no block devices readable", DIM)]]
    rows = []
    for d in dk.get("disks") or ():
        cells = [[(f"{d['model'][:24]:<24} ", 0), (f"{_gib(d['size'])} GiB", DIM)]]
        if d.get("read_mbs") is None:
            cells.append([("rates from the next tick", DIM)])
        else:
            cells.append([("r ", DIM), (f"{d['read_mbs']:.1f}", 0), (" w ", DIM),
                          (f"{d['write_mbs']:.1f}", 0), (" MB/s", DIM)])
            cells.append([(f"{(d['read_iops'] or 0) + (d['write_iops'] or 0):.0f}", 0),
                          (" IOPS", DIM)])
            b = d["busy"]
            cells.append([("busy ", DIM), (f"{b:.0f}%", WARN if b >= 80 else 0)])
        if d.get("temp") is not None:
            cells.append([(f"{d['temp']}°C", _temp_attr(d["temp"], d.get("temp_crit") or 85))])
        rows += _flow(cells, inner)
    bw = max(8, min(14, inner // 6))
    for f in dk.get("fs") or ():
        pct = f["used_pct"]
        c = CRIT if pct >= 95 else WARN if pct >= 85 else OK
        where = "network" if f.get("network") else (f.get("on") or f["source"])
        cells = [[(f"{f['mount'][:22]:<22} ", 0)] + _bar(f["used"], f["total"], bw, c)
                 + [(f" {_gib(f['used'])}/{_gib(f['total'])} GiB {pct:.0f}%", 0)],
                 [("on ", DIM), (str(where)[:30], DIM)]]
        rows += _flow(cells, inner)
    return rows


_power_peak = [0.0]


def _fmt_dur(seconds):
    """Seconds as a compact h/m/s string for the session clock."""
    s = int(seconds)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def system_power(gpus_data, cpu):
    """Total watts the machine draws right now, summed from every meter it actually exposes,
    one term per GPU the tool discovered, plus the CPU package via RAPL. Nothing about the
    hardware is named or assumed: it adds whatever discover_gpus() returned, so the same code
    is right on a one-GPU laptop and on a four-GPU server, and picks up a new card for free.
    Returns (watts, missing): `missing` names any component that HAS a meter the tool could
    not read (the CPU when RAPL is root-only and not yet opened), so a figure covering only
    part of the box is never passed off as the whole-system draw."""
    total, missing = 0.0, []
    for s in gpus_data:
        if s.get("power") is not None:
            total += s["power"]
    if cpu.get("power") is not None:
        total += cpu["power"]
    elif cpu.get("rapl_present"):
        missing.append("CPU (needs root)")
    return total, missing


def _power_rows(gpus_data, cpu, llamas, width):
    """Electrical overview laid out horizontally: each readable watt meter as a compact
    cell (the point is the whole picture, not one reading), then a prominent TOTAL with
    its session average and peak, and, when a server is generating, the fleet's energy
    efficiency: how many tokens per second we get for each kilowatt drawn (t/s per kW,
    which is the same number as tokens per kJ)."""
    inner = width - 4
    total, missing = system_power(gpus_data, cpu)
    parts = []
    for s in gpus_data:
        if s.get("power") is not None:
            parts.append((s["vendor"], s["power"], s.get("power_cap")))
    if cpu.get("power") is not None:
        parts.append(("CPU", cpu["power"], None))
    if not parts:
        return [[("no readable power sensors (GPU hwmon / CPU RAPL, the latter often "
                  "needs root)", DIM)]]
    _power_peak[0] = max(_power_peak[0], total)
    cells = []
    for label, wv, cap in parts:
        span = cap or 300
        col = CRIT if wv >= span * 0.95 else WARN if wv >= span * 0.80 else OK
        cap_txt = f"/{cap:.0f}" if cap else ""
        cells.append([(f"{label} ", DIM), (f"{wv:.0f}{cap_txt} W", col)])
    rows = _flow(cells, inner)
    _pmn, pavg, ppk = _extremes("power_series")
    tot = [("total ", DIM), (f"{total:.0f} W", curses.A_BOLD)]
    if pavg:
        tot += [("  avg ", DIM), (f"{pavg:.0f} W", 0)]
    tot += [("  peak ", DIM), (f"{_power_peak[0]:.0f} W", 0)]
    rows.append(tot)
    # session clock + cumulative energy drawn since launch, then live efficiency
    line = []
    if _session["start"] is not None:
        wh = _session["energy_j"] / 3600.0
        etxt = f"{wh / 1000:.2f} kWh" if wh >= 1000 else f"{wh:.1f} Wh"
        line += [("session ", DIM), (_fmt_dur(time.monotonic() - _session["start"]), 0),
                 ("  energy used ", DIM), (etxt, curses.A_BOLD)]
    sum_tg = sum((d.get("tg") or 0) for d in (llamas or []) if d.get("alive"))
    if sum_tg > 0 and total > 0:
        eff = sum_tg / (total / 1000.0)                # t/s per kW  ==  tokens/kJ
        if line:
            line.append(("      ", 0))
        # whole-system efficiency: Every server's tokens over the total system draw, as
        # opposed to the per-session tok/kJ shown in the llama panel. If a component's meter
        # could not be read the total is short by it, so say so instead of overstating.
        line += [("system efficiency ", DIM), (f"{eff:.0f} t/s per kW", OK),
                 (f"  ({sum_tg:.1f} t/s / {total:.0f} W total", DIM)]
        if missing:
            line.append((" · excludes " + ", ".join(missing), WARN))
        line.append((")", DIM))
    if line:
        rows.append(line)
    return rows


def _llama_config_rows(cfg, width):
    """The active server settings, organized by theme (only what differs from the
    defaults reaches the command line). Each theme's settings wrap onto as many lines as
    the width needs, indented under the label, so nothing is ever clipped off the edge."""
    inner = width - 4
    lab = 12
    rows = []
    for group, items in cfg.items():
        shown = [(k, v) for k, v in items if v not in (None, "", False)]
        if not shown:
            continue
        cells = [[(f"{k} ", DIM), ("on" if v is True else str(v), 0)] for k, v in shown]
        for i, r in enumerate(_flow(cells, inner - lab)):
            prefix = [(f"{group:<{lab}}", SER)] if i == 0 else [(" " * lab, 0)]
            rows.append(prefix + r)
        # A sampler value on the command line is what the server falls back to, not what
        # the model is running at: a client that puts temperature or repeat_penalty in the
        # request body wins, and /proc cannot see that. A slot visibly takes on one
        # client's values and then another's the moment the second one calls. True and
        # read as false is the expensive kind of wrong, and the correction costs one dim
        # line that appears only when it applies.
        if group == "sampling":
            rows.append([(" " * lab, 0),
                         ("↑ server defaults — a request carrying its own overrides them",
                          DIM)])
    return rows or [[("server started with all defaults", DIM)]]


def _llama_proc_rows(procs, width):
    """Per-process resident memory and the VRAM/GTT split from fdinfo, non-dumpable
    binaries (file capabilities) can't be read, and it says why."""
    if not procs:
        return [[("no llama.cpp process running", DIM)]]
    rows = []
    for p in procs[:6]:
        name = (p["model"] or p["name"])[:26]
        seg = [(f"{p['pid']:>7} ", DIM), (f"{name:<26}", 0), (f" RSS {p['rss']}M", DIM)]
        if not p["read"]:
            if p.get("error") == "oserror":
                # Ownership first. A process running as root (a vLLM container, say)
                # holds every capability, so the capability test below would blame
                # "cap 0" for what is simply another user's process.
                if p.get("uid") is not None and p["uid"] != os.geteuid():
                    why = ("owned by root — run llamagputop with sudo" if p["uid"] == 0
                           else "owned by another user — run llamagputop with sudo")
                elif p["caps"]:
                    why = f"{p['caps'][0]} → non-dumpable, needs root"
                elif os.geteuid() != 0:
                    why = "owned by another user — run llamagputop with sudo"
                else:
                    why = "permission denied"
            else:
                why = "not reported by driver (NVIDIA?)" if p.get("gpu_accel") else "CPU only (no VRAM)"
            seg += [("   VRAM ", DIM), ("—", DIM), (f"  ({why})", DIM)]
        else:
            seg += [("   VRAM ", DIM), (f"{p['vram']}M", 0)]
            if p.get("vram_src") == "nvidia-smi":
                # this figure came from nvidia-smi, which reports memory on the card as one
                # number. The host-side spill this column exists for is not knowable from
                # it, so it says so. Printing 0 would claim "nothing spilled".
                seg += [("   GTT ", DIM), ("—", DIM),
                        ("  (nvidia-smi does not split vram/gtt)", DIM)]
            elif (p["gtt"] or 0) > 200:
                seg += [("   ⚠ GTT ", CRIT), (f"{p['gtt']}M in host RAM", CRIT)]
            elif p["gtt"]:
                seg += [("   GTT ", DIM), (f"{p['gtt']}M", DIM)]
        rows.append(seg)
    return rows


def _col_segs(text, attr, colw):
    """One tile column: text in `attr`, padded to exactly colw cells and always
    leaving at least one blank so adjacent columns never touch."""
    t = _wtrim(text, colw - 1)
    pad = colw - _wwidth(t)
    return [(t, attr)] + ([(" " * pad, 0)] if pad > 0 else [])


def _val_segs(val, unit, colw):
    """A tile's value line: bold value, dim unit, padded to colw."""
    used = _wwidth(val) + 1 + _wwidth(unit)
    segs = [(val, curses.A_BOLD), (f" {unit}", DIM)]
    if used < colw:
        segs.append((" " * (colw - used), 0))
    return segs


def _tiles_rows(gpus_data, cpu, mem, servers, width):
    """The handful of numbers to read first, as columns of label / bold value / note.
    There is a PREFILL and a GEN tile for EVERY running server (each with its own
    min·avg·max, labelled by port when more than one runs); VRAM names the tighter card;
    POWER carries the session peak; a spill tile appears only when VRAM has overflowed to
    host memory. Laid out horizontally, as many columns as the width fits."""
    free, which = None, ""
    for s in gpus_data:
        if s.get("vram_total"):
            fr = s["vram_total"] - (s.get("vram_used") or 0)
            if free is None or fr < free:
                free, which = fr, s["vendor"]
    total_w = sum((s.get("power") or 0) for s in gpus_data) + (cpu.get("power") or 0)
    gtt = max([(s.get("gtt_used") or 0) for s in gpus_data], default=0)
    multi = len(servers) > 1

    def speed(label, key, cur, last, dec):
        mn, mean, mx = _extremes(key)
        live = cur is not None
        val = _n(cur, dec) if live else _n(last, dec)
        # the "last" marker rides on the unit, not on the note: the note is 26 cells wide
        # and min·avg·max already fills it, so a marker put there is the first thing
        # trimmed off, and a past reading that loses its marker is a past reading being
        # read as the current one, which is the defect this whole pass is about
        unit = "t/s last" if (not live and last is not None) else "t/s"
        if mn is None:
            return (label, val, unit, "" if live or last is not None else "no measurement yet")
        return (label, val, unit,
                f"min·avg·max {mn:.{dec}f}·{mean:.{dec}f}·{mx:.{dec}f}")

    tiles = []
    for d in servers:
        port = d["port"]
        sfx = f" :{port}" if multi else ""
        tiles.append(speed("PREFILL" + sfx, f"pp_gen@{port}", d.get("pp"), d.get("pp_last"), 0))
        tiles.append(speed("GEN" + sfx, f"tg_gen@{port}", d.get("tg"), d.get("tg_last"), 1))
    if free is not None:
        tiles.append((f"VRAM FREE·{which}", f"{free}", "MiB", "tighter card"))
    _pmn, _pav, ppk = _extremes("power_series")   # recorded in _collect, always current
    tiles.append(("POWER", f"{total_w:.0f}", "W", f"peak {(ppk or total_w):.0f} W"))
    if gtt >= 1000:
        tiles.append(("SPILL→HOST", f"{gtt}", "MiB", "read over PCIe"))

    colw = 27
    per = max(1, width // colw)
    rows = []
    for i in range(0, len(tiles), per):
        grp = tiles[i:i + per]
        lab, val, note = [], [], []
        for (l, v, u, n) in grp:
            lab += _col_segs(l, DIM, colw)
            val += _val_segs(v, u, colw)
            note += _col_segs(n, DIM, colw)
        rows += [lab, val, note]
    return rows


_SPARK = "·▁▂▃▄▅▆▇█"


def _nice_step(x):
    """The 1-2-5 step ladder every plotting axis uses. Snapping the ends of a scale to a
    round step is what stops it from twitching: without it the low and high move a little
    on EVERY tick, and a mapping that shifts every tick is a graph that flickers instead of
    scrolling."""
    if not (isinstance(x, (int, float)) and math.isfinite(x)) or x <= 0:
        return 1.0
    e = math.floor(math.log10(x))
    f = x / 10 ** e
    return (1 if f <= 1 else 2 if f <= 2 else 5 if f <= 5 else 10) * 10 ** e


def _sparkline(key, width, maxv):
    """A STRIP CHART of the last `width` samples: one column per tick, the newest on the
    right, sliding left by exactly one column each time. Returns the scale it was drawn
    against, which the caller prints.

    WHY IT SLIDES INSTEAD OF RE-BUCKETING. The previous version folded the WHOLE history
    into `width` columns, so every column stood for a bucket whose boundaries moved as the
    history grew: the picture did not scroll, it re-quantised in place. MEASURED
    2026-08-26 over 900 ticks, using "is this frame the previous one shifted left by one
    column" as the definition of scrolling: the folded version satisfied it 7.9% of the
    time and 60.8% of its frames were IDENTICAL to the one before, frozen, then a jump.
    One column per tick satisfies it 98.7%.

    WHY THE SCALE IS SNAPPED. Fitting to the window keeps the detail (a series in a narrow
    band uses 7 of 9 glyphs instead of 3), but recomputing the exact min and max every tick
    moves the mapping constantly. Snapping both ends to a 1-2-5 step holds the mapping
    still until the range really changes: on the same run, 91.3% -> 98.7% scrolling with no
    loss of detail. A slow drift of the ends was tried first and measured WORSE than doing
    nothing (82.2%, and 56.6% on a bursty series), a bound that creeps every tick is the
    flicker, not the cure.

    A percentage keeps its absolute 0..maxv range: 60% drawn full-height would lie about
    the quantity. Glyphs: `·` is a true zero and nothing else; on a fitted row the bottom
    of the range is `▁`, since a dot there reads as "nothing happened" when what happened
    is "the lowest value in view".
    """
    s = HIST.get(key)
    if not s or width <= 0:
        return [(" " * max(0, width), DIM)], None, None
    # defence in depth: record() already refuses non-finite values, but the render must
    # not be the thing that dies if one ever arrives by another door
    v = [x if isinstance(x, (int, float)) and math.isfinite(x) else 0
         for x in list(s)[-width:]]
    pad = width - len(v)                       # a young series fills in from the right
    if maxv:                                   # absolute scale, percentages
        lo, hi = 0.0, float(maxv)
        t = "".join(_SPARK[int(max(0, min(8, x / hi * 8)))] for x in v)
    else:
        lo, hi = float(min(v)), float(max(v))
        if hi > lo:
            step = _nice_step((hi - lo) / 8.0)
            lo, hi = math.floor(lo / step) * step, math.ceil(hi / step) * step
        span = hi - lo
        if span <= 0:                          # genuinely flat: draw it flat, do not invent
            t = ("·" if hi == 0 else "▄") * len(v)
        else:
            t = "".join("·" if x == 0 else
                        _SPARK[1 + int(max(0, min(7, round((x - lo) / span * 7))))]
                        for x in v)
    return [(" " * max(0, pad), DIM), (t, SER)], lo, hi


def _trend_rows(gpus_data, cpu, llamas, width):
    """Rolling recent history of the metrics that actually move, so you can see WHEN
    something changed, not just its value now. Every series is live even between
    requests: per-GPU utilisation and VRAM fill, CPU utilisation, total power and free
    RAM, with each server's generation and prefill speed on top. Each line is the
    sparkline plus the current value and the session peak."""
    ports = sorted(_port_seen)          # live now, or seen within the last two minutes
    multi = len(ports) > 1
    series = []
    for port in ports:
        sfx = f" :{port}" if multi else ""
        # only chart a speed that has actually occurred on this server, so idle
        # embedding / rerank servers don't fill the panel with flat-zero lines
        _m, _a, tgpk = _extremes(f"tg_series@{port}")
        _m, _a, pppk = _extremes(f"pp_series@{port}")
        if tgpk:
            series.append((f"gen t/s{sfx}", f"tg_series@{port}", None, 1))
        if pppk:
            series.append((f"prefill t/s{sfx}", f"pp_series@{port}", None, 0))
        # charted whenever the series exists, the decision about which servers get one
        # is made where the series is written (see _collect), not here, so there is one
        # place that knows. Unlike the two speeds above there is no peak test: a
        # generative server whose cache has genuinely stayed empty is a fact worth seeing,
        # where a speed that never occurred is a flat line about nothing. Absolute 0..100
        # scale, because it is a percentage and drawing 10% at full height would lie about
        # the quantity.
        if HIST.get(f"kv_series@{port}"):
            series.append((f"kv %{sfx}", f"kv_series@{port}", 100, 1))
    for i, s in enumerate(gpus_data):
        series.append((f"{s['vendor']} util %", f"gpu{i}_util", 100, 0))
    for i, s in enumerate(gpus_data):
        if s.get("vram_total"):
            series.append((f"{s['vendor']} vram %", f"gpu{i}_vram", 100, 0))
    series.append(("cpu util %", "cpu_util", 100, 0))
    series.append(("power W", "power_series", None, 0))
    series.append(("ram free MiB", "ram_series", None, 0))
    # the label column fits the longest label (e.g. "prefill t/s :8080"), so every
    # sparkline and value lines up in one clean column no matter how many servers run
    labw = max([15] + [_wwidth(lab) + 1 for lab, *_ in series])
    sw = max(16, width - labw - 38)
    rows = []
    for lab, key, mx, dec in series:
        hs = HIST.get(key)
        cur = hs[-1] if hs else 0
        bar, lo, hi = _sparkline(key, sw, mx)
        seg = [(f"{lab:<{labw}}", DIM)] + bar + [(f" {cur:>7.{dec}f}", 0)]
        # Peak is over the whole session, and it is back on every row. Replacing it with
        # the bar's own range was a bad trade: on a speed series the floor is almost always
        # zero (idle), so "0.0…35.9" is "peak 35.9" with noise in front of it, and the one
        # number worth keeping across a long run is the highest it ever went.
        _mn, _avg, peak = _extremes(key)
        if peak is not None:
            seg += [(f"  peak {peak:.{dec}f}", DIM)]
        # the bar shows the last `sw` ticks, so its floor is not the session's. Say where
        # that floor is whenever it is not zero: without it a narrow band high above zero
        # is drawn full-height and reads as if it had started from nothing.
        if not mx and lo:
            seg += [(f"  base {lo:.{dec}f}", DIM)]
        rows.append(seg)
    return rows


def _n(v, dec=0):
    """A number, or an em dash. The whole llama panel used to print 0 for "no source
    said anything", which is the one thing this program's own docstring forbids."""
    return "—" if v is None else f"{v:.{dec}f}"


def _ctx_text(d):
    """/slots reports the per-SLOT context, the command line carries the total, and with
    -np 2 they differ by a factor of two under the same word (measured on :7795, 6144
    against 12288). Show both whenever they differ, so neither panel silently contradicts
    the other."""
    per, tot, sl = d.get("ctx"), d.get("ctx_total"), d.get("slots")
    # vLLM has no per-slot split at all: every sequence draws pages from one shared pool,
    # sized in tokens at startup, and max_model_len caps a single request. Reading them
    # as llama.cpp's slot × context would multiply out to an allocation that does not
    # exist (8 × 262144 against a 591218-token pool on the box this was written on).
    if d.get("kv_pool"):
        return (f"ctx {per or '—'}/request · pool {d['kv_pool']} tok"
                + (f" · {sl} seqs max" if sl else ""))
    if not per:
        return f"ctx {tot}" if tot else "ctx —"
    if tot and tot != per:
        # Two numbers that differ do not always differ for the same reason, and calling
        # both cases "per-slot versus total" produces nonsense: a server started with
        # -c 350000 and a single slot read "ctx 350208/slot, 350000 total", a part larger
        # than the whole. With several slots the split is the reason and the two multiply
        # out. With one slot they cannot, and what is left is llama.cpp rounding the
        # request up to its own block size: /slots reports what was allocated, the command
        # line what was asked for.
        # The allocated figure is the true one, so it leads, and the request is named as
        # a request instead of masquerading as a total.
        if sl and sl > 1 and abs(per * sl - tot) <= sl:
            return f"ctx {per}/slot · {tot} total ({sl} slots)"
        return f"ctx {per} allocated (asked {tot})"
    return f"ctx {per}" + (f" ×{sl} slots" if sl and sl > 1 else "")


def _why(d, which):
    """Why a speed is unavailable, a dash with no reason just moves the puzzle."""
    if d.get("loading"):
        return "server is loading"
    if d.get("stale"):
        return "server did not answer"
    if d.get("auth_failed"):
        return "API key refused; set LLAMAGPUTOP_API_KEY"
    if which == "pp" and d.get("flavor") == "Tharel" and not d.get("metrics_off"):
        return ("this Tharel exports no prefill time" if d.get("no_prefill_metric")
                else "idle; Tharel reports prefill at the first token")
    if d.get("slots_off"):
        return "slots endpoint off"
    if which == "pp" and d.get("flavor") == "vLLM" and not d.get("metrics_off"):
        return "idle; vLLM reports prefill when it completes"
    if which == "pp" and d.get("metrics_off"):
        return "idle; needs --metrics for completed prefills"
    return "idle"


def _llama_rows(d, width):
    inner = width - 4
    rows = []
    ET = 9
    ph = d.get("phase", "?")
    port = d.get("port", "")
    rows.append([(f"{'status':<{ET}}", DIM), (ph, OK if ph == "generating" else 0),
                 (f"   {_ctx_text(d)}", DIM),
                 (f"   active {_n(d.get('active'))}, queued {_n(d.get('queued'))}", DIM)]
                # The two sources disagree, and the disagreement is the information.
                # `active` is counted from /slots by looking at which slots are working;
                # `active_metric` is llamacpp:requests_processing from /metrics. The first
                # is preferred because it needs no --metrics and cannot contradict the
                # phase drawn beside it, but the second was collected and never shown, a
                # field with no reader. requests_processing can stay at 1 after a request
                # has already returned, because that gauge follows the slot's release and
                # not its work. Showing the gap costs nothing when there is none, and when
                # there is one it says the server's own counter is lagging rather than
                # leaving two numbers to be reconciled by whoever notices.
                + ([(f"  (metrics says {d['active_metric']})", DIM)]
                   if (d.get("active_metric") is not None
                       and d.get("active") is not None
                       and d["active_metric"] != d["active"]) else [])
                + ([("   ⚠ stale", WARN)] if d.get("stale") else []))
    # prefill, generation (each live + windowed median±stddev) and the session lifetime
    # average (always available from the cumulative counters), packed onto one line
    speed = []
    # Three distinct states, and collapsing them is what made this panel lie: a live rate
    # (the request running right now), the last rate (the request that just finished,
    # true, but past, so it says so), and not measurable (no source exists on this build).
    for label, cur, last, mkey, dec in (("prefill", d.get("pp"), d.get("pp_last"), "pp", 0),
                                        ("gen", d.get("tg"), d.get("tg_last"), "tg", 1)):
        mp, dp = median_dev(f"{mkey}_gen@{port}")
        if cur is not None:
            cell = [(f"{label} ", DIM), (f"{cur:.{dec}f}", 0), (" t/s", DIM)]
        elif last is not None:
            cell = [(f"{label} ", DIM), (f"{last:.{dec}f}", DIM), (" t/s last", DIM)]
        else:
            cell = [(f"{label} ", DIM), ("—", DIM), (f" ({_why(d, mkey)})", DIM)]
        if mp is not None:
            cell.append((f" (med {mp:.{dec}f}±{dp:.{dec}f})", DIM))
        speed.append(cell)
    # TTFT, and the label changes with the meaning rather than carrying a footnote. With a
    # single slot the interval covers one request and the number is the wait before its
    # first token. With two, the counters advanced for two requests and the sum is a total
    # prefill time, not a TTFT, so it is named that instead. Two names for two things is
    # what this file already does for per-slot versus total context.
    if d.get("ttft_last") is not None:
        _sl = d.get("ttft_slots") or 0
        if _sl > 1:
            speed.append([("prefill time ", DIM), (f"{d['ttft_last']:.2f}s", 0),
                          (f" ({_sl} slots, summed)", DIM)])
        elif (d.get("ttft_n") or 0) > 1:
            # vLLM's histogram gives a sum AND a count, so several requests landing in
            # one interval still yield a true TTFT: their mean, and it says how many
            speed.append([("ttft ", DIM), (f"{d['ttft_last']:.2f}s", 0),
                          (f" mean of {d['ttft_n']}", DIM)])
        else:
            speed.append([("ttft ", DIM), (f"{d['ttft_last']:.2f}s", 0), (" last", DIM)])
    if d.get("pp_life") or d.get("tg_life"):
        speed.append([("session ", DIM),
                      (f"{_n(d.get('pp_life'))}/{_n(d.get('tg_life'), 1)}", 0),
                      (" t/s avg", DIM)])
    elif d.get("metrics_off") and d.get("flavor") == "Tharel":
        speed.append([("metrics off", WARN),
                      (" — " + (_why(d, "tg") if d.get("auth_failed")
                                else "/metrics has no tharel_* counters"), DIM)])
    elif d.get("metrics_off"):
        speed.append([("metrics off", WARN),
                      (" — vLLM exports no vllm:* counters (--disable-log-stats?)"
                       if d.get("flavor") == "vLLM" else
                       " — start with --metrics for reuse, queue and session averages", DIM)])
    rows += _flow(speed, inner)
    # kv fill, how deep the context has ever gone, the generation budget, prompt reuse
    if d.get("kv") is not None:
        kv = d["kv"]
        c = CRIT if kv >= 0.95 else WARN if kv >= 0.85 else OK
        bw = max(8, min(16, inner // 6))
        kv_cells = [[("kv ", DIM)] + _bar(kv, 1.0, bw, c)
                    + [(f" {kv * 100:.1f}%  {d.get('kv_used', 0)}/"
                        f"{d.get('kv_cap') or d.get('ctx') or 0} tok", 0)]]
        ctx, seen = d.get("ctx") or 0, d.get("max_tok") or 0
        if ctx and seen:
            q = seen / ctx
            kv_cells.append([("max seen ", DIM), (f"{seen}", WARN if q < 0.25 else 0),
                             (f" ({q * 100:.0f}% of alloc)", DIM)])
        bg = d.get("budget", 0)
        if d.get("phase") == "generating" and bg:
            q = d.get("decoded", 0) / bg
            kv_cells.append([("budget ", DIM),
                             (f"{d.get('decoded', 0)}/{bg}", WARN if q > 0.9 else 0)])
        if d.get("reuse") is not None:
            ri = d["reuse"]
            kv_cells.append([("prompt reuse ", DIM), (f"{ri * 100:.1f}%", OK if ri > 0.3 else 0)])
        # vLLM evicts a running sequence when the pool runs out and recomputes it later;
        # a count that moves means the KV pool, not the model, is setting the pace
        if d.get("preemptions") is not None:
            pe = int(d["preemptions"])
            kv_cells.append([("preempted ", DIM), (f"{pe}", WARN if pe else 0)])
        rows += _flow(kv_cells, inner)
    elif d.get("reuse") is not None:
        ri = d["reuse"]
        rows.append([("prompt   ", DIM), ("reused ", DIM), (f"{ri * 100:.1f}%", OK if ri > 0.3 else 0)])
    # reasoning format detected at runtime from the slot data, not the cmdline
    rf = d.get("reasoning_format")
    if rf and rf not in ("none", ""):
        rows.append([("reasoning ", DIM), (rf, OK)])
    # speculative head + how well it drafts, on one line; per-position beneath
    spec = []
    if d.get("spec_type") not in (None, "", "none") or d.get("spec_head"):
        typ = d.get("spec_type") or "?"
        head = d.get("spec_head") or ("native (in model)" if "mtp" in typ else "—")
        cell = [("head ", DIM), (typ, OK), (" ", 0), (head, 0)]
        if d.get("spec_nmax"):
            cell += [(" n-max ", DIM), (str(d["spec_nmax"]), 0)]
        spec.append(cell)
    if d.get("spec") is not None:
        sp = d["spec"]
        c = CRIT if sp < 0.20 else WARN if sp < 0.50 else OK
        cell = [("draft ", DIM), (f"{sp * 100:.1f}%", c), (" accepted", DIM)]
        if d.get("tok_step"):
            ts = d["tok_step"]
            cell += [("  ", 0), (f"{ts:.2f}", OK if ts >= 1.5 else WARN), (" tok/step", DIM)]
        if d.get("spec_stale"):
            cell += [("  ", 0), ("⚠ frozen", WARN)]
        spec.append(cell)
    rows += _flow(spec, inner)
    if d.get("spec_pos"):
        rows.append([("per pos  ", DIM),
                     (" ".join(f"{v * 100:.0f}%" for v in d["spec_pos"]), 0)])
    if d.get("flavor") == "radiance":
        eng = [[("engine   ", DIM), (str(d.get("engine_version") or "?"), OK)]]
        if d.get("step_ms") is not None:
            eng.append([("step ", DIM), (f"{d['step_ms']:.1f} ms", 0), (" decode", DIM)])
        ex = d.get("experts") or {}
        if ex.get("resident_hit") is not None:
            eh = ex["resident_hit"]
            eng.append([("experts ", DIM), (f"{eh * 100:.1f}%", OK if eh >= 0.85 else WARN),
                        (" in VRAM", DIM)])
        lk = d.get("link") or {}
        if lk.get("h2d_gbs") is not None:
            eng.append([("pcie ", DIM), (f"{lk['h2d_gbs']:.2f}", 0), (" GB/s h2d", DIM)])
        if d.get("kv_held"):
            eng.append([("held ", DIM), (f"{_n(d['kv_held'])} tok", 0), (" for next turn", DIM)])
        rows += _flow(eng, inner)
    if d.get("flavor") == "Tharel":
        card = f"{d.get('backend') or '—'}"
        if d.get("device") is not None:
            card += f" {d['device']}" + (f" at {d['gpu_bus']}" if d.get("gpu_bus") else "")
        eng = [[("engine   ", DIM), (str(d.get("format") or "—"), OK)],
               [("kv ", DIM), (str(d.get("kv_type") or "—"), 0)],
               [("on ", DIM), (card, 0)],
               [("refused ", DIM), (_n(d.get("refused")), WARN if d.get("refused") else 0)],
               [("cancelled ", DIM), (_n(d.get("cancelled")), 0)]]
        if d.get("step_ms") is not None:
            eng.append([("step ", DIM), (f"{d['step_ms']:.1f} ms", 0), (" mean", DIM)])
        rows += _flow(eng, inner)
    w = d.get("power_w") or 0
    _tg = d.get("tg") or 0
    if d.get("phase") == "generating" and _tg > 0 and w > 0:
        rows.append([(f"{'energy':<{ET}}", DIM),
                     (f"{_tg:.1f} t/s at {w:.0f} W on its GPUs = ", DIM),
                     (f"{_tg / w * 1000:.0f} tok/kJ", OK),
                     ("   this session (system draw is in power)", DIM)])
    return rows


_scroll = [0]


def draw(w, gpus_data, cpu, mem, llamas, cfgs, procs):
    w.erase()
    h, W = w.getmaxyx()
    if W < 62 or h < 8:
        _put(w, 0, 0, [("terminal too small", 0)], W)
        _put(w, 1, 0, [(f"need at least 62x8, have {W}x{h}", DIM)], W)
        w.refresh()
        return
    # header (fixed)
    alive = [d for d in llamas if d.get("alive")]
    primary = next((d for d in alive if d.get("phase") == "generating"), None) \
        or (alive[0] if alive else None)
    title = f" llamagputop · {len(gpus_data)} GPU" + ("s" if len(gpus_data) != 1 else "")
    if len(alive) > 1:
        title += f" · llama: {len(alive)} servers"
    elif primary and primary.get("model"):
        title += f" · llama: {primary['model']}"
    clock = time.strftime(" %H:%M:%S ")
    _put(w, 0, 0, [(title[:W - len(clock) - 1].ljust(W - len(clock) - 1) + clock,
                    curses.A_REVERSE)], W)
    try:
        w.chgat(0, 0, W, curses.A_REVERSE)
    except curses.error:
        pass
    # build every block, then render them into an off-screen pad we scroll through
    bw = W - 2
    multi = len(llamas) > 1
    blocks = [("summary", _tiles_rows(gpus_data, cpu, mem, alive, bw), "")]
    for i, s in enumerate(gpus_data):
        name = f"{s['vendor']} · {s['name']}"
        if s.get("backend_dev"):
            name += f" ({s['backend_dev']})"
        blocks.append((name, _gpu_rows(s, bw, i), pcie_text(s.get("pcie"))))
    blocks.append((f"CPU · {cpu.get('name', '')}", _cpu_rows(cpu, bw),
                   f"{cpu.get('ncpu', 0)} threads"))
    blocks.append(("memory", _mem_rows(mem, bw), ""))
    dk = _disk["last"]
    blocks.append(("disks", _disk_rows(dk, bw),
                   f"{len((dk or {}).get('disks') or ())} drives" if dk else ""))
    blocks.append(("power", _power_rows(gpus_data, cpu, llamas, bw), ""))
    # one panel per server; the port/pid identifiers appear only when several run
    for d in llamas:
        port = d["port"]
        flavor = d.get("flavor", "llama.cpp")
        ltitle = f"{flavor} :{port} · {d.get('model', '')}" if multi else flavor
        lnote = f"pid {d.get('pid', '')}" if multi else ""
        blocks.append((ltitle, _llama_rows(d, bw), lnote))
        cfg = cfgs.get(port)
        if cfg is not None:          # {} is "no flags at all", which the panel still says
            blocks.append((f"config :{port}" if multi else "server config",
                           _llama_config_rows(cfg, bw), ""))
    if llamas:
        blocks.append(("llama processes", _llama_proc_rows(procs, bw), ""))
    # the bar is a window now, not the whole session, so the note says its resolution:
    # a reader who does not know how much time a column covers cannot read the shape
    blocks.append(("trend", _trend_rows(gpus_data, cpu, llamas, bw),
                   f"{_interval():g}s per column · peak is the whole session"))
    total = sum(len(r) + 2 for _, r, _ in blocks)
    body_top, body_bot = 1, h - 2
    body_h = body_bot - body_top + 1
    maxscroll = max(0, total - body_h)
    _scroll[0] = max(0, min(_scroll[0], maxscroll))
    pad = curses.newpad(max(total, body_h) + 1, W)
    y = 0
    for btitle, rows, note in blocks:
        height = len(rows) + 2
        _box(pad, y, 1, bw, height, btitle, note)
        for i, seg in enumerate(rows):
            _put(pad, y + 1 + i, 3, seg, 1 + bw - 1)
        y += height
    # footer with scroll hints
    more = ""
    if _scroll[0] > 0:
        more += "↑more "
    if _scroll[0] < maxscroll:
        more += "↓more "
    foot = f" q quit · ↑↓ PgUp/PgDn scroll · +/- rate {_interval():g}s · z reset   {more}"
    _put(w, h - 1, 0, [(foot.ljust(W - 1), curses.A_REVERSE)], W)
    try:
        w.chgat(h - 1, 0, W, curses.A_REVERSE)
    except curses.error:
        pass
    # Stage the screen, then paint. stdscr holds the header, the footer and a blank
    # body; the pad holds the body. Both are staged (noutrefresh) and a single
    # doupdate paints them together, with the pad staged last so it wins the body
    # region. Doing pad.refresh() before stdscr.refresh() (the obvious order) is the
    # trap: stdscr's erased body would then wipe the pad back out on the next update.
    w.noutrefresh()
    try:
        pad.noutrefresh(_scroll[0], 0, body_top, 0, body_bot, W - 1)
    except curses.error:
        pass
    curses.doupdate()


# ------------------------------------------------------------------- cadence
_RATES = [0.5, 1.0, 2.0, 5.0]
_rate = [1]


def _interval():
    return _RATES[_rate[0]]


def _tharel_power(d, gpus_data):
    """Watts of the one card a Tharel server runs on, found by the PCI address it reports.
    None, a dash, where that is not known: on the CPU no card is its own, and without an
    address only a machine with one card leaves no doubt."""
    if d.get("backend") != "hip":
        return None
    bus = (d.get("gpu_bus") or "").lower()
    cards = ([s for s in gpus_data if (s.get("pci_addr") or "").lower() == bus] if bus
             else gpus_data if len(gpus_data) == 1 else [])
    watts = [s["power"] for s in cards if s.get("power") is not None]
    return sum(watts) if watts else None


def _collect(gpus, explicit_port=None, lfeed=None):
    gpus_data = [g.sample() for g in gpus]
    for g, s in zip(gpus, gpus_data):
        s["backend_dev"] = getattr(g, "backend_dev", None)
        s["pci_addr"] = getattr(g, "pci_addr", None)
    for i, s in enumerate(gpus_data):
        # Not `or 0`: that converted None before record() could apply its own
        # hold-the-previous rule, so a card with no source for utilisation charted as a
        # card measured at 0 %. With a card reporting no utilisation and a reason for it,
        # six ticks produced six zeros and the row rendered as a flat measured idle,
        # while the panel one box above correctly printed a dash beside the reason. The
        # trend panel's own contract, repeated word for word in the README, is that a dot
        # means a true zero and nothing else.
        record(f"gpu{i}_util", s.get("util"))
        if s.get("vram_total"):
            record(f"gpu{i}_vram", 100.0 * (s.get("vram_used") or 0) / s["vram_total"])
    cpu = cpu_sample()
    mem = mem_sample()
    # kept beside the tuple rather than inside it: six callers unpack _collect()'s result
    _disk["last"] = disk_sample()
    for d in _disk["last"]["disks"]:
        if d.get("busy") is not None:
            record(f"disk_busy@{d['name']}", d["busy"])
    # the TUI hands in a feed thread and never waits; --once/--line have no loop to
    # protect and read directly
    llamas = lfeed.data if lfeed is not None else sample_llama_fleet(explicit_port)
    # hardware trend series, always live, so the trend panel is never blank
    total_w, _ = system_power(gpus_data, cpu)      # single source of truth for the whole-box draw
    record("power_series", total_w)
    record("ram_series", mem["free"])
    # as the gpu util above: None is not a zero, and record() knows what to do
    record("cpu_util", cpu.get("util"))
    # cumulative energy this session: integrate power over each elapsed tick (resets
    # naturally on relaunch, since these are per-process globals)
    now = time.monotonic()
    if _session["start"] is None:
        _session["start"] = now
    if _session["t"] is not None:
        _session["energy_j"] += total_w * (now - _session["t"])
    _session["t"] = now
    procs = llama_processes() if llamas else []
    cfgs = {}
    for d in llamas:
        port = d["port"]
        # charge this server's energy line to the power of the GPUs it runs on (its -dev
        # list; all cards when -dev is absent), not the whole-box draw, which is the power
        # panel's job. So the per-session figure and the system figure are genuinely different
        # numbers: the session one omits the CPU and any card this server does not use.
        _devs = llama_devices_from_cmdline(port)
        _gp = [s for s in gpus_data if (not _devs) or (s.get("backend_dev") in _devs)]
        if _devs and not _gp:                 # -dev set but unmappable (no vulkaninfo) → all cards
            _gp = gpus_data
        d["power_w"] = sum((s.get("power") or 0) for s in _gp)
        if d.get("flavor") == "Tharel":
            d["power_w"] = _tharel_power(d, gpus_data)
        cfgs[port] = llama_settings_from_cmdline(port) if d.get("alive") else None
        # each server's speed histories are tied to its model: reset on a swap
        model = d.get("model") or ""
        if model and model != _model_ports.get(port):
            # reset only the median histories, so median / min·avg·max describe the new
            # model. The trend sparklines (…_series) are deliberately not reset, they
            # roll continuously across model swaps, which is exactly what a "recent
            # history" view wants, and is why the trend no longer blanks when the
            # campaign moves to the next model.
            for k in (f"pp_gen@{port}", f"tg_gen@{port}"):
                HIST.pop(k, None)
            _last_pp.pop(port, None)
            _model_ports[port] = model
        # A prefill is an event, not a state, and that distinction decides whether its
        # trend line exists at all. Generation spans many ticks, so charting the live rate
        # draws it correctly. A prefill on a GPU is over before the second tick, four
        # thousand tokens in under two seconds, so the live slope is almost always absent
        # and a series fed only from it stays at zero forever, peaks at zero, and is
        # dropped by the "only chart a speed that has actually occurred" test below. The
        # line was therefore invisible on exactly the servers fast enough to be worth
        # watching. So: chart the live rate while one is running, and the completed rate
        # on the tick it first lands, giving one spike per prefill.
        pp_live, pp_done = d.get("pp"), d.get("pp_last")
        fresh = pp_done if (pp_done and abs(pp_done - _last_pp.get(port, 0.0)) > 1e-6) else None
        pp_now = pp_live if pp_live is not None else fresh
        # `and not stale` because the true statement spelled out just below, that an idle
        # server really is producing nothing, stops being true the moment the server goes
        # silent: the retry ladder restores the alive flag from the last good state while
        # the rate is forced to None, so a server that answered nothing charted as a
        # server measured at zero. A silence of over a minute during a prefill on CPU
        # would draw a minute of generating nothing that nothing observed. Idle and mute
        # are different facts.
        if d.get("alive") and not d.get("stale"):
            # a series records 0 while idle, that is a true statement about the server
            # (it is producing nothing) and it is what keeps the trend line continuous
            record(f"tg_series@{port}", d.get("tg") or 0)
            record(f"pp_series@{port}", pp_now or 0)
            # The KV must not copy the two lines above, and this is the whole subtlety.
            # They record 0 while the server is idle, which is a true statement about a
            # speed, since nothing is being produced. It is false about the cache: a slot
            # that is not working still holds its conversation, and those cells are still
            # taken. A server with both slots idle can still hold a couple of thousand
            # tokens, and recording 0 there would draw a collapse at every pause that
            # never happened. So the real value is recorded whatever the phase, and only
            # a KV that could not be computed at all is skipped.
            # ...and it is only charted for a generative server. An embedding or rerank
            # server has a KV figure too, but it never moves in a way anyone reads, and
            # this panel already made that exact call one line above ("so idle embedding /
            # rerank servers don't fill the panel with flat-zero lines"). The role is read
            # from the `role` group the config panel already builds, --embedding,
            # --reranking, --pooling, so this is the same fact, not a second opinion about
            # it. A server reached by port with no local process has no config: it is
            # treated as generative, which is the safe way to be wrong here.
            if d.get("kv") is not None and "role" not in (cfgs.get(port) or {}):
                record(f"kv_series@{port}", d["kv"] * 100)
        # the median window, unlike the trend, must only ever see real measurements
        if d.get("phase") == "generating" and (d.get("tg") or 0) > 0:
            record(f"tg_gen@{port}", d["tg"])
        if pp_now and abs(pp_now - _last_pp.get(port, 0.0)) > 1e-6:
            record(f"pp_gen@{port}", pp_now)
            _last_pp[port] = pp_now
    # remember every port that currently has a live server, so the trend keeps its line
    # (and its rolling history) while the server briefly restarts between runs. A port
    # gone for more than two minutes is genuinely finished and forgotten.
    for d in llamas:
        if d.get("alive"):
            _port_seen[d["port"]] = now
    for port in [p for p, t in list(_port_seen.items()) if now - t > 120]:
        # kv_series was added to the writer earlier today and not to this tuple, so a
        # retired port left its KV history in hist for the life of the process, never read
        # again either, since _trend_rows only looks up ports still in _port_seen. Bounded
        # per entry by the deque, unbounded in the number of distinct ports a long session
        # sees. The defect was mine and it is the exact shape a new field always takes:
        # the writer is updated and the consumer that retires it is not.
        for k in (f"pp_gen@{port}", f"tg_gen@{port}", f"pp_series@{port}",
                  f"tg_series@{port}", f"kv_series@{port}"):
            HIST.pop(k, None)
        _port_seen.pop(port, None)
        _model_ports.pop(port, None)
        _last_pp.pop(port, None)
    return gpus_data, cpu, mem, llamas, cfgs, procs


def _tui(w, gpus, feeds, port):
    global OK, WARN, CRIT, DIM, SER
    curses.curs_set(0)
    w.nodelay(True)
    w.keypad(True)
    DIM = curses.A_DIM
    if not os.environ.get("NO_COLOR") and curses.has_colors():
        curses.start_color()
        curses.use_default_colors()
        for i, c in enumerate((curses.COLOR_GREEN, curses.COLOR_YELLOW, curses.COLOR_RED,
                               curses.COLOR_CYAN), 1):
            curses.init_pair(i, c, -1)
        OK, WARN = curses.color_pair(1), curses.color_pair(2)
        CRIT = curses.color_pair(3) | curses.A_BOLD
        SER = curses.color_pair(4)
        if curses.COLORS >= 256 and curses.COLOR_PAIRS > 16 + len(TEMP_RAMP_256):
            TEMP_RAMP.clear()
            for i, c in enumerate(TEMP_RAMP_256, 16):
                curses.init_pair(i, c, -1)
                TEMP_RAMP.append(curses.color_pair(i))
    else:
        OK, WARN, CRIT, SER = 0, curses.A_BOLD, curses.A_REVERSE, 0
    for f in feeds.values():
        f.start()
    lfeed = _LlamaFeed(port)
    lfeed.start()
    cpu_sample()
    data = _collect(gpus, port, lfeed)
    # Input and data collection are decoupled. getch half-blocks (timeout) so keys,
    # including the multi-byte arrow/PgUp/End escape sequences, are assembled and
    # answered within 100 ms; scrolling redraws immediately from the data already in
    # hand. A full _collect() (which includes a blocking HTTP read of the server) runs
    # only on its own cadence, never in the keypress path, that coupling was what made
    # scrolling stutter and the screen jump. Bare esc no longer quits, so an arrow key
    # whose escape prefix arrives alone can't kill the program.
    w.timeout(100)
    last_collect = time.monotonic()
    dirty = True
    while True:
        if dirty:
            try:
                draw(w, *data)
            except curses.error:
                pass
            dirty = False
        k = w.getch()
        if k in (ord("q"), ord("Q")):
            break
        elif k in (curses.KEY_DOWN, ord("j")):
            _scroll[0] += 1; dirty = True
        elif k in (curses.KEY_UP, ord("k")):
            _scroll[0] = max(0, _scroll[0] - 1); dirty = True
        elif k == curses.KEY_NPAGE:
            _scroll[0] += 10; dirty = True
        elif k == curses.KEY_PPAGE:
            _scroll[0] = max(0, _scroll[0] - 10); dirty = True
        elif k == curses.KEY_HOME:
            _scroll[0] = 0; dirty = True
        elif k == curses.KEY_END:
            _scroll[0] = 10 ** 6              # clamped to the bottom in draw()
            dirty = True
        elif k in (ord("+"), ord("=")):
            _rate[0] = max(0, _rate[0] - 1); dirty = True
        elif k == ord("-"):
            _rate[0] = min(len(_RATES) - 1, _rate[0] + 1); dirty = True
        elif k in (ord("z"), ord("Z")):
            HIST.clear(); dirty = True
        elif k == curses.KEY_RESIZE:
            dirty = True
        now = time.monotonic()
        if now - last_collect >= _interval():
            data = _collect(gpus, port, lfeed)
            last_collect = now
            dirty = True
    lfeed.stop = True
    for f in feeds.values():
        f.stop = True
    return


def _text_line(gpus_data, cpu, mem, llamas, cfgs=None, procs=None):
    parts = []
    total_w, _ = system_power(gpus_data, cpu)
    # This function used to hold two standards. The llama half below already routed every
    # rate through _n(), which prints a dash when no source said anything, while this half
    # printed `or 0`, so a missing reading arrived as the number zero: the one thing the
    # program promises not to do. On a card whose hwmon exposes no energy counter, --probe
    # read the power as absent while this line printed 0 W for the same tick.
    # `is None` rather than truthiness, because 0 W, 0 % and an idle GPU are real
    # readings and have to survive.
    for s in gpus_data:
        # The memory half of this statement kept the `or 0` idiom when utilisation and
        # power moved onto _n() below, so a missing used figure still printed as zero over
        # the total: a partial fix, which is worse than none because the line then looks
        # repaired. It is reachable because the used and total figures are separate reads
        # and can disagree on presence, the same partial-hardware shape that slips past a
        # check written for missing hardware. _n() also drops the trailing ".0" that the
        # NVIDIA parser leaves on both numbers.
        vram = (f"{_n(s.get('vram_used'))}/{_n(s.get('vram_total'))}"
                if s.get("vram_total") else "-")
        parts.append(f"{s['vendor']} util {_n(s.get('util'))}% vram {vram} "
                     f"{s.get('temp_main') or '-'}C {_n(s.get('power'))}W")
    parts.append(f"CPU {_n(cpu.get('util'))}% {cpu.get('temp') or '-'}C "
                 f"{('%.0fW' % cpu['power']) if cpu.get('power') is not None else '-'}")
    parts.append(f"RAM {mem['free']}/{mem['total']}")
    parts.append(f"PWR {total_w:.0f}W")
    multi = len(llamas or []) > 1
    any_alive = any(d.get("alive") for d in (llamas or []))
    for d in (llamas or []):
        if not d.get("alive"):
            if any_alive:
                continue
            # The only server, and it is not answering. Skipping a dead server is right
            # while another one is alive: a log should not fill with a server that is
            # simply down. It was also what happened when the fleet held a single entry,
            # which became reachable the moment the port argument started to focus, and
            # then the line said nothing about llama at all, which cannot be told apart
            # from the tool having ignored the argument. The other two surfaces were
            # already honest here: --probe prints "alive=False phase=off" and the panel
            # prints "status off ... stale" with "prefill, (server did not answer)".
            # The reason is _why's own, not a sixth wording of the same fact.
            parts.append(f"llama :{d.get('port')} {d.get('phase') or 'off'} "
                         f"({_why(d, 'tg')})")
            continue
        sp = f" spec {d['spec'] * 100:.0f}%" if d.get("spec") is not None else ""
        tag = f":{d['port']} " if multi else ""
        # a log line has no room for a column that says "this one is from the request
        # that just ended", so it says it inline. Writing the last rate bare is the same
        # defect the panel was carrying: a past number wearing the present tense.
        def _sp(live, last, dec):
            if live is not None:
                return _n(live, dec)
            return f"{_n(last, dec)}(last)" if last is not None else "—"
        parts.append(f"llama {tag}{d.get('phase')} "
                     f"pp {_sp(d.get('pp'), d.get('pp_last'), 0)} "
                     f"tg {_sp(d.get('tg'), d.get('tg_last'), 1)}{sp}")
    return time.strftime("%H:%M:%S") + " | " + " | ".join(parts)


def _maybe_enable_rapl():
    """CPU wattage comes from the RAPL energy counter, which most kernels expose only to
    root (the Platypus side-channel mitigation). If it is unreadable and we are on a
    terminal, offer to open it for this session with one sudo call, the same thing the
    old build did. The README's udev rule makes it permanent instead."""
    if not RAPL_CPU or read_int(f"{RAPL_CPU}/energy_uj", -1) >= 0:
        return
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return
    try:
        ans = input("CPU power needs root — enable RAPL reading for this session "
                    "via sudo? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return
    if ans not in ("y", "yes"):
        return
    try:
        subprocess.run(["sudo", "chmod", "-R", "a+r", "/sys/devices/virtual/powercap"],
                       timeout=120)
    except Exception as e:
        print(f"could not enable RAPL ({e}); continuing without CPU power")


def main():
    argv = sys.argv[1:]
    if "--help" in argv or "-h" in argv:
        print("llamagputop — a terminal GPU + llama.cpp inference monitor for Linux.\n")
        print("Usage: llamagputop.py [PORT] [--once | --line | --probe]\n")
        print("  PORT      focus one llama.cpp or vLLM port; omit to auto-detect EVERY")
        print("            running server (each gets its own panel)")
        print("  --once    print one status line and exit    (for scripts)")
        print("  --line    print a status line every tick    (for logging)")
        print("  --probe   dump the detected hardware and exit")
        print("  -h, --help  this help\n")
        print("TUI keys:  q quit   ↑↓ PgUp/PgDn Home/End scroll   +/- refresh rate   z reset history")
        print("Honors NO_COLOR. No dependencies beyond the Python standard library;")
        print("optional helpers used when present: lspci, intel_gpu_top, nvtop, nvidia-smi.")
        print("LLAMAGPUTOP_VLLM=host:port[,...] adds vLLM servers discovery cannot reach.")
        print("radiance and Tharel servers are found from the process list like the others.")
        return
    port = next((a for a in argv if a.isdigit()), None)
    gpus, feeds = discover_gpus()
    if "--probe" in argv:
        probe()
        return
    if "--once" in argv or "--line" in argv:
        for f in feeds.values():
            f.start()
        time.sleep(2.5)
        _collect(gpus, port)          # prime the derivatives
        try:
            if "--once" in argv:
                time.sleep(1.1)
                print(_text_line(*_collect(gpus, port)))
            else:
                while True:
                    print(_text_line(*_collect(gpus, port)), flush=True)
                    time.sleep(_interval())
        except KeyboardInterrupt:
            pass
        finally:
            for f in feeds.values():
                f.stop = True
        return
    _maybe_enable_rapl()
    curses.wrapper(_tui, gpus, feeds, port)


if __name__ == "__main__":
    main()
