r"""
bench_survey.py - first script of the Team 5 test plan.

Finds every instrument on the bench, identifies it, reads its present
settings and readings, and compares what it found with what the test plan
needs:
    * supply: VDD = 1.4 V on one output, a second output for the ADC input (T4)
    * two clocks: ADC_CLK and PWM_CLK (separate generator or the scope's WaveGen)
    * electronic load, DMM, 4-channel scope

The chip itself (Kp, Ki, setpoint, OFF_EN, resets) is set by hand in the GUI on
the separate laptop. These scripts never talk to the FPGA; test scripts pause
and say what to set in the GUI, then continue when you press Enter.

It is READ-ONLY. It never turns an output or input on or off and never changes
a setpoint. Apart from queries, the only commands it sends are *CLS (to clear
an instrument after a query it doesn't support) and go-to-local at the end so
the front panels work again.

Usage, from the repo folder on the lab computer:
    python scripts\bench_survey.py
    python scripts\bench_survey.py --measure-scope   # also measure avg / p-p / freq on the displayed scope channels
    python scripts\bench_survey.py --extra TCPIP0::192.168.1.20::inst0::INSTR
    python scripts\bench_survey.py --write-config    # replace config\bench.json addresses with what was found

Output:
    the console report (also saved as data\bench\survey_<date_time>.txt), and
    data\bench\survey_<date_time>.json with every setting, reading, command and reply.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchlib as bl  # noqa: E402

OPT = 1200  # ms timeout for optional queries an instrument may not support

REPORT = []


def out(line=""):
    print(line)
    REPORT.append(line)


# ---------------------------------------------------------------------------
# Per-role surveys (queries only)
# ---------------------------------------------------------------------------
def q_opt(inst, cmd, cache):
    """Optional query: skip commands that already failed on this instrument
    (e.g. if :CHANnel1:LABel? is unsupported, don't wait on CHANnel2-4)."""
    key = "".join("n" if ch.isdigit() else ch for ch in cmd)
    if key in cache:
        return None
    r = inst.q(cmd, timeout_ms=OPT)
    if r is None:
        cache.add(key)
    return r


def survey_supply(inst, model):
    cache = set()
    d = {"channels": []}
    first = inst.q("MEAS:VOLT? (@1)")
    d["channel_list_syntax"] = first is not None
    known = bl.known_supply_channels(model)
    n = known or (4 if first is not None else 1)
    for ch in range(1, n + 1):
        sfx = f" (@{ch})" if d["channel_list_syntax"] else ""
        mv = first if ch == 1 else inst.q("MEAS:VOLT?" + sfx)
        if mv is None and not known and ch > 1:
            break  # ran past the last output
        d["channels"].append({
            "ch": ch,
            "v_set": bl.num(inst.q("VOLT?" + sfx)),
            "i_limit": bl.num(inst.q("CURR?" + sfx)),
            "on": bl.onoff(inst.q("OUTP?" + sfx)),
            "v_meas": bl.num(mv),
            "i_meas": bl.num(inst.q("MEAS:CURR?" + sfx)),
            "ovp": bl.num(q_opt(inst, "VOLT:PROT?" + sfx, cache)),
            "ocp_on": bl.onoff(q_opt(inst, "CURR:PROT:STAT?" + sfx, cache)),
        })
    return d


def survey_eload(inst, model):
    cache = set()
    mode = q_opt(inst, "FUNC?", cache) or q_opt(inst, "MODE?", cache)
    state = inst.q("INP?")
    if state is None:
        state = inst.q("INP? (@1)")
    return {
        "input_on": bl.onoff(state),
        "mode": mode,
        "i_set": bl.num(inst.q("CURR?")),
        "v_set": bl.num(q_opt(inst, "VOLT?", cache)),
        "r_set": bl.num(q_opt(inst, "RES?", cache)),
        "i_range": bl.num(q_opt(inst, "CURR:RANG?", cache)),
        "remote_sense": q_opt(inst, "VOLT:SENS:SOUR?", cache),
        "v_meas": bl.num(inst.q("MEAS:VOLT?")),
        "i_meas": bl.num(inst.q("MEAS:CURR?")),
    }


def survey_scope(inst, model, measure):
    cache = set()
    n = bl.trailing_digit_count(model, 4)
    d = {"analog_channels": n, "channels": [], "wavegen": []}
    d["options"] = q_opt(inst, "*OPT?", cache)
    d["run_state"] = q_opt(inst, ":RSTate?", cache)
    d["timebase_s_div"] = bl.num(inst.q(":TIMebase:SCALe?"))
    d["trigger"] = {
        "sweep": q_opt(inst, ":TRIGger:SWEep?", cache),
        "mode": q_opt(inst, ":TRIGger:MODE?", cache),
        "source": q_opt(inst, ":TRIGger:EDGE:SOURce?", cache),
        "level": bl.num(q_opt(inst, ":TRIGger:EDGE:LEVel?", cache)),
        "slope": q_opt(inst, ":TRIGger:EDGE:SLOPe?", cache),
    }
    for ch in range(1, n + 1):
        p = f":CHANnel{ch}"
        c = {
            "ch": ch,
            "on": bl.onoff(inst.q(p + ":DISPlay?")),
            "v_div": bl.num(inst.q(p + ":SCALe?")),
            "offset": bl.num(q_opt(inst, p + ":OFFSet?", cache)),
            "coupling": q_opt(inst, p + ":COUPling?", cache),
            "impedance": q_opt(inst, p + ":IMPedance?", cache),
            "probe": bl.num(q_opt(inst, p + ":PROBe?", cache)),
            "label": (q_opt(inst, p + ":LABel?", cache) or "").strip('"'),
            "bw_limit": bl.onoff(q_opt(inst, p + ":BWLimit?", cache)),
        }
        if measure and c["on"]:
            src = f"CHANnel{ch}"
            c["avg"] = bl.num(inst.q(f":MEASure:VAVerage? {src}", timeout_ms=5000))
            c["vpp"] = bl.num(inst.q(f":MEASure:VPP? {src}", timeout_ms=5000))
            c["freq"] = bl.num(inst.q(f":MEASure:FREQuency? {src}", timeout_ms=5000))
        d["channels"].append(c)
    d["digital_pods_on"] = [pod for pod in (1, 2)
                            if bl.onoff(q_opt(inst, f":POD{pod}:DISPlay?", cache))]

    # Built-in WaveGen: :WGEN1/:WGEN2 on dual-WaveGen models, :WGEN on single.
    for prefix in (":WGEN1", ":WGEN2", ":WGEN"):
        if prefix == ":WGEN" and d["wavegen"]:
            break
        state = inst.q(prefix + ":OUTPut?", timeout_ms=OPT)
        if state is None:
            continue
        d["wavegen"].append({
            "name": "WaveGen " + (prefix[-1] if prefix[-1].isdigit() else "1"),
            "on": bl.onoff(state),
            "function": inst.q(prefix + ":FUNCtion?"),
            "freq": bl.num(inst.q(prefix + ":FREQuency?")),
            "high": bl.num(inst.q(prefix + ":VOLTage:HIGH?")),
            "low": bl.num(inst.q(prefix + ":VOLTage:LOW?")),
            "load": bl.load_str(q_opt(inst, prefix + ":OUTPut:LOAD?", cache)),
            "duty": bl.num(q_opt(inst, prefix + ":FUNCtion:SQUare:DCYCle?", cache)),
        })
    return d


def survey_dmm(inst, model):
    cache = set()
    d = {
        "config": inst.q("CONF?"),
        "terminals": q_opt(inst, "ROUT:TERM?", cache),
        "trigger_source": q_opt(inst, "TRIG:SOUR?", cache),
        "sample_count": bl.num(q_opt(inst, "SAMP:COUN?", cache)),
    }
    trig = (d["trigger_source"] or "IMM").upper()
    if trig.startswith("IMM") and d["sample_count"] in (None, 1.0):
        d["reading"] = bl.num(inst.q("READ?", timeout_ms=10000))
    return d


def survey_generator(inst, model):
    cache = set()
    d = {"channels": []}
    # Probe channels instead of trusting the model number (33510B is 2-channel).
    for ch in (1, 2):
        src = f"SOUR{ch}:"
        func = inst.q(src + "FUNC?", timeout_ms=OPT)
        outp = f"OUTP{ch}"
        if func is None and ch == 1:      # single-channel syntax (33210A, 33220A)
            src, outp = "", "OUTP"
            func = inst.q("FUNC?")
        if func is None:
            break
        d["channels"].append({
            "name": f"{model} CH{ch}" if src else model,
            "on": bl.onoff(inst.q(outp + "?")),
            "function": func,
            "freq": bl.num(inst.q(src + "FREQ?")),
            "freq_max_this_function": bl.num(q_opt(inst, src + "FREQ? MAX", cache)),
            "high": bl.num(inst.q(src + "VOLT:HIGH?")),
            "low": bl.num(inst.q(src + "VOLT:LOW?")),
            "load": bl.load_str(q_opt(inst, outp + ":LOAD?", cache)),
            "duty": bl.num(q_opt(inst, src + "FUNC:SQU:DCYC?", cache)),
        })
    return d


SURVEYS = {
    "supply": survey_supply,
    "eload": survey_eload,
    "dmm": survey_dmm,
    "generator": survey_generator,
}


# ---------------------------------------------------------------------------
# PYNQ-Z2 / Vivado / chip driver code
# ---------------------------------------------------------------------------
def survey_fpga():
    d = {"usb_serial": [], "ftdi": [], "vivado": [], "chip_driver": None,
         "build_dir": None, "notes": []}
    try:
        from serial.tools import list_ports
        for p in list_ports.comports():
            e = {"port": p.device, "description": p.description,
                 "vid": f"{p.vid:04X}" if p.vid is not None else None,
                 "pid": f"{p.pid:04X}" if p.pid is not None else None}
            d["usb_serial"].append(e)
            if p.vid == 0x0403:
                d["ftdi"].append(e)
    except ImportError:
        d["notes"].append("pyserial not installed; used the Windows device list instead")
        if sys.platform.startswith("win"):
            ps = ("Get-CimInstance Win32_PnPEntity | Where-Object { $_.DeviceID -like '*VID_0403*' } "
                  "| ForEach-Object { $_.Name + ' | ' + $_.DeviceID }")
            try:
                r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                                   capture_output=True, text=True, timeout=30)
                for line in r.stdout.splitlines():
                    if line.strip():
                        d["ftdi"].append({"description": line.strip()})
            except Exception as e:  # noqa: BLE001
                d["notes"].append(f"Windows device list failed: {e}")

    found = []
    for name in ("vivado", "vivado.bat"):
        w = shutil.which(name)
        if w:
            found.append(w)
    for pattern in ("C:/Xilinx/Vivado/*/bin/vivado.bat",
                    "C:/Xilinx/*/Vivado/bin/vivado.bat",
                    "C:/AMDDesignTools/*/Vivado/bin/vivado.bat",
                    "D:/Xilinx/Vivado/*/bin/vivado.bat",
                    "/tools/Xilinx/Vivado/*/bin/vivado",
                    "/opt/Xilinx/Vivado/*/bin/vivado"):
        found += glob.glob(pattern)
    d["vivado"] = sorted({os.path.normpath(f) for f in found})

    home = Path.home()
    roots = [os.environ.get("PYNQ_CHIP_DRIVER")]
    for base in (home / "Documents", home / "OneDrive" / "Documents", home, bl.REPO.parent):
        roots += [base / "pynq_chip_driver" / "pynq_chip_driver", base / "pynq_chip_driver"]
    for r in roots:
        if r and (Path(r) / "gui_v5" / "chip_backends.py").exists():
            d["chip_driver"] = str(Path(r))
            break
    b = home / "pynq_chip_driver_build"
    d["build_dir"] = str(b) if b.exists() else None
    return d


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def yn(v):
    return {True: "ON", False: "off", None: "?"}[v]


def print_instrument(entry):
    role, m = entry["role"], entry["idn"]["model"]
    out(f"--- {role.upper()}: {entry['idn']['manufacturer']} {m}  (s/n {entry['idn']['serial']})")
    out(f"    address: {entry['address']}")
    s = entry.get("state") or {}
    if role == "supply":
        for c in s.get("channels", []):
            extra = ""
            if c["ovp"] is not None:
                extra += f", OVP {bl.eng(c['ovp'], 'V')}"
            if c["ocp_on"] is not None:
                extra += f", OCP {'on' if c['ocp_on'] else 'off'}"
            out(f"    output {c['ch']}: {yn(c['on']):>3}  set {bl.eng(c['v_set'], 'V')} / "
                f"limit {bl.eng(c['i_limit'], 'A')}   reads {bl.eng(c['v_meas'], 'V')}, "
                f"{bl.eng(c['i_meas'], 'A')}{extra}")
    elif role == "eload":
        out(f"    input {yn(s.get('input_on'))}, mode {s.get('mode')}, CC setpoint "
            f"{bl.eng(s.get('i_set'), 'A')}, current range {bl.eng(s.get('i_range'), 'A')}, "
            f"sense {s.get('remote_sense')}")
        out(f"    reads {bl.eng(s.get('v_meas'), 'V')}, {bl.eng(s.get('i_meas'), 'A')}")
    elif role == "dmm":
        out(f"    config {s.get('config')}, terminals {s.get('terminals')}, "
            f"trigger {s.get('trigger_source')}")
        if "reading" in s:
            out(f"    reading: {s['reading']}")
    elif role == "scope":
        out(f"    {s.get('analog_channels')} analog channels, run state {s.get('run_state')}, "
            f"timebase {bl.eng(s.get('timebase_s_div'), 's')}/div")
        t = s.get("trigger", {})
        out(f"    trigger: {t.get('mode')} {t.get('sweep')}, source {t.get('source')}, "
            f"level {bl.eng(t.get('level'), 'V')}, slope {t.get('slope')}")
        for c in s.get("channels", []):
            line = (f"    CH{c['ch']}: {yn(c['on']):>3}  {bl.eng(c['v_div'], 'V')}/div, "
                    f"{c['coupling']}, {c['impedance']}, probe {c['probe']}:1, label '{c['label']}'")
            if "avg" in c:
                line += (f"   avg {bl.eng(c['avg'], 'V')}, p-p {bl.eng(c['vpp'], 'V')}, "
                         f"freq {bl.eng(c['freq'], 'Hz')}")
            out(line)
        if s.get("digital_pods_on"):
            out(f"    digital pods displayed: {s['digital_pods_on']}")
        for w in s.get("wavegen", []):
            print_clock(w)
        if not s.get("wavegen"):
            out("    no built-in WaveGen answered")
    elif role == "generator":
        for c in s.get("channels", []):
            print_clock(c)
    elif role == "smu":
        out("    (source-measure unit - not used by the test plan yet)")
    if entry.get("errors_before"):
        out(f"    errors already in its queue: {entry['errors_before']}")
    out()


def print_clock(c):
    out(f"    {c['name']}: {yn(c['on']):>3}  {c['function']} {bl.eng(c['freq'], 'Hz')}, "
        f"high {bl.eng(c['high'], 'V')}, low {bl.eng(c['low'], 'V')}, load {c['load']}"
        + (f", duty {c['duty']}%" if c.get("duty") is not None else "")
        + (f", max for this function {bl.eng(c['freq_max_this_function'], 'Hz')}"
           if c.get("freq_max_this_function") else ""))


def requirements(found, fpga, vdd):
    """Compare what was found with the test plan. Returns (status, text) rows."""
    rows = []
    by_role = {}
    for e in found:
        by_role.setdefault(e["role"], []).append(e)

    # Supply ---------------------------------------------------------------
    sup = by_role.get("supply", [])
    if not sup:
        rows.append(("MISSING", "Power supply (VDD and the ADC test input)."))
    else:
        chans = sup[0]["state"]["channels"]
        m = sup[0]["idn"]["model"]
        if len(chans) >= 2:
            rows.append(("OK", f"Supply {m} has {len(chans)} outputs: one for VDD = {vdd} V, "
                               "one for the ADC test input (T4)."))
        else:
            rows.append(("CHECK", f"Supply {m} shows {len(chans)} output(s); T4 needs a second "
                                  "output for the ADC test input."))
        vdd_ch = [c for c in chans if c["v_set"] is not None and abs(c["v_set"] - vdd) < 0.05]
        if vdd_ch:
            for c in vdd_ch:
                rows.append(("OK", f"Supply output {c['ch']} is set to {bl.eng(c['v_set'], 'V')} "
                                   f"(output {yn(c['on'])}, limit {bl.eng(c['i_limit'], 'A')}, "
                                   f"drawing {bl.eng(c['i_meas'], 'A')}): looks like VDD."))
                if c["i_limit"] is not None and c["i_limit"] > 0.5:
                    rows.append(("CHECK", f"Output {c['ch']} current limit is "
                                          f"{bl.eng(c['i_limit'], 'A')}; T0 starts at 100 mA."))
        else:
            rows.append(("CHECK", f"No supply output is set to {vdd} V yet "
                                  "(the T0 script will set it)."))
        for c in chans:
            if c["on"] and c["v_set"] is not None and c["v_set"] > vdd + 0.2:
                rows.append(("CHECK", f"Supply output {c['ch']} is ON at {bl.eng(c['v_set'], 'V')}, "
                                      f"above the chip's {vdd} V VDD. Make sure it is not wired "
                                      "to the board."))

    # Clocks ---------------------------------------------------------------
    clocks = []
    for g in by_role.get("generator", []):
        clocks += g["state"]["channels"]
    for s in by_role.get("scope", []):
        clocks += s["state"].get("wavegen", [])
    if not clocks:
        rows.append(("MISSING", "Clock sources for ADC_CLK and PWM_CLK (no generator or WaveGen "
                                "answered)."))
    else:
        names = ", ".join(c["name"] for c in clocks)
        rows.append(("OK" if len(clocks) >= 2 else "CHECK",
                     f"{len(clocks)} clock output(s) found: {names}."))
        for c in clocks:
            f = c.get("freq")
            if f:
                fsw = f / bl.PWM_COUNTER_STEPS
                ripple = vdd * 0.25 / (bl.L_HENRY * fsw)
                warn = (" (too high for 2.2 uH: only with the inductor disconnected)"
                        if ripple > 1.0 else "")
                rows.append(("INFO", f"{c['name']} at {bl.eng(f, 'Hz')}: as PWM_CLK -> fsw "
                                     f"{bl.eng(fsw, 'Hz')}, inductor ripple ~{ripple:.2g} A p-p "
                                     f"at D = 0.5{warn}; as ADC_CLK -> PI update "
                                     f"{bl.eng(f / bl.ADC_CLKS_PER_CONV, 'Hz')}."))
            if c.get("high") is not None and c["high"] > vdd + 0.1:
                rows.append(("CHECK", f"{c['name']} high level is {bl.eng(c['high'], 'V')} "
                                      f"(output {yn(c.get('on'))}), above VDD ({vdd} V). Set it "
                                      f"to {vdd} V before it drives a chip clock pin."))
            if c.get("load") == "High-Z":
                rows.append(("CHECK", f"{c['name']} load setting is High-Z. The carrier "
                                      "terminates the clocks in 50 ohm (R14, R17), so the real "
                                      "levels are about half of what is displayed. Set it to 50 ohm."))
        rows.append(("INFO", "Switching frequency = PWM_CLK / 512: 100 kHz needs 51.2 MHz, "
                             "250 kHz needs 128 MHz, 1 MHz needs 512 MHz."))

    # Load, DMM, scope -----------------------------------------------------
    el = by_role.get("eload", [])
    if not el:
        rows.append(("MISSING", "Electronic load."))
    else:
        s = el[0]["state"]
        rows.append(("OK", f"E-load {el[0]['idn']['model']}: input {yn(s['input_on'])}, "
                           f"reads {bl.eng(s['v_meas'], 'V')} at its terminals."))
        if s["input_on"]:
            rows.append(("CHECK", f"E-load input is ON ({s['mode']}, "
                                  f"{bl.eng(s['i_set'], 'A')}). Scripts expect it off at start."))
    dmm = by_role.get("dmm", [])
    rows.append(("OK", f"DMM {dmm[0]['idn']['model']}.") if dmm else ("MISSING", "DMM."))
    sc = by_role.get("scope", [])
    if not sc:
        rows.append(("MISSING", "Oscilloscope."))
    else:
        n = sc[0]["state"]["analog_channels"]
        rows.append(("OK" if n >= 4 else "CHECK",
                     f"Scope {sc[0]['idn']['model']} with {n} analog channels "
                     "(plan: HI_PWM, LO_PWM or VSW, VOUT, ARST)."))

    rows.append(("INFO", "Chip settings are made by hand in the GUI on the separate laptop; "
                         "test scripts will pause and tell you what to set."))

    # FPGA side (only with --fpga) -----------------------------------------
    if fpga is not None:
        if fpga["ftdi"]:
            ports = ", ".join(p.get("port") or p.get("description", "") for p in fpga["ftdi"])
            rows.append(("OK", f"FTDI USB device(s) seen (the PYNQ-Z2 uses one): {ports}."))
        else:
            rows.append(("MISSING", "PYNQ-Z2 not seen on USB (no FTDI 0403 device). Plug in its "
                                    "USB cable and power it on."))
        if fpga["vivado"]:
            rows.append(("OK", f"Vivado: {fpga['vivado'][-1]}"))
        else:
            rows.append(("MISSING", "Vivado not found on PATH or in C:\\Xilinx / C:\\AMDDesignTools "
                                    "(the chip scripts drive the FPGA through Vivado's hw_server)."))
        if fpga["chip_driver"]:
            rows.append(("OK", f"pynq_chip_driver v5 code: {fpga['chip_driver']}"))
        else:
            rows.append(("CHECK", "pynq_chip_driver (gui_v5/chip_backends.py) not found in "
                                  "Documents or next to this repo. Set the PYNQ_CHIP_DRIVER "
                                  "environment variable to its folder."))
    return rows


# ---------------------------------------------------------------------------
# Config file
# ---------------------------------------------------------------------------
def update_config(found, overwrite):
    cfg = bl.load_config()
    first = {}
    for e in found:
        if e["role"] in bl.ROLES and e["role"] not in first:
            first[e["role"]] = e
    notes = []
    changed = False
    for role, e in first.items():
        entry = {"address": e["address"], "model": e["idn"]["model"]}
        cur = cfg.get(role)
        cur_addr = cur.get("address") if isinstance(cur, dict) else cur
        if not cur_addr:
            cfg[role] = entry
            changed = True
            notes.append(f"added {role}: {entry['model']} at {entry['address']}")
        elif cur_addr != e["address"]:
            if overwrite:
                cfg[role] = entry
                changed = True
                notes.append(f"replaced {role}: {cur_addr} -> {entry['address']}")
            else:
                notes.append(f"config has {role} at {cur_addr} but found {entry['model']} at "
                             f"{entry['address']} (run with --write-config to replace)")
    for role in bl.ROLES:
        cur = cfg.get(role)
        cur_addr = cur.get("address") if isinstance(cur, dict) else cur
        if cur_addr and role not in first:
            notes.append(f"config lists {role} at {cur_addr}, but it did not answer")
    if changed:
        bl.save_config(cfg)
    return notes


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Read-only survey of the Team 5 bench.")
    ap.add_argument("--py", action="store_true", help="use the pyvisa-py backend")
    ap.add_argument("--serial", action="store_true", help="also probe serial (ASRL) VISA ports")
    ap.add_argument("--extra", nargs="*", default=[], help="additional VISA addresses to try")
    ap.add_argument("--measure-scope", action="store_true",
                    help="measure avg, p-p and frequency on the displayed scope channels "
                         "(adds those measurements to the scope screen)")
    ap.add_argument("--fpga", action="store_true",
                    help="also look for a PYNQ-Z2 / Vivado on THIS computer (normally the "
                         "chip GUI runs on a separate laptop)")
    ap.add_argument("--write-config", action="store_true",
                    help="replace addresses in config/bench.json with the ones found")
    ap.add_argument("--vdd", type=float, default=bl.VDD_NOMINAL, help="planned VDD (default 1.4)")
    args = ap.parse_args()

    stamp = bl.run_stamp()
    rm = bl.open_rm(args.py)
    out(f"Team 5 bench survey  {stamp}")
    out(f"VISA library: {rm.visalib}")
    out()

    try:
        listed = list(rm.list_resources("?*::INSTR"))
    except Exception:  # noqa: BLE001
        listed = []
    cfg = bl.load_config()
    cfg_addrs = [v.get("address") if isinstance(v, dict) else v
                 for k, v in cfg.items() if k in bl.ROLES]
    addresses = []
    for a in listed + [a for a in cfg_addrs if a] + args.extra:
        if a not in addresses:
            addresses.append(a)
    skipped = [a for a in addresses if a.upper().startswith("ASRL")]
    if not args.serial:
        addresses = [a for a in addresses if not a.upper().startswith("ASRL")]
    out(f"{len(addresses)} VISA address(es) to probe"
        + (f" ({len(skipped)} serial port(s) skipped; --serial probes them)" if skipped and not args.serial else ""))
    out()

    found, failed = [], []
    for addr in addresses:
        try:
            inst = bl.Inst(rm, addr)
        except Exception as e:  # noqa: BLE001
            failed.append({"address": addr, "error": f"could not open: {e}"})
            continue
        try:
            idn = inst.identify()
            if not idn:
                failed.append({"address": addr, "error": "no reply to *IDN? (in use by BenchVue "
                                                         "or another program?)"})
                continue
            info = bl.parse_idn(idn)
            role = bl.classify(info["model"])
            entry = {"address": addr, "idn": info, "role": role}
            entry["errors_before"] = inst.error_queue()
            fn = survey_scope if role == "scope" else SURVEYS.get(role)
            if fn is survey_scope:
                entry["state"] = fn(inst, info["model"], args.measure_scope)
            elif fn:
                entry["state"] = fn(inst, info["model"])
            else:
                entry["state"] = {}
            entry["errors_after"] = inst.error_queue()
            entry["log"] = inst.log
            found.append(entry)
        finally:
            inst.to_local(scpi_local=False)
            inst.close()
    rm.close()

    order = {r: i for i, r in enumerate(("supply", "eload", "scope", "generator", "dmm", "smu"))}
    found.sort(key=lambda e: order.get(e["role"], 99))
    out("=" * 78)
    out("INSTRUMENTS")
    out("=" * 78)
    for e in found:
        print_instrument(e)
    for f in failed:
        out(f"--- NO ANSWER: {f['address']}\n    {f['error']}\n")

    fpga = None
    if args.fpga:
        fpga = survey_fpga()
        out("--- PYNQ-Z2 / Vivado")
        for p in fpga["ftdi"]:
            out(f"    FTDI: {p.get('port', '')} {p.get('description', '')}")
        if not fpga["ftdi"]:
            out("    no FTDI USB device seen")
        out(f"    Vivado: {', '.join(fpga['vivado']) or 'not found'}")
        out(f"    pynq_chip_driver: {fpga['chip_driver'] or 'not found'}")
        out(f"    build folder ~/pynq_chip_driver_build: {'yes' if fpga['build_dir'] else 'no'}")
        for n in fpga["notes"]:
            out(f"    note: {n}")
        out()

    out("=" * 78)
    out("WHAT THE TEST PLAN NEEDS")
    out("=" * 78)
    for status, text in requirements(found, fpga, args.vdd):
        out(f"[{status:<7}] {text}")
    out()

    notes = update_config(found, args.write_config)
    out("config/bench.json: " + ("; ".join(notes) if notes else "matches what was found"))

    outdir = bl.DATA_DIR / "bench"
    outdir.mkdir(parents=True, exist_ok=True)
    jpath = outdir / f"survey_{stamp}.json"
    tpath = outdir / f"survey_{stamp}.txt"
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump({"stamp": stamp, "vdd_planned": args.vdd, "instruments": found,
                   "no_answer": failed, "fpga": fpga, "config_notes": notes}, f, indent=2)
    out(f"Saved {jpath.relative_to(bl.REPO)} and {tpath.name}")
    with open(tpath, "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT) + "\n")


if __name__ == "__main__":
    main()
