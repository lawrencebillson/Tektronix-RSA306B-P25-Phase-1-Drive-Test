#!/usr/bin/env python3
"""
p25_channel_power_logger.py

Drive-test channel power logger for a Tektronix RSA306B, using the
Tektronix RSA_API (direct USB control) rather than SignalVu-PC automation.

Measures channel power on a P25 Phase 1 control channel by integrating
the linear power in a 12.5 kHz window around the center frequency, using
a power (linear) average of N sweeps per reading, output at ~1 Hz.

--------------------------------------------------------------------------
SETUP (do this once)
--------------------------------------------------------------------------
1. CLOSE SignalVu-PC completely (check Task Manager too). The RSA306B can
   only be held open by one application at a time. If SignalVu-PC (or a
   leftover process from it) still owns the USB device, this script will
   either fail to connect or silently read stale/garbage data - this is
   almost certainly why your previous script "kind of worked" but never
   changed when you removed the signal.

2. Download and install the RSA API (64-bit, Windows) from Tektronix:
   https://www.tek.com/model/rsa306-software
   This installs RSA_API.dll, normally under:
   C:\\Tektronix\\RSA_API\\lib\\x64

3. Download RSA_API.py (the ctypes Python wrapper) from Tektronix's repo:
   https://github.com/tektronix/RSA_API/blob/master/Python/RSA_API.py
   Put it in the same folder as this script (or update RSA_API_PY_DIR below).

4. pip install numpy pyserial pynmea2

5. Update RSA_API_DLL_DIR and RSA_API_PY_DIR below to match your install.
   Update GPS_PORT below to match your GPS receiver's COM port (Device
   Manager -> Ports (COM & LPT)).

6. Run: python p25_channel_power_logger.py
   Each reading is printed to the console AND appended to a timestamped
   CSV file in the working directory (lat/lon/elevation come from your
   GPS's GGA NMEA sentences).
--------------------------------------------------------------------------
"""

import csv
import os
import sys
import threading
import time
from ctypes import *
from datetime import datetime

import numpy as np
import serial
import pynmea2

# ============================ PATHS - EDIT THESE ============================
RSA_API_DLL_DIR = r"C:\Tektronix\RSA_API\lib\x64"   # folder containing RSA_API.dll
RSA_API_PY_DIR = r"C:\Tektronix\RSA_API\Python"      # folder containing RSA_API.py
# =============================================================================

sys.path.append(RSA_API_PY_DIR)
try:
    from RSA_API import *  # noqa: F401,F403  (Tektronix ctypes wrapper)
except ImportError:
    print("ERROR: could not import RSA_API.py.")
    print(f"Make sure it exists at: {RSA_API_PY_DIR}")
    print("Download it from: https://github.com/tektronix/RSA_API/blob/master/Python/RSA_API.py")
    sys.exit(1)

# Capture the directory the script was actually launched from, BEFORE we chdir
# into the DLL folder below - otherwise output files end up in the DLL folder
# instead of wherever you ran the script from.
ORIGINAL_CWD = os.getcwd()

os.chdir(RSA_API_DLL_DIR)

# IMPORTANT: since Python 3.8, chdir() alone no longer puts this folder on the
# DLL search path for RSA_API.dll's *dependencies* (BaseDSPL.dll, RSA300API.dll,
# RSA500API.dll, SharedUtils.dll, GPMeasDSP.dll). We have to register it explicitly,
# otherwise LoadLibrary fails with "could not find module (or one of its dependencies)".
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(RSA_API_DLL_DIR)

try:
    rsa = cdll.LoadLibrary(os.path.join(RSA_API_DLL_DIR, "RSA_API.dll"))
except OSError as e:
    print(f"ERROR: could not load RSA_API.dll from {RSA_API_DLL_DIR}: {e}")
    print("Double-check that BaseDSPL.dll, RSA300API.dll, RSA500API.dll, SharedUtils.dll,")
    print("and GPMeasDSP.dll are all present in that same folder.")
    sys.exit(1)

# ============================ MEASUREMENT SETTINGS ============================
CENTER_FREQ_HZ = 502.780e6      # P25 control channel center
REF_LEVEL_DBM = -40.0           # as requested
CHANNEL_BW_HZ = 12500.0         # P25 Phase 1 nominal channel bandwidth (12.5 kHz)
SPAN_HZ = 25000.0               # 2x channel BW gives margin either side for integration
RBW_HZ = 100.0                  # narrow relative to channel BW for accurate integration
SWEEPS_TO_AVERAGE = 5           # linear-power average per reading
UPDATE_INTERVAL_S = 1.0         # target output rate

GPS_PORT = "COM7"
GPS_BAUD = 4800                 # standard NMEA0183 rate; try 9600 or 38400 if this gives nothing
GPS_MAX_FIX_AGE_S = 5.0         # flag a fix as stale if older than this

CSV_PATH = os.path.join(ORIGINAL_CWD, f"p25_drive_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
# ================================================================================


def format_timestamp(dt):
    """Formats a datetime as e.g. '7/26/2026  3:37:35 PM'
    (no leading zeros on month/day/hour, two spaces before the time)."""
    hour12 = dt.hour % 12
    if hour12 == 0:
        hour12 = 12
    ampm = "AM" if dt.hour < 12 else "PM"
    return f"{dt.month}/{dt.day}/{dt.year}  {hour12}:{dt.minute:02d}:{dt.second:02d} {ampm}"


class GPSReader:
    """Background thread that continuously reads NMEA GGA sentences from a
    serial GPS receiver and keeps the most recent fix available. Reading GPS
    in its own thread means a slow/quiet GPS never blocks the RF measurement
    loop, and the RF loop always just grabs whatever the latest fix is."""

    def __init__(self, port, baud):
        self.port = port
        self.baud = baud
        self._lock = threading.Lock()
        self._latest = {
            "lat": None,
            "lon": None,
            "elev_m": None,
            "fix_quality": None,
            "num_sats": None,
            "fix_time": None,  # time.time() when this fix was parsed
        }
        self._stop_event = threading.Event()
        self._ser = None
        self._thread = None

    def start(self):
        try:
            self._ser = serial.Serial(self.port, self.baud, timeout=1)
        except serial.SerialException as e:
            print(f"WARNING: could not open GPS port {self.port}: {e}")
            print("Continuing WITHOUT GPS - lat/lon/elevation will be blank in the CSV.")
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        print(f"GPS reader started on {self.port} @ {self.baud} baud.")

    def _run(self):
        while not self._stop_event.is_set():
            try:
                raw = self._ser.readline().decode("ascii", errors="replace").strip()
            except serial.SerialException:
                break
            if not raw.startswith("$") or "GGA" not in raw:
                continue
            try:
                msg = pynmea2.parse(raw)
            except pynmea2.ParseError:
                continue
            if msg.gps_qual == 0:  # 0 = no fix
                continue
            with self._lock:
                self._latest["lat"] = msg.latitude
                self._latest["lon"] = msg.longitude
                self._latest["elev_m"] = msg.altitude
                self._latest["fix_quality"] = msg.gps_qual
                self._latest["num_sats"] = msg.num_sats
                self._latest["fix_time"] = time.time()

    def get_fix(self):
        """Returns (lat, lon, elev_m, fix_quality, num_sats, age_s) using the
        most recent GGA fix. Any field is None if no fix has been seen yet."""
        with self._lock:
            fix = dict(self._latest)
        if fix["fix_time"] is None:
            return None, None, None, None, None, None
        age_s = time.time() - fix["fix_time"]
        return fix["lat"], fix["lon"], fix["elev_m"], fix["fix_quality"], fix["num_sats"], age_s

    def stop(self):
        self._stop_event.set()
        if self._ser is not None:
            try:
                self._ser.close()
            except serial.SerialException:
                pass


def err_check(return_status):
    """Raise immediately if any RSA_API call fails, instead of failing silently."""
    if ReturnStatus(return_status) != ReturnStatus.noError:
        raise RSAError(ReturnStatus(return_status).name)


def search_connect():
    num_found = c_int(0)
    int_array = c_int * DEVSRCH_MAX_NUM_DEVICES
    device_ids = int_array()
    device_serial = create_string_buffer(DEVSRCH_SERIAL_MAX_STRLEN)
    device_type = create_string_buffer(DEVSRCH_TYPE_MAX_STRLEN)
    api_version = create_string_buffer(DEVINFO_MAX_STRLEN)

    rsa.DEVICE_GetAPIVersion(api_version)
    print(f"RSA API version: {api_version.value.decode()}")

    err_check(rsa.DEVICE_Search(byref(num_found), device_ids, device_serial, device_type))

    if num_found.value < 1:
        raise RuntimeError(
            "No RSA306B found. Checklist:\n"
            "  - Is SignalVu-PC fully closed (check Task Manager)?\n"
            "  - Is the RSA306B plugged in and enumerated in Device Manager?\n"
            "  - Try unplugging/replugging the USB cable."
        )

    print(f"Found device: {device_type.value.decode()}  S/N {device_serial.value.decode()}")
    err_check(rsa.DEVICE_Connect(device_ids[0]))
    err_check(rsa.CONFIG_Preset())


def config_spectrum():
    err_check(rsa.SPECTRUM_SetEnable(c_bool(True)))
    err_check(rsa.CONFIG_SetCenterFreq(c_double(CENTER_FREQ_HZ)))
    err_check(rsa.CONFIG_SetReferenceLevel(c_double(REF_LEVEL_DBM)))
    err_check(rsa.SPECTRUM_SetDefault())

    spec_set = Spectrum_Settings()
    err_check(rsa.SPECTRUM_GetSettings(byref(spec_set)))
    spec_set.span = SPAN_HZ
    spec_set.rbw = RBW_HZ
    spec_set.window = SpectrumWindows.SpectrumWindow_Kaiser
    spec_set.verticalUnit = SpectrumVerticalUnits.SpectrumVerticalUnit_dBm
    err_check(rsa.SPECTRUM_SetSettings(spec_set))
    err_check(rsa.SPECTRUM_GetSettings(byref(spec_set)))  # re-read actual values
    return spec_set


def frequency_array(spec_set):
    freqs = np.arange(
        spec_set.actualStartFreq,
        spec_set.actualStartFreq + spec_set.actualFreqStepSize * spec_set.traceLength,
        spec_set.actualFreqStepSize,
    )
    return freqs[: spec_set.traceLength]


def acquire_one_trace(spec_set, timeout_ms_total=2000, poll_ms=10):
    trace_array_type = c_float * spec_set.traceLength
    trace_data = trace_array_type()
    out_points = c_int(0)
    ready = c_bool(False)

    err_check(rsa.SPECTRUM_AcquireTrace())

    waited = 0
    while not ready.value and waited < timeout_ms_total:
        err_check(rsa.SPECTRUM_WaitForDataReady(c_int(poll_ms), byref(ready)))
        waited += poll_ms

    if not ready.value:
        raise TimeoutError("Timed out waiting for a spectrum trace from the RSA306B.")

    err_check(
        rsa.SPECTRUM_GetTrace(
            SpectrumTraces.SpectrumTrace1,
            spec_set.traceLength,
            byref(trace_data),
            byref(out_points),
        )
    )
    return np.array(trace_data[: out_points.value])


def channel_power_dbm(freq_hz, avg_lin_mw):
    mask = np.abs(freq_hz - CENTER_FREQ_HZ) <= (CHANNEL_BW_HZ / 2.0)
    if not np.any(mask):
        raise ValueError(
            "No trace points fall inside the channel bandwidth - "
            "increase SPAN_HZ or decrease RBW_HZ."
        )
    total_mw = np.sum(avg_lin_mw[mask])
    return 10.0 * np.log10(total_mw), int(np.count_nonzero(mask))


def main():
    search_connect()
    spec_set = config_spectrum()
    freq = frequency_array(spec_set)

    print(
        f"Center: {CENTER_FREQ_HZ / 1e6:.4f} MHz | "
        f"Span: {spec_set.span / 1e3:.2f} kHz | "
        f"RBW: {spec_set.actualRBW:.1f} Hz | "
        f"Points: {spec_set.traceLength} | "
        f"Ref level: {REF_LEVEL_DBM} dBm"
    )
    print(
        f"Integrating channel power over {CHANNEL_BW_HZ / 1e3:.2f} kHz, "
        f"averaging {SWEEPS_TO_AVERAGE} sweeps per reading.\n"
    )
    print("Note: with ref level set 40+ dB above your ~-83 dBm signal, you're leaving")
    print("a lot of headroom unused, which raises the effective displayed noise floor.")
    print("That's fine if -40 dBm matches what you use in SignalVu-PC for comparison,")
    print("but for best sensitivity on a weak signal you'd normally set ref level closer")
    print("to the expected peak (e.g. -60 to -70 dBm) if you can guarantee no overload.\n")

    gps = GPSReader(GPS_PORT, GPS_BAUD)
    gps.start()

    csv_file = open(CSV_PATH, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["Timestamp", "Lat", "Long", "Altitude", "Channel Power"])
    csv_file.flush()
    print(f"Logging to: {os.path.abspath(CSV_PATH)}\n")

    err_check(rsa.DEVICE_Run())
    try:
        while True:
            loop_start = time.time()

            acc_mw = np.zeros(spec_set.traceLength, dtype=np.float64)
            n_ok = 0
            for _ in range(SWEEPS_TO_AVERAGE):
                trace_dbm = acquire_one_trace(spec_set)
                if len(trace_dbm) != spec_set.traceLength:
                    continue
                acc_mw += 10.0 ** (trace_dbm / 10.0)  # dBm -> mW, then power-average
                n_ok += 1

            if n_ok == 0:
                print("No valid sweeps this cycle, skipping.")
                continue

            avg_lin_mw = acc_mw / n_ok
            cp_dbm, n_bins = channel_power_dbm(freq, avg_lin_mw)

            lat, lon, elev_m, fix_q, num_sats, fix_age_s = gps.get_fix()
            stale_flag = ""
            if fix_age_s is None:
                gps_str = "no GPS fix yet"
            else:
                stale_flag = " (STALE)" if fix_age_s > GPS_MAX_FIX_AGE_S else ""
                gps_str = f"{lat:.6f}, {lon:.6f}, {elev_m:.1f} m{stale_flag}"

            ts_csv = format_timestamp(datetime.now())
            ts_console = time.strftime("%H:%M:%S")
            print(
                f"[{ts_console}] Channel power: {cp_dbm:7.2f} dBm  "
                f"({n_bins} bins, {n_ok}/{SWEEPS_TO_AVERAGE} sweeps)  "
                f"GPS: {gps_str}"
            )

            csv_writer.writerow(
                [
                    ts_csv,
                    f"{lat:.6f}" if lat is not None else "",
                    f"{lon:.6f}" if lon is not None else "",
                    f"{elev_m:.1f}" if elev_m is not None else "",
                    f"{cp_dbm:.2f}",
                ]
            )
            csv_file.flush()  # flush every row - don't lose drive-test data on a crash/power loss

            elapsed = time.time() - loop_start
            sleep_time = UPDATE_INTERVAL_S - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        gps.stop()
        csv_file.close()
        rsa.DEVICE_Stop()
        rsa.DEVICE_Disconnect()
        print(f"Disconnected. Log saved to: {os.path.abspath(CSV_PATH)}")


if __name__ == "__main__":
    main()
