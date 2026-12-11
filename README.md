# Chips lab testing, Team 5

PyVISA scripts for measuring the Team 5 buck converter chip. Scripts are
written on the laptop, pushed here, and run on the lab computer that is
connected to the instruments. Each run saves its data under `data/` so it can
be pushed back for analysis.

## Workflow on the lab computer

```
git pull
python scripts\bench_survey.py
git add data config
git commit -m "bench survey"
git push
```

Requires Python 3.8+, `pip install pyvisa numpy matplotlib`, and Keysight IO Libraries.

The chip (Kp, Ki, setpoint, OFF_EN, resets) is controlled by hand from the
PYNQ GUI on a separate laptop. These scripts only drive the instruments. When a
chip setting has to change, a script pauses, says exactly what to set in the
GUI, and continues when you press Enter.

## Scripts

| Script | What it does | Changes instrument settings? |
|---|---|---|
| `scripts/find_instruments.py` | Lists VISA addresses and their `*IDN?` replies | No |
| `scripts/check_instruments.py` | Checks the four known instruments answer | No |
| `scripts/bench_survey.py` | Identifies every instrument, reads its settings and readings (supply outputs, e-load, scope channels and WaveGen, DMM, any generator) and lists what the test plan still needs | No |
| `scripts/test1_digital_control.py` | Test 1 (with the power-up check): PI and DPWM transfer, switching frequency, dead time, integral ramps. Pauses for GUI settings | Yes: VDD, clocks, scope setup |
| `scripts/analyze_test1.py` | Figure 8 plots and summary numbers from a Test 1 run folder; zips the run. Runs automatically at the end of Test 1 | No |
| `scripts/test2_adc.py` | Test 2: SAR ADC transfer curve, linear range, gain/offset/INL at ADC_CLK 5 and 20 MHz, read through the duty with Kp 128 / setpoint 255; optional code density. One GUI setup, then automatic | Yes: VDD, clocks, ADC input on supply output 2, scope |
| `scripts/analyze_test2.py` | Figure 9 and the ADC numbers from a Test 2 run; zips the run. Runs automatically at the end of Test 2 | No |
| `scripts/test3_power_stage.py` | Test 3: power stage open loop. Duty ladder 10-90-20 % (one GUI setpoint per duty, no resets), e-load 0 to 500 mA at each: VOUT, efficiency, VSW plateaus, ripple | Yes: VDD, clocks, e-load, DMM, scope |
| `scripts/analyze_test3.py` | Figure 10 and the power-stage numbers (R_HS, R_LS, efficiency, ripple) from a Test 3 run; zips the run. Runs automatically at the end of Test 3 | No |
| `scripts/instruments.py` | Drivers for the supply, generator, scope, DMM and e-load, plus a simulator for `--dry-run` | - |
| `scripts/benchlib.py` | Shared helpers: safe queries, instrument roles, `config/bench.json`, chip constants | - |

`config/bench.json` maps each bench role to its VISA address. The survey fills
in missing roles; `--write-config` replaces addresses that changed.

## Safety rules for every test script

- Current limits are set before any output turns on.
- The e-load turns off first and the supply last, on normal exit and on errors.
- A run stops if the input current or VOUT leaves its limits.
- VDD is 1.4 V. Nothing driving the chip (supply outputs or clock levels) goes
  above VDD.
