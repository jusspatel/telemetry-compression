# Standalone Zero-Allocation C99 Codec (`v2 GR-Delta1`)

Self-contained, byte-for-byte wire-compatible C99 port of [`src/sim_v2_codec.py`](../src/sim_v2_codec.py).

- **Zero heap allocations** (no `malloc` / `free`)
- **Zero external libraries** (`stdint.h`, `stddef.h`, `string.h`, `math.h` only)
- **Zero LUT RAM** (direct `DCT-II` via `cos()`, binary-search `rANS` decode over `cum[]`)
- **Flash tables:** `sim_v2_model.h` (`const`, ~1.6 KB of `uint16` table data) or runtime `1.7 KB` `.bin` model

## Build CLI (`tv2.exe`)

```cmd
gcc -O2 -Wall -Wextra -Werror -std=c99 c_codec/tv2_cli.c c_codec/sim_v2_codec.c -lm -o tv2.exe
```

## Compress & decompress any CSV

Uses the built-in `TV2_DEFAULT_MODEL` (`L=128, K=14, q=20, ±10 RPM`):

```cmd
tv2.exe compress data\zandvoort_100hz.csv out.tv2
tv2.exe decompress out.tv2 restored.csv
```

Auto-detects columns by header name (`speed_kmh`/`Speed`, `rpms`/`RPM`, `throttle`/`Throttle`, `brake`/`Brake`, `gear`/`nGear`). Pass `--throttle-scale 100` or `1` to override.

## Adjustable CLI flags

```cmd
tv2.exe compress data\spa_100hz.csv out.tv2 --q-step 80 --k-speed 14 --seq-len 128 --pedal-bits 5
tv2.exe decompress out.tv2 restored.csv
```

Supported flags: `--model`, `--seq-len` (`2..256`), `--k-speed` (`1..64`), `--q-step` (`1..255`), `--pedal-bits`, `--throttle-bits`, `--brake-bits`, `--mode` (`gr_d1|d1`), `--throttle-scale` (`100|1`). Note: `decompress` reads packet settings from each packet header automatically (just pass the same `--model` if you used one).

## Switch to a new car or `q_step` (no recompilation)

```cmd
py c_codec/export_model_bin.py new_car.csv new_car.bin --q-step 80 --k-speed 14
tv2.exe compress new_car.csv out.tv2 --model new_car.bin
tv2.exe decompress out.tv2 restored.csv --model new_car.bin
```

## Cross-language parity test

```cmd
py c_codec/export_model_header.py
gcc -O2 -Wall -Wextra -Werror -std=c99 c_codec/test_sim_v2.c c_codec/sim_v2_codec.c -lm -o test_sim_v2.exe
test_sim_v2.exe
```

For microcontrollers (ESP32, RP2040, STM32 / ARM Cortex-M): drop `sim_v2_codec.h`, `sim_v2_codec.c`, and `sim_v2_model.h` directly into your firmware project.
