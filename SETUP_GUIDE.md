# PrismVK (`vk-hybrid`) — Setup Guide & RTX 5070 Benchmarks

Optimized NVIDIA RTX (Ada / Blackwell) build of `victory` / `prismvk.exe` with DXR 1.1 Hardware Ray Tracing, Water Tiled Lighting, D3D12 Barrier Batching, VRAM Block Trimming, and Hybrid Vulkan 1.4 (`victory-vk`) support.

---

## 1. Verified Performance (NVIDIA GeForce RTX 5070 12 GB)

Tested on **Intel Core i5-13600KF** (14-core / 20-thread), **NVIDIA GeForce RTX 5070 12 GB** (16 GiB ReBAR enabled), **32 GB DDR4/DDR5 RAM**, Windows 11, **1440p DLSS Quality** (and verified at Native 4K DLSS OFF):

| Scene / Workload | Native FPS (No Frame Gen) | With DLSS Frame Gen (`F1` Menu) | Visuals & Stability |
|---|---|---|---|
| **Open World / Ocean / Coastline** | **38.4 – 41.4 FPS** (`24.1 – 26.0 ms/frame`) | **75 – 80+ FPS** | Zero crashes, zero flicker |
| **Moderate City Streets (~3,300 draws/frame)** | **21.7 FPS** (`44.4 ms` median, `0` frames >100 ms) | **40 – 44 FPS** | GPU 91–94% busy |
| **Dense Downtown Traffic (8,500–10,200 draws/frame)** | **15.1 – 18.4 FPS** (CPU-bound; identical at 720p, 1440p, and Native 4K) | **30 – 36 FPS** | Full DXR 1.1 reflections + water light |

### Key Verified Visual & Memory Improvements
- **Glass & Car Body Reflections**: Fixed by enabling DXR 1.1 Hardware Ray Tracing (`VICTORY_HW_RT=1`) on RTX RT cores.
- **Character Dress Lighting**: Fixed by real RTGI via `VICTORY_HW_RT=1` (replaces flat screen-space ambient fallback).
- **Pipe / Depth Water**: Fixed by enabling tiled water depth lighting (`VICTORY_WATER_LIGHT=1`).
- **Far-Distance Object Blinking**: Fixed by keeping `VICTORY_COMPUTE_FAST=0` (default OFF) and raising `VICTORY_TEXTURE_ROOM_PERCENT=92`.
- **VRAM Efficiency**: `VICTORY_SPARE_BLOCKS=2` reclaims ~1.0 GB of unused texture pool blocks (`1,670 MB → 676 MB`).

---

## 2. Prerequisites

- **OS**: Windows 11 (64-bit) with WDDM 3.1+ and **Resizable BAR (ReBAR)** enabled in BIOS.
- **GPU**: NVIDIA GeForce RTX 40 / 50 series (DXR 1.1 + Vulkan 1.4 drivers).
- **Toolchain (for building from source)**:
  - Rust (`rustup` / `cargo`, stable x86_64-pc-windows-msvc)
  - Visual Studio Build Tools / MSVC `14.44+` x64
  - Windows 11 SDK (`10.0.22621.0` or newer)

---

## 3. Building from Source (PowerShell)

```powershell
# Example using E:\ toolchain paths (adjust if installed on C:\)
$env:RUSTUP_HOME = "E:\rustup"
$env:CARGO_HOME = "E:\cargo"
$env:CARGO_TARGET_DIR = "E:\victory-target"

# Build release binary
cargo build --release -p victory

# Stage the binary (do not overwrite a running prismvk.exe)
New-Item -ItemType Directory -Force -Path "E:\victory-builds" | Out-Null
Copy-Item "E:\victory-target\release\victory.exe" "E:\victory-builds\prismvk.exe" -Force
```

---

## 4. Installation & First Launch

1. Copy `prismvk.exe` into your game directory beside `game_scarlett_master.exe`:
   ```powershell
   Copy-Item "E:\victory-builds\prismvk.exe" "C:\Games\GTA.6.Recomp-InsaneRamZes\Game\prismvk.exe" -Force
   ```
2. Launch from PowerShell (or double-click `prismvk.exe`):
   ```powershell
   cd C:\Games\GTA.6.Recomp-InsaneRamZes\Game
   .\prismvk.exe
   ```
3. On first start:
   - Accept the prompt to download **NVIDIA DLSS / Streamline SDK** files (stored under `%LOCALAPPDATA%\victory`).
   - With `VICTORY_HW_RT=1` enabled by default, `prismvk.exe` automatically **preloads shaders before the game UI starts** on the first run of a new build (you can also trigger it manually anytime with `.\prismvk.exe --preload`).
4. Press **`F1`** in-game to configure:
   - **Resolution**: `1440` (or `2160` native 4K)
   - **DLSS**: `quality` (or `off` for native)
   - **Frame Generation**: `dlss` (recommended for 30–44 FPS in dense traffic, 75+ FPS in open areas)
   - **Hardware Ray Tracing**: `ON` (`VICTORY_HW_RT=1`)
   - **Water Light**: `ON` (`VICTORY_WATER_LIGHT=1`)

---

## 5. Built-In Default Settings (`apps/victory/src/play.rs`)

All verified visual and CPU tuning defaults are baked into `prismvk.exe` automatically:

| Variable | Default | Purpose |
|---|---|---|
| `VICTORY_HW_RT` | `1` | DXR 1.1 Hardware Ray Tracing (glass/car reflections + RTGI dress lighting) |
| `VICTORY_WATER_LIGHT` | `1` | Water tiled depth-lighting pass (fixes dark/broken pipe & ocean water) |
| `VICTORY_COMPUTE_FAST` | `0` | Disabled by default to prevent distant LOD/culling object blinking |
| `VICTORY_TEXTURE_ROOM_PERCENT` | `92` | Prevents distant texture uploads from stalling on the room line |
| `VICTORY_SPARE_BLOCKS` | `2` | Releases ~1.0 GB of idle texture pool blocks back to Windows |
| `VICTORY_LIST_PRIORITY` | `-1` | Keeps primary CPU cores free for the submitting thread (worker counts auto-scale to any CPU) |
| `VICTORY_PASSES_HOT` | `1` | Avoids spin-starving the submitting thread on any CPU |
| `VICTORY_QUEUE_BATCH_MAX` | `512` | Batches bindless texture-queue writes to cut multi-thread lock contention |
| `VICTORY_NARROW_BARRIERS` | `1` | Scoped barriers + D3D12 `ensure_state` barrier batcher |
| `VICTORY_GPU_DETILE` | `1` | Offloads 4KB_S / 64KB_D texture detiling to GPU compute |
| `VICTORY_TEXSPK_PASS_MS` | `20` | Keeps bindless texture streaming backlog at 0 frames behind |

### Optional Environment Overrides
You can override any setting temporarily in PowerShell without rebuilding, e.g. to disable Hardware RT for maximum VRAM headroom:
```powershell
$env:VICTORY_HW_RT="0"
.\prismvk.exe
```

---

## 6. Logs & Troubleshooting

- **Logs**: `%LOCALAPPDATA%\victory\logs\victory-nvidia-play-*.log`
- **Saved F1 Menu Settings**: `%LOCALAPPDATA%\victory\victory-settings.txt`
- **D3D12 Debug Validation** (for developers): `$env:VICTORY_D3D12_DEBUG="1"` (requires `d3d12SDKLayers.dll`).
