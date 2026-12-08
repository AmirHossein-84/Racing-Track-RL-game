# APEX / RL — Grand Circuit Studio (V0.3)

A local browser-based 2D racing intelligence laboratory. Real PyTorch PPO training, rendered with native HTML/CSS and Canvas 2D. No Node, external server, CDN, or Pygame is required for the new UI.

## Windows
From your existing repository folder:

    git pull --ff-only
    .\start.bat -Cpu

The launcher scans installed Python 3.11–3.14 x64, checks NumPy and PyTorch, reuses compatible packages in a project venv, and opens your browser automatically. Use -ListPython to inspect, -Cuda to request working CUDA PyTorch, or -NoInstall to avoid dependency downloads. Close the terminal with Ctrl+C to stop the server safely. The local URL is printed in the terminal if the browser does not open automatically.

## Training
Choose a circuit and agent count (8–256), select CPU/CUDA, seed, spawn strategy and learning rate. Start at 1x or 0.5x for live observation; change simulation rate at any time up to MAX. Overview fits the entire track; Follow tracks the leader/player; scroll to zoom, drag to pan. Stop & save preserves the latest and best policy. Reset clears the session, not models. Practice works without a champion. Race champion uses WASD / arrow keys, R to restart.

Grand circuits are 2.65 times as long as the original centerline, road half-width 1.3x, max speed 190 vs 270 world units/sec, acceleration 105 vs 185. Physics is still a simplified top-down model; no vehicle-to-vehicle collision. Cars share one learning policy with independent experience. New observation lookahead and longer episode/evaluation timeouts accommodate the grand layout.

New champions live in checkpoints_v3. Existing checkpoints are preserved in checkpoints and appear as legacy initialization sources, not certified grand-circuit champions. Transfer from a saved policy starts new evaluation and optimizer when crossing layouts.

## Benchmark
    .\start.bat -Cpu -Benchmark -Agents 64 -Updates 80
    .\start.bat -Cuda -Benchmark -Agents 64 -Updates 80

Compare benchmark-cpu.json and benchmark-cuda.json. CPU remains a sensible default for this small MLP and CPU physics. No RTX 3060 measurements are claimed. For the original Pygame version use -Legacy (optional pygame-ce). For full tests use -Test.

## Development
Install requirements.txt for full legacy + new UI tests, or install numpy and torch only for web runtime.
    python -m racing.web --no-browser --port 8765
    python -m racing.web --smoke
    python -m pytest -q

The browser acceptance workflow uses real Chromium and saves screenshots. The server binds to loopback only, validates host and requires a per-session command token. Do not expose it publicly. The new grand layout needs independent learning validation; old benchmark results do not prove mastery on the new geometry.
