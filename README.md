# APEX / RL — Racing Intelligence Studio

An early-stage local desktop racing simulator with real PPO reinforcement learning, continuous steering/throttle, 8–256 configurable ghost cars, four closed circuits, live policy training and reward telemetry, checkpoint transfer and keyboard racing against a trained champion.

## Windows quick start

Install Git and a current NVIDIA driver. In PowerShell:

    git clone https://github.com/AmirHossein-84/Racing-Track-RL-game.git
    cd Racing-Track-RL-game
    .\start.bat

The launcher detects Python 3.11–3.13 (64-bit), installs Python 3.12 via winget if needed, creates a virtual environment and installs dependencies. On NVIDIA systems it attempts the CUDA 12.6 wheel, otherwise CPU. You can explicitly use `start.bat -Cpu` or `start.bat -Cuda`. If winget is unavailable install Python 3.12 from https://www.python.org/downloads/windows/.

For CUDA use the official PyTorch installation selector at https://pytorch.org/get-started/locally/ to install a CUDA wheel compatible with your driver in the virtual environment before installing requirements. Verify:

    .venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"

CPU works without CUDA. Benchmark both: small PPO networks and NumPy physics may perform better on CPU. RTX 3060 6 GB performance has not yet been measured.

## Workflow

Select a circuit, agent count, compute device, rate and optional source checkpoint. Start training. Each agent collects separate experience for one shared policy. Pause/resume or stop/save. Champion checkpoints are selected through deterministic independent evaluation (not training reward). Latest checkpoints restore weights and same-map optimizer state, but not exact environment/RNG state; the step counter is restored; reward history and episode/update counters reset per session. Choose any saved policy as initialization for a different map. Saved checkpoints appear after stopping. Race Champion loads that circuit's champion; Practice works without a checkpoint. Use WASD or arrows, R to restart. Orange is the player, blue/mint is the AI. Cars are ghosts and cannot block each other. Race target: three laps.

## Architecture

- racing/sim.py: NumPy batched car dynamics, closed spline tracks, projection, lookahead observations, rewards and termination.
- racing/ppo.py: PyTorch actor-critic, Gaussian sampled latent actions clipped by environment, GAE, PPO clipping, evaluation and atomic checkpoints.
- racing/app.py: Pygame desktop studio, separate training thread, rendering and race controls.
- tests/: geometry, physics, PPO update, GAE and checkpoint tests.
- .github/workflows/ci.yml: CPU tests and headless GUI smoke check.

This is a prototype, not a certified superhuman racer. Track geometry uses centerline distances and a simplified vehicle model. Training convergence, cross-map generalization, real GPU throughput and Windows interactive rendering require empirical validation. Evaluation currently uses four fixed seeded starts. The learning view shows genuine training cars; guides indicate actual policy lookahead targets rather than lidar. No pretrained models are included.

Run tests with python -m pytest -q.

## Verify real learning

    .venv\Scripts\python.exe -m racing.benchmark --map oval --updates 20 --agents 64 --device cpu

The benchmark starts with an untrained policy, trains with PPO, then evaluates the selected champion on a separate seed. It reports both scores, steps and elapsed time in `benchmark-result.json`. Add `--root checkpoints` to retain the checkpoints (otherwise they are temporary). Try the same configuration with `--device cuda` to compare throughput. A higher score does not necessarily mean a completed lap: with four evaluation cars, a score above 10 means all four completed a lap. The score includes a small lap-time penalty. Training is stochastic and no fixed number of updates guarantees mastery.

## Spawn curriculum

Grid starts every episode at the start line. Mixed starts the initial group at the line, then distributes half of subsequent respawns randomly around the circuit so the policy can encounter difficult turns sooner. Evaluation and player races always start at the line. The UI defaults to Mixed for Coastal Sprint and Apex Circuit; the setting is selectable before starting. The benchmark additionally reports an independent three-lap race score.
