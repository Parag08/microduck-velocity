# MicroDuck velocity — training spec, driver and clips

A trained locomotion policy for the **Pollen Robotics MicroDuck** (14 Dynamixel XL330 servos) in
**Isaac Lab 3.0.0** on the Newton/Warp backend (no Isaac Sim), plus the script that drives it from the
keyboard and records 720p clips.

Task id: `IsaacContrib-Velocity-Flat-MicroDuck` — a contributed task that ships with Isaac Lab
(`source/isaaclab_tasks/isaaclab_tasks/contrib/microduck/`). Nothing in this repo changes the task; it
records and drives it.

(This work was done alongside ISAAC-TUTOR, a local Isaac Lab tutoring app. Its code lives outside this repo
and is not published; [`TUTOR.md`](TUTOR.md) is kept only as documentation of how it was set up.)

## Untrained vs trained

Untrained (`model_0.pt`), same command and camera — the duck topples, flails, resets:

![untrained MicroDuck policy falling over](media/duck_untrained.gif)

[Watch the 720p MP4](media/duck_untrained_720p.mp4) — 300 steps, 1280×720, 50 fps, 6 s.

Trained (`model_7500.pt`, 7,638 iterations of PPO at 1024 envs) — steady stepping on the same command:

![trained MicroDuck policy walking](media/duck_trained.gif)

[Watch the 720p MP4](media/duck_trained_720p.mp4) — 500 steps, 1280×720, 50 fps, 10 s.

Both clips: one env, `base_velocity` command `vx = 0.3 m/s`, random pushes disabled, camera tracking the
trunk. Measured over 250 steps on the same command:

- untrained — trunk tilt swings 0°→55° (mid-fall), speed spikes to 0.45 m/s then resets, `z` dips to 0.094 m
- trained — trunk tilt 2–3°, speed 0.08–0.15 m/s against the 0.3 m/s command, `z` steady at 0.115–0.121 m

That 0.08–0.15 m/s against a 0.3 m/s command is the run's own `error_vel_xy 0.214 m/s` showing up: the policy
walks, it does not track accurately, and it has not learned to stand still (see §11 of the spec).

## Files

- `microduck_training_spec.md` — every number of the training run: timing, BAM servo model, command ranges,
  the 61-dim actor / 76-dim critic observation contract, 15 reward terms, terminations, domain
  randomisation, the curriculum schedule (ends at iteration 2000), PPO budget, achieved metrics, and how to
  reproduce.
- `duck_drive.py` — interactive keyboard driver for a checkpoint (I/U forward-back, J/L turn, K stop), with
  `--auto` for a scripted smoke test.
- `record_duck_video.py` — headless 720p recorder. Builds the env, loads a checkpoint, steps it with a fixed
  velocity command, tracks the trunk with the camera, writes an mp4 through Isaac Lab's `VideoRecorderCfg`.
- `media/` — the four clips above.
- `TUTOR.md` — notes on the ISAAC-TUTOR app (documentation only; its code is not in this repo).

## Setup

From the `microduck-velocity` checkout, install the Isaac Lab 3.0.0 revision used for this run,
with the Newton backend and the video extra. The `v3.0.0` tag predates the MicroDuck task.

```bash
git clone --no-checkout https://github.com/isaac-sim/IsaacLab.git repo
GIT_LFS_SKIP_SMUDGE=1 git -C repo checkout --detach fa569a5501a36051ac855769f11f8c76f0ac0194
(cd repo && uv sync --locked --extra video)
```

The MicroDuck task downloads its assets at runtime, so this setup skips Isaac Lab's Git LFS files.
Start each example below from the `microduck-velocity` checkout. The scripts run from `repo/`
so `isaaclab` imports resolve.

## Train

```bash
cd repo
uv run --locked isaaclab train --rl_library rsl_rl --task IsaacContrib-Velocity-Flat-MicroDuck \
  --num_envs 1024 --logger tensorboard
# artifacts: logs/rsl_rl/microduck_velocity_flat/<timestamp>/
```

The PPO config asks for 50,000 iterations; the run behind these clips was stopped by hand at 7,638
(~41,400 steps/s, 0.60 s/iteration on an 8 GB RTX 3070 Laptop). Checkpoints land every 250 iterations.

## Runtime security updates

On the tested Isaac Lab revision (`fa569a5`), apply these compatible security updates from inside
your Isaac Lab checkout after setup:

```bash
uv sync --extra video \
  --upgrade-package 'certifi==2026.11.20' \
  --upgrade-package 'gitpython==3.2.1' \
  --upgrade-package 'hydra-core==1.4.0rc3' \
  --upgrade-package 'werkzeug==3.1.9'
```

This updates the local environment and its Isaac Lab lockfile. It is a partial update: the
fixed releases of FileLock, IDNA, Pillow, Requests, and setuptools conflict with this revision's
upstream dependency requirements. Recheck the update before using it on another Isaac Lab revision.

## Drive

```bash
cd repo
DISPLAY=:0 PYGLFW_LIBRARY_VARIANT=x11 uv run --locked python ../duck_drive.py \
  --checkpoint logs/rsl_rl/microduck_velocity_flat/2026-10-27_14-41-49/model_7500.pt \
  --num_envs 2 --log_every 20
```

Click the Newton viewer window first (it behaves like any desktop app). `PYGLFW_LIBRARY_VARIANT=x11` is
required on a Wayland desktop, otherwise newton_gl dies with `undefined symbol: glfwGetX11Window`.

## Record a clip

```bash
cd repo
uv run --locked python ../record_duck_video.py --checkpoint <model.pt> \
  --out ../media --name duck_trained --steps 500 --forward_speed 0.3
```

Headless: `--width/--height` (default 1280×720), `--fps` (default 50, matching the 50 Hz policy rate),
`--eye/--lookat/--focal_length` for the camera, `--no_follow` to keep it fixed. Frames come from a headless
`newton_gl` visualizer, so no window and no display are needed.

Both scripts check that `--checkpoint` points to an existing file before starting the simulator. Use a
standard RSL-RL `model_*.pt` from a trusted source, not an exported policy. Both scripts use PyTorch's
weights-only loader and restore only the actor state for inference. Run either with `--help` for the
full flag list (it includes Isaac Lab's launcher and rsl_rl flags).

## Next steps

Drawn from the achieved metrics in §11 of [`microduck_training_spec.md`](microduck_training_spec.md) and the
measurements above. None of these is done yet.

- **Better velocity tracking.** The run ends at `error_vel_xy` 0.214 m/s and `error_vel_yaw` 0.520 rad/s; on
  a 0.3 m/s command the trained duck moves at 0.08–0.15 m/s. The run was stopped at 7,638 of the configured
  50,000 iterations, so the first thing to try is simply training longer (resume from `model_7500.pt`), then
  look at the balance between `track_lin_vel`/`track_ang_vel` and the penalties that ramp up in the
  curriculum (`action_rate_l2` reaches −1.0).
- **Learning to stand still.** A zero command does not produce a still duck. The curriculum raises
  `rel_standing_envs` to 0.25 by iteration 2000; check how the standing envs score on `pose` and
  `track_lin_vel`, and measure drift under `vx = vy = wz = 0` (e.g. `duck_drive.py --auto`, whose last phase
  is a stop command).
- **ONNX export.** The run directory already holds `exported/policy.onnx` and `exported/policy.pt` (§12).
  What is missing is a check that the exported model reproduces the PyTorch policy on the 61-dim actor
  observation (§4) and a small standalone runner that does not need Isaac Lab.
- **Sim-to-real on hardware.** Run the exported policy on a physical MicroDuck: build the 61-number
  observation from the real IMU and servo encoders in the order of §4, apply actions as joint-position
  offsets per §5, at 50 Hz, and compare against the randomisation ranges in §8 (latency, encoder bias,
  friction, supply voltage). Expect `fell_over` (13.9% of episodes in sim) to be the first thing to fix.

## License

`duck_drive.py` and `record_duck_video.py` are BSD-3-Clause, matching Isaac Lab. The MicroDuck task,
robot asset and PPO config are Isaac Lab's own files and live upstream.
