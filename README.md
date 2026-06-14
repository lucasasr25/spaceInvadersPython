# Space Invaders Python

Simple Python project that runs Atari 2600 Space Invaders through Gymnasium and
ALE.

## Setup

Install the dependencies:

```bash
python3 -m pip install -r requirements.txt
```

## Run

Save a rendered frame to `space_invaders_1978_frame.ppm`:

```bash
python3 run_space_invaders.py
```

Open the game in a visible window:

```bash
python3 run_space_invaders.py --human
```

## Options

```bash
python3 run_space_invaders.py --steps 1000 --seed 1978
python3 run_space_invaders.py --human --delay 0.016
```

## Note

The current script uses random actions:

```python
action = env.action_space.sample()
```

So the ship moves by itself randomly. This is not a trained reinforcement
learning model yet.
