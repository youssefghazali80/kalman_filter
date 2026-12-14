# Kalman Filter and State Estimation

Python implementations of three state-estimation methods for tracking a moving object from noisy position observations. Developed as a robotics exercise on probabilistic state estimation.

## Methods

| Method | Implementation | Purpose |
| --- | --- | --- |
| Linear Kalman filter (KF) | `kalman_filter` | Estimates position, velocity and acceleration using a six-dimensional state and noisy 2D observations. |
| Fixed-lag Kalman filter | `fixed_lag_kalman_filter` | Uses a five-step lag and an augmented state to refine earlier estimates using later measurements. |
| Extended Kalman filter (EKF) | `extended_kalman_filter` | Estimates a nonlinear four-dimensional motion state (position, heading and speed) on simulated observations. |

The linear filter skips measurement correction when an observation contains NaN values and uses the predicted state instead. The EKF experiment compares two measurement-noise settings. The script displays the estimated trajectories alongside observations; it does not report a quantitative benchmark.

## Repository layout

| Path | Description |
| --- | --- |
| [solution.py](solution.py) | Prediction and correction functions, KF, fixed-lag filter, EKF and experiment entry point. |
| [data/data/observations.npy](data/data/observations.npy) | Bundled NumPy array of position observations for the linear-filter experiments. |
| [Sheet07.pdf](Sheet07.pdf) | Original exercise specification. |
| [tests/](tests/) | Small numerical and dataset-path regression checks. |

## Getting started

Use Python 3, ideally a recent version such as 3.11 or 3.12. Clone the repository, create a virtual environment and install the dependencies:

~~~bash
git clone https://github.com/youssefghazali80/kalman_filter.git
cd kalman_filter
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell (instead of source):
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

Run the experiments:

~~~bash
python solution.py
~~~

Matplotlib opens the figures in sequence; close each window to continue. The observation path is resolved from the script's location, so the script may also be invoked from another working directory.

Run the included checks:

~~~bash
python -m unittest discover -s tests -v
~~~

## Limitations

This is an educational implementation rather than a production-grade estimator. The fixed-lag implementation assumes a sufficiently long observation sequence, and the synthetic EKF experiment uses random noise without a fixed seed. Runtime and numerical accuracy should be measured before comparing methods or using them in a deployed system.
