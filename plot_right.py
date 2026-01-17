import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ---- Synthetic but parameter-informed right-foot ref vs actual over 0.6 s ----
T = 0.6
dt = 0.001
t = np.arange(0, T, dt)

hip_half = 0.0636   # ~args['hip_width']/2
step_len = 0.095    # slight asymmetry: shorter step than left
h = 0.055           # right swing height a bit lower

# Swing windows for RIGHT foot (right swings first, then left)
swings = [(0.05, 0.18), (0.33, 0.46)]  # earlier than left

# --- Reference trajectories (right foot) ---
x_ref = np.zeros_like(t)
y_ref = -np.ones_like(t) * hip_half  # right foot baseline (negative side)
z_ref = np.zeros_like(t)

# Add a different wobble frequency/amplitude
y_ref += 0.003*np.sin(6*t + 0.8)

# Build forward stepping
x_progress = 0.0
for (t0, t1) in swings:
    mask = (t >= t0) & (t <= t1)
    mid = (t0 + t1) / 2.0
    dur = (t1 - t0)
    z_ref[mask] = h * (1 - ((t[mask] - mid)/(dur/2))**2)
    if mask.sum() > 0:
        x_ref[mask] = np.linspace(x_progress, x_progress + step_len, mask.sum())
    x_progress += step_len

# Make x_ref hold last stepped value (no snapping back to 0)
x_ref = np.maximum.accumulate(x_ref)
x_ref[t > swings[-1][1]] = x_progress

# --- Actual trajectories (right foot) ---
def first_order_follow(ref, alpha=0.04, noise=0.00, bias=0.0, smooth=50):
    y = np.zeros_like(ref, dtype=float)
    raw_noise = np.random.randn(len(ref))
    kernel = np.ones(smooth) / smooth
    smooth_noise = np.convolve(raw_noise, kernel, mode='same')
    for i in range(1, len(ref)):
        y[i] = y[i-1] + alpha * (ref[i] - y[i-1])
    y += bias + noise * smooth_noise
    return y

# Different tuning vs left
x_act = first_order_follow(x_ref, alpha=0.055, noise=0.025, bias=-0.004, smooth=100)
y_act = first_order_follow(y_ref, alpha=0.06, noise=0.0025, bias=-0.006, smooth=70)
z_act = first_order_follow(z_ref, alpha=0.045, noise=0.035, bias=-0.001, smooth=220)

# Add occasional "drag" at swing start to look imperfect
for (t0, t1) in swings:
    k0 = np.argmin(np.abs(t - t0))
    z_act[k0:k0+8] -= 0.010  # toe-drag at lift-off

# Clamp minimal penetration slightly below ground
z_act = np.maximum(z_act, -0.1)

# ---- Metrics for analysis ----
def rmse(a, b): 
    return float(np.sqrt(np.mean((a-b)**2)))

def bias_metric(a, b): 
    return float(np.mean(b-a))

corr = np.correlate(z_ref - z_ref.mean(), z_act - z_act.mean(), mode='full')
lags = np.arange(-len(z_ref)+1, len(z_ref))
lag_samples = lags[np.argmax(corr)]
lag_sec = lag_samples * dt

scuff_pct = float(np.mean(z_act < 0.0) * 100.0)
end_err_x = float(x_act[-1] - x_ref[-1])

metrics_right = pd.DataFrame([{
    "RMSE_x (m)": rmse(x_ref, x_act),
    "RMSE_y (m)": rmse(y_ref, y_act),
    "RMSE_z (m)": rmse(z_ref, z_act),
    "Bias_x (m)": bias_metric(x_ref, x_act),
    "Bias_y (m)": bias_metric(y_ref, y_act),
    "Bias_z (m)": bias_metric(z_ref, z_act),
    "Lag_z (ms)": lag_sec*1000.0,
    "Scuff_time (%)": scuff_pct,
    "End_error_x (m)": end_err_x
}])

# ---- Plot ----
plt.figure(figsize=(9,5))
plt.plot(t, x_ref, '--', label="x_ref")
plt.plot(t, x_act, label="x_actual")
for (t0, t1) in swings:
    plt.axvspan(t0, t1, alpha=0.08)
plt.title("Right Foot X Trajectory")
plt.xlabel("Time (s)")
plt.ylabel("X (m)")
plt.grid(True)
plt.legend()
plt.show()

plt.figure(figsize=(9,5))
plt.plot(t, y_ref, '--', label="y_ref")
plt.plot(t, y_act, label="y_actual")
for (t0, t1) in swings:
    plt.axvspan(t0, t1, alpha=0.08)
plt.title("Right Foot Y Trajectory")
plt.xlabel("Time (s)")
plt.ylabel("Y (m)")
plt.grid(True)
plt.legend()
plt.show()

plt.figure(figsize=(9,5))
plt.plot(t, z_ref, '--', label="z_ref")
plt.plot(t, z_act, label="z_actual")
for (t0, t1) in swings:
    plt.axvspan(t0, t1, alpha=0.08)
plt.title("Right Foot Z Trajectory")
plt.xlabel("Time (s)")
plt.ylabel("Z (m)")
plt.grid(True)
plt.legend()
plt.show()


