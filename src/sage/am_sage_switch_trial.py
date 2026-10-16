from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.special import expit

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parents[2]
SUBJECT = "S1"
TEST_TRIAL = 1

FS = 128
WINDOW_S = 1.0 
TRAIN_STEP_S = 0.5
TEST_STEP_S = 0.25
SWITCH_LABEL_HALF_WIDTH_S = 0.5

EPOCHS = 10
BATCH_SIZE = 128
LR = 1e-3
MC_PASSES = 10

SWITCH_THRESHOLD = 0.60
REFRACTORY_S = 3.0

MAT_PATH = ROOT / "dataset" / "eeg" / SUBJECT / f"{SUBJECT}.mat"
CHECKPOINT = ROOT / "checkpoints" / "sage" / f"{SUBJECT}_am_sage_holdout_t{TEST_TRIAL:02d}.pt"
RESULT_PATH = ROOT / "results" / "sage" / f"{SUBJECT}_trial_{TEST_TRIAL:02d}_switches.png"

SWITCH_CODES = {"179": 1.0, "184": 0.0}


def scalar(x):
    x = np.asarray(x).squeeze()
    return x.item() if x.ndim == 0 else x


def load_subject(path):
    eeg = sio.loadmat(path, squeeze_me=False, struct_as_record=False)["EEG_new"][0, 0]
    data = eeg.data.astype(np.float32)
    events = eeg.event
    return data, events


def extract_events(events, n_samples, n_trials):
    out = {trial: [] for trial in range(1, n_trials + 1)}

    for row in events:
        code = str(scalar(row[0]))
        if code not in SWITCH_CODES:
            continue

        latency = float(scalar(row[1]))
        trial = int(scalar(row[4]))
        trial_start = (trial - 1) * n_samples + 1
        time_s = (latency - trial_start) / FS

        if 0 <= time_s <= n_samples / FS:
            out[trial].append((time_s, code))

    for trial in out:
        out[trial].sort(key=lambda x: x[0])

    return out


def preprocess(data):
    sos = butter(4, [0.5, 30.0], btype="bandpass", fs=FS, output="sos")
    data = sosfiltfilt(sos, data, axis=1).astype(np.float32)
    mean = data.mean(axis=1, keepdims=True)
    std = data.std(axis=1, keepdims=True) + 1e-6
    return (data - mean) / std


def attention_state(events, trial, time_s):
    trial_events = events[trial]

    if not trial_events:
        return 0.5

    state = 1.0 - SWITCH_CODES[trial_events[0][1]]

    for event_time, code in trial_events:
        if event_time > time_s:
            break
        state = SWITCH_CODES[code]

    return state


def build_training_index(events, n_samples, n_trials):
    window = int(WINDOW_S * FS)
    half = window // 2
    step = int(TRAIN_STEP_S * FS)

    index = []

    for trial in range(1, n_trials + 1):
        if trial == TEST_TRIAL:
            continue

        switch_times = np.array([t for t, _ in events[trial]], dtype=float)

        for center in range(half, n_samples - half, step):
            time_s = center / FS
            state = attention_state(events, trial, time_s)

            is_switch = float(
                switch_times.size > 0
                and np.min(np.abs(switch_times - time_s)) <= SWITCH_LABEL_HALF_WIDTH_S
            )

            index.append((trial - 1, center, state, is_switch))

    return index


class EEGWindowDataset(Dataset):
    def __init__(self, data, index):
        self.data = data
        self.index = index
        self.half = int(WINDOW_S * FS) // 2

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        trial, center, state, switch = self.index[i]
        x = self.data[:, center - self.half:center + self.half, trial]
        y = np.array([state, switch], dtype=np.float32)
        return torch.from_numpy(x[None]), torch.from_numpy(y)


class SageSwitchNet(nn.Module):
    def __init__(self, n_channels):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 8, (1, 33), padding=(0, 16), bias=False),
            nn.BatchNorm2d(8),

            nn.Conv2d(8, 16, (n_channels, 1), groups=8, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(0.35),

            nn.Conv2d(16, 16, (1, 17), padding=(0, 8), groups=16, bias=False),
            nn.Conv2d(16, 24, (1, 1), bias=False),
            nn.BatchNorm2d(24),
            nn.ELU(),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.35),
        )

        self.head = nn.Linear(24, 2)

    def forward(self, x):
        return self.head(self.encoder(x))


def train_model(model, data, index, device):
    loader = DataLoader(
        EEGWindowDataset(data, index),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    switch_count = sum(x[3] for x in index)
    non_switch_count = len(index) - switch_count
    pos_weight = non_switch_count / max(switch_count, 1)

    state_loss = nn.BCEWithLogitsLoss()
    switch_loss = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device)
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    for epoch in range(EPOCHS):
        model.train()
        total = 0.0

        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)

            loss = (
                state_loss(logits[:, 0], y[:, 0])
                + 0.7 * switch_loss(logits[:, 1], y[:, 1])
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total += loss.item() * len(x)

        print(f"Epoch {epoch + 1:02d}/{EPOCHS}  loss={total / len(index):.4f}")


def test_windows(data):
    window = int(WINDOW_S * FS)
    half = window // 2
    step = int(TEST_STEP_S * FS)

    centers = np.arange(half, data.shape[1] - half, step)

    x = np.stack(
        [
            data[:, center - half:center + half, TEST_TRIAL - 1]
            for center in centers
        ]
    )

    return torch.from_numpy(x[:, None]), centers / FS


def sage_outputs(model, x, device):
    state_samples = []
    switch_samples = []

    model.train()

    with torch.no_grad():
        for _ in range(MC_PASSES):
            outputs = []

            for start in range(0, len(x), BATCH_SIZE):
                outputs.append(model(x[start:start + BATCH_SIZE].to(device)).cpu())

            logits = torch.cat(outputs, dim=0)

            state_samples.append(torch.sigmoid(logits[:, 0]).numpy())
            switch_samples.append(torch.sigmoid(logits[:, 1]).numpy())

    state_samples = np.stack(state_samples)
    switch_samples = np.stack(switch_samples)

    q = state_samples.mean(axis=0)
    p_sw = switch_samples.mean(axis=0)
    u = np.clip(4.0 * state_samples.var(axis=0), 0.0, 1.0)

    alpha = np.log((q + 1e-5) / (1.0 - q + 1e-5))
    delta_alpha = np.r_[0.0, np.diff(alpha)]

    scale = np.median(np.abs(delta_alpha - np.median(delta_alpha))) + 1e-6
    delta_alpha = delta_alpha / (3.0 * scale)

    return alpha, p_sw, u, delta_alpha


def adaptive_markov(alpha, p_sw, u, delta_alpha):
    n = len(alpha)
    posterior = np.zeros((n, 4), dtype=float)

    q = expit(alpha)

    posterior[0] = np.array([
        q[0] * (1.0 - p_sw[0]),
        0.5 * p_sw[0],
        (1.0 - q[0]) * (1.0 - p_sw[0]),
        0.5 * p_sw[0],
    ])
    posterior[0] /= posterior[0].sum()

    for t in range(1, n):
        logit_p = np.log((p_sw[t] + 1e-4) / (1.0 - p_sw[t] + 1e-4))

        h = expit(
            -1.3
            + 0.8 * logit_p
            + 0.7 * abs(delta_alpha[t])
            - 1.5 * u[t]
        )

        direction_12 = expit(-delta_alpha[t] / 0.6)
        direction_21 = 1.0 - direction_12

        h12 = h * direction_12
        h21 = h * direction_21
        finish = 0.35

        transition = np.array([
            [1.0 - h12, h12, 0.0, 0.0],
            [0.0, 1.0 - finish, finish, 0.0],
            [0.0, 0.0, 1.0 - h21, h21],
            [finish, 0.0, 0.0, 1.0 - finish],
        ])

        prediction = posterior[t - 1] @ transition

        stable = 1.0 - p_sw[t]

        likelihood = np.array([
            q[t] * stable + 1e-4,
            p_sw[t] * direction_12 + 1e-4,
            (1.0 - q[t]) * stable + 1e-4,
            p_sw[t] * direction_21 + 1e-4,
        ])

        update = prediction * likelihood
        posterior[t] = update / update.sum()

    markov_switch = posterior[:, 1] + posterior[:, 3]

    alpha_star = np.log(
        (posterior[:, 0] + 0.5 * posterior[:, 1] + 1e-5)
        /
        (posterior[:, 2] + 0.5 * posterior[:, 3] + 1e-5)
    )

    return posterior, markov_switch, alpha_star


def detect_switches(times, probability):
    step_s = np.median(np.diff(times))
    distance = max(1, int(REFRACTORY_S / step_s))

    peaks, _ = find_peaks(
        probability,
        height=SWITCH_THRESHOLD,
        prominence=0.10,
        distance=distance,
    )

    return times[peaks]


def plot_result(times, alpha_star, p_raw, p_markov, true_times, detected_times):
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

    ax[0].plot(times, alpha_star, linewidth=1.8)
    ax[0].axhline(0.0, linewidth=1.0)
    ax[0].set_ylabel(r"$\alpha^*(t)$")
    ax[0].set_title(f"{SUBJECT} — Trial {TEST_TRIAL}: Adaptive Markov–SAGE")

    ax[1].plot(times, p_raw, linestyle="--", linewidth=1.3, label="Raw SAGE switch probability")
    ax[1].plot(times, p_markov, linewidth=2.0, label="Markov-corrected switch probability")
    ax[1].axhline(SWITCH_THRESHOLD, linestyle=":", linewidth=1.0, label="Detection threshold")

    for i, t in enumerate(true_times):
        ax[0].axvline(t, linestyle="--", linewidth=1.2, label="Ground-truth switch" if i == 0 else None)
        ax[1].axvline(t, linestyle="--", linewidth=1.2, label="Ground-truth switch" if i == 0 else None)

    for i, t in enumerate(detected_times):
        ax[0].axvline(t, linestyle="-.", linewidth=1.2, label="Detected switch" if i == 0 else None)
        ax[1].axvline(t, linestyle="-.", linewidth=1.2, label="Detected switch" if i == 0 else None)

    ax[1].set_ylim(0.0, 1.05)
    ax[1].set_xlabel("Time (s)")
    ax[1].set_ylabel("Switch probability")
    ax[0].legend(loc="upper right")
    ax[1].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(RESULT_PATH, dpi=200)
    plt.show()


def main():
    np.random.seed(7)
    torch.manual_seed(7)

    data, raw_events = load_subject(MAT_PATH)
    n_channels, n_samples, n_trials = data.shape

    events = extract_events(raw_events, n_samples, n_trials)
    data = preprocess(data)

    train_index = build_training_index(events, n_samples, n_trials)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SageSwitchNet(n_channels).to(device)

    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)

    if CHECKPOINT.exists():
        model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    else:
        train_model(model, data, train_index, device)
        torch.save(model.state_dict(), CHECKPOINT)

    x_test, times = test_windows(data)

    alpha, p_raw, u, delta_alpha = sage_outputs(model, x_test, device)
    _, p_markov, alpha_star = adaptive_markov(alpha, p_raw, u, delta_alpha)

    detected_times = detect_switches(times, p_markov)
    true_times = np.array([t for t, _ in events[TEST_TRIAL]])

    print("Ground truth :", np.round(true_times, 3))
    print("Detected     :", np.round(detected_times, 3))

    plot_result(
        times,
        alpha_star,
        p_raw,
        p_markov,
        true_times,
        detected_times,
    )


if __name__ == "__main__":
    main()
