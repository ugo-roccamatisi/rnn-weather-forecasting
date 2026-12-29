"""How far ahead can a small recurrent network forecast the weather at Orly? (article: report/article_orly.pdf)

Every model reads 45 h of measurements (15 steps of 3 h) and forecasts the next 45 h.
References     persistence, last day repeated, climatology (date and hour), linear regression
Networks       GRU trained one step ahead, then continued in three ways (longer, on its own predictions
               with or without the gradient through them), and a GRU that outputs the 45 h at once
Correction     the amplitude of the departures from climatology is rescaled at each horizon,
               fitted on one half of the test set and applied to the other
"+ calendar"   the model also receives the hour and the day of the year

  python orly_forecast_study.py --runs 5
"""
import argparse
import copy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

CTX, GEN, BATCH = 15, 15, 100
TEMP, PRES, HUM = 4, 0, 6


# ---------------------------------------------------------------- data
def windows(data, dates, stride):
    """Windows of 30 consecutive steps without any measurement gap."""
    hours = np.diff(dates.values.astype("datetime64[s]").astype(np.int64)) / 3600
    n = CTX + GEN
    bad = np.convolve((hours != 3).astype(int), np.ones(n - 1, dtype=int), mode="valid") > 0
    start = np.arange(0, len(data) - n + 1, stride)
    start = start[~bad[start]]
    return data[start[:, None] + np.arange(n)], start


def calendar(dates):
    h = 2 * np.pi * dates.hour.values / 24
    d = 2 * np.pi * (dates.dayofyear.values - 1 + dates.hour.values / 24) / 365.25
    return np.stack([np.sin(h), np.cos(h), np.sin(d), np.cos(d)], 1).astype(np.float32)


def harmonics(cal):
    """Two harmonics of the day times two harmonics of the year (25 terms)."""
    def basis(s, c):
        return np.stack([np.ones_like(s), s, c, 2 * s * c, c * c - s * s], -1)
    a, b = basis(cal[..., 0], cal[..., 1]), basis(cal[..., 2], cal[..., 3])
    return (a[..., :, None] * b[..., None, :]).reshape(*cal.shape[:-1], 25)


def load(folder="."):
    raw = {k: np.load(f"{folder}/weather_{k}.npy", allow_pickle=True) for k in ("train", "test")}
    x = {k: v[:, 1:].astype(np.float32) for k, v in raw.items()}
    dates = {k: pd.to_datetime(v[:, 0], utc=True) for k, v in raw.items()}
    mean, std = x["train"].mean(0), x["train"].std(0)
    z = {k: (v - mean) / std for k, v in x.items()}
    cut = int(0.9 * len(z["train"]))                        # last 10 %: validation
    parts = {"train": (z["train"][:cut], dates["train"][:cut]), "valid": (z["train"][cut:], dates["train"][cut:]),
             "test": (z["test"], dates["test"])}
    out = {"mean": mean, "std": std}
    for name, (values, d) in parts.items():
        w, start = windows(values, d, 1)
        c, _ = windows(calendar(d), d, 1)
        out[name] = dict(x=torch.tensor(w), cal=torch.tensor(c), start=start, z=values, zcal=calendar(d), dates=d)
    return out


# ---------------------------------------------------------------- references
def references(data):
    te, tr, va = data["test"], data["train"], data["valid"]
    x = te["x"].numpy()
    ctx, shape = x[:, :CTX], (len(x), GEN, 7)
    res = {"persistence": np.broadcast_to(ctx[:, -1:], shape),
           "last day repeated": np.stack([ctx[:, CTX - 8 + h % 8] for h in range(GEN)], 1)}
    coef = np.linalg.lstsq(harmonics(tr["zcal"]), tr["z"], rcond=None)[0]
    res["climatology"] = harmonics(te["cal"].numpy()[:, CTX:]) @ coef

    def design(part, with_cal):
        w = part["x"].numpy()[:, :CTX].reshape(len(part["x"]), -1)
        extra = harmonics(part["cal"].numpy()[:, CTX - 1]) if with_cal else np.ones((len(w), 1))
        return np.concatenate([w, extra], 1).astype(np.float64)

    for with_cal in (False, True):
        a, b = design(tr, with_cal), tr["x"].numpy()[:, CTX:].reshape(len(tr["x"]), -1)
        av, bv = design(va, with_cal), va["x"].numpy()[:, CTX:].reshape(len(va["x"]), -1)
        fits = [np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ b) for lam in (1, 10, 100, 1000, 10000)]
        best = min(fits, key=lambda w: ((av @ w - bv) ** 2).mean())
        res["linear" + (" + calendar" if with_cal else "")] = (design(te, with_cal) @ best).reshape(shape)
    # one-step linear regression, applied 15 times in a row
    w = tr["x"].numpy()
    a = np.concatenate([w[:, :CTX].reshape(len(w), -1), np.ones((len(w), 1))], 1).astype(np.float64)
    coef = np.linalg.solve(a.T @ a + 10 * np.eye(a.shape[1]), a.T @ w[:, CTX])
    past, steps = ctx.copy(), []
    for _ in range(GEN):
        steps.append(np.concatenate([past.reshape(len(past), -1), np.ones((len(past), 1))], 1) @ coef)
        past = np.concatenate([past[:, 1:], steps[-1][:, None].astype(np.float32)], 1)
    res["linear, one step repeated"] = np.stack(steps, 1)
    return {k: v.astype(np.float32) for k, v in res.items()}


def corrected(pred, clim, data):
    """Rescales the departures from climatology (one gain and one offset per horizon and variable)."""
    y, block = data["test"]["x"].numpy()[:, CTX:], data["test"]["start"] // 120      # blocks of 15 days
    middle = np.median(np.unique(block))
    second, gap = block >= middle, np.abs(block - middle) < 1
    out = pred.copy()
    for fit_on, apply_to in ((second, ~second), (~second, second)):
        fit_on = fit_on & ~gap
        a, b = pred[fit_on] - clim[fit_on], y[fit_on] - clim[fit_on]
        gain = ((a - a.mean(0)) * (b - b.mean(0))).mean(0) / a.var(0)
        out[apply_to] = clim[apply_to] + b.mean(0) + gain * (pred[apply_to] - clim[apply_to] - a.mean(0))
    return out


# ---------------------------------------------------------------- networks
class GRU(nn.Module):
    """Predicts the next measurement. With a calendar, it also reads the date and hour of that measurement."""
    def __init__(self, cal, hidden=50, layers=2, dropout=0.1):
        super().__init__()
        self.cal = cal
        self.gru = nn.GRU(7 + 4 * cal, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.out = nn.Linear(hidden, 7)

    def step(self, x, cal_next, h=None):
        y, h = self.gru(torch.cat([x, cal_next], -1) if self.cal else x, h)
        return self.out(y), h

    def rollout(self, x, cal, p_own, detach=False):
        """Reads 15 true steps, then its own prediction with probability p_own (otherwise the true value)."""
        n = cal.shape[1] - 1
        pred, h = self.step(x[:, :CTX], cal[:, 1:CTX + 1])
        preds, last = [pred], pred[:, -1:]
        for t in range(CTX, n):
            own = last.detach() if detach else last
            if p_own < 1:
                own = torch.where(torch.rand(len(x), 1, 1) < p_own, own, x[:, t:t + 1])
            last, h = self.step(own, cal[:, t + 1:t + 2], h)
            preds.append(last)
        return torch.cat(preds, 1)

    @torch.no_grad()
    def forecast(self, x, cal):
        self.eval()
        return self.rollout(x, cal, 1.0)[:, CTX - 1:]


class DirectGRU(nn.Module):
    """Same recurrent network, but the 15 future steps come out at once."""
    def __init__(self, cal, hidden=50, layers=2, dropout=0.1):
        super().__init__()
        self.cal = cal
        self.gru = nn.GRU(7 + 4 * cal, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.out = nn.Linear(hidden, 7 * GEN)

    def forward(self, x, cal):
        c = cal[:, 1:CTX + 1]
        y, _ = self.gru(torch.cat([x[:, :CTX], c], -1) if self.cal else x[:, :CTX])
        return self.out(y[:, -1]).view(-1, GEN, 7)

    @torch.no_grad()
    def forecast(self, x, cal):
        self.eval()
        return self(x, cal)


def score(model, part):
    """Mean squared error of the 45 h forecast (normalized data)."""
    return F.mse_loss(model.forecast(part["x"], part["cal"]), part["x"][:, CTX:]).item()


def fit(model, loss_fn, x, cal, valid_fn, epochs, lr):
    """Adam, keeps the weights of the best validation epoch."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, state = valid_fn(model), copy.deepcopy(model.state_dict())
    for ep in range(epochs):
        model.train()
        order = torch.randperm(len(x))
        for i in range(0, len(x), BATCH):
            b = order[i:i + BATCH]
            loss = loss_fn(model, x[b], cal[b], ep)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        v = valid_fn(model)
        if v < best:
            best, state = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model


def one_step_loss(m, x, cal, ep=0):
    return F.mse_loss(m.step(x[:, :-1], cal[:, 1:])[0], x[:, 1:])


def train_all(data, seed, cal):
    tr, va, te = data["train"], data["valid"], data["test"]
    short = lambda p: (torch.cat([p["x"][:, :16], p["x"][-14:, 14:]]), torch.cat([p["cal"][:, :16], p["cal"][-14:, 14:]]))
    xs, cs = short(tr)                                      # 16-step windows for the one-step model
    xl, cl = tr["x"][::2], tr["cal"][::2]                   # 30-step windows

    @torch.no_grad()
    def one_step_valid(m):
        m.eval()
        return one_step_loss(m, va["x"][:, :16], va["cal"][:, :16]).item()

    free_valid = lambda m: score(m, va)
    ramp = lambda ep: min(1.0, ep / 12)
    out = {}
    torch.manual_seed(seed)
    base = fit(GRU(cal), one_step_loss, xs, cs, one_step_valid, 30, 1e-3)
    out["GRU, one step"] = base
    follow = {
        "GRU, one step, longer": one_step_loss,
        "GRU, own predictions": lambda m, x, c, ep: F.mse_loss(m.rollout(x, c, ramp(ep)), x[:, 1:]),
        "GRU, own predictions, no gradient": lambda m, x, c, ep: F.mse_loss(m.rollout(x, c, ramp(ep), True), x[:, 1:]),
    }
    for name, loss in follow.items():
        torch.manual_seed(seed)
        out[name] = fit(copy.deepcopy(base), loss, xl, cl, free_valid, 20, 5e-4)
    torch.manual_seed(seed)
    out["GRU, direct"] = fit(DirectGRU(cal), lambda m, x, c, ep: F.mse_loss(m(x, c), x[:, CTX:]),
                             tr["x"], tr["cal"], free_valid, 30, 1e-3)
    return {k + (" + calendar" if cal else ""): m.forecast(te["x"], te["cal"]).numpy() for k, m in out.items()}


def rmse(pred, data, var):
    """RMSE per horizon, in physical units (°C, hPa, %)."""
    scale = data["std"][var] / (100 if var == PRES else 1)
    return np.sqrt(((pred[..., var] - data["test"]["x"].numpy()[:, CTX:, var]) ** 2).mean(0)) * scale


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=5)
    args = p.parse_args()
    torch.set_num_threads(1)                                # the numbers of the article were obtained this way
    data = load()
    print("windows:", {k: len(data[k]["x"]) for k in ("train", "valid", "test")})
    curves = {k: [v] for k, v in references(data).items()}
    for seed in range(1, args.runs + 1):
        for cal in (False, True):
            for k, v in train_all(data, seed, cal).items():
                curves.setdefault(k, []).append(v)
        print("run", seed, "done", flush=True)
    rows = []
    for name, preds in curves.items():
        t, q, u = (np.array([rmse(v, data, var) for v in preds]) for var in (TEMP, PRES, HUM))
        fixed = np.nan if name == "climatology" else np.mean(
            [rmse(corrected(v, curves["climatology"][0], data), data, TEMP)[14] for v in preds])
        rows.append({"model": name, "temp. 3 h": t[:, 0].mean(), "24 h": t[:, 7].mean(), "45 h": t[:, 14].mean(),
                     "sd 45 h": t[:, 14].std(ddof=1) if len(t) > 1 else np.nan,
                     "45 h corrected": fixed, "pressure 24 h": q[:, 7].mean(), "45 h ": q[:, 14].mean(),
                     "humidity 24 h": u[:, 7].mean(), "45 h  ": u[:, 14].mean()})
    print(pd.DataFrame(rows).set_index("model").round(2).to_string())
    hours = 3 * np.arange(1, GEN + 1)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for name in ("last day repeated", "climatology", "linear + calendar", "GRU, one step",
                 "GRU, own predictions + calendar", "GRU, direct + calendar"):
        ax.plot(hours, np.mean([rmse(v, data, TEMP) for v in curves[name]], 0), "o-", ms=3, label=name)
    ax.set_xlabel("horizon (h)")
    ax.set_ylabel("temperature RMSE (°C)")
    ax.legend(fontsize=8)
    plt.show()


if __name__ == "__main__":
    main()
