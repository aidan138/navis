"""Continuous training-length estimator. Drop into any training loop.

    from eta import ETATracker
    eta = ETATracker(name="BEVFormer-tiny", higher_is_better=True, max_hours=6.0, units_per_hour=5.4)
    ...
    eta.tick(samples_seen)                       # every iteration (cheap): updates throughput
    ...
    eta.eval_point(samples_seen, val_metric)     # at each (micro-)validation: refits saturation curve
    print(eta.report())                          # when to stop / how long is left

Model: metric(s) = y_inf - A*exp(-s/tau)  (saturating exponential in samples seen s), fitted by a
grid over tau + closed-form least squares for (y_inf, A). No scipy needed. It is a heuristic: it assumes
a smooth monotone curve, so it ignores the first points (warm-up) and is flagged unreliable until >= 5 evals.
"""

import time

import numpy as np


class ETATracker:
    def __init__(
        self,
        name="model",
        higher_is_better=True,
        max_hours=None,
        units_per_hour=5.4,
        target_frac=0.95,
        stop_gain_per_hour=0.002,
        ema=0.05,
        skip_first_evals=1,
    ):
        self.name, self.hib = name, higher_is_better
        self.max_hours, self.upr = max_hours, units_per_hour
        self.target_frac, self.stop_gain = (
            target_frac,
            stop_gain_per_hour,
        )  # stop when predicted gain/h < 0.2% of range
        self.ema, self.skip = ema, skip_first_evals
        self.t0 = time.time()
        self._last = None
        self.sps = None  # EMA samples / s
        self.pts = []  # (samples_seen, metric)
        self.paused = 0.0  # seconds spent in eval; excluded from throughput

    # -- throughput ----------------------------------------------------------------
    def tick(self, samples_seen, now=None):
        now = time.time() if now is None else now
        if self._last is not None and now > self._last[1] and samples_seen > self._last[0]:
            inst = (samples_seen - self._last[0]) / (now - self._last[1])
            self.sps = inst if self.sps is None else (1 - self.ema) * self.sps + self.ema * inst
        self._last = (samples_seen, now)

    def skip_clock(self):
        """Call right after validation so eval time is not counted as training throughput."""
        self._last = None

    def eval_point(self, samples_seen, value):
        self.pts.append((float(samples_seen), float(value)))

    # -- curve fit -----------------------------------------------------------------
    def fit(self):
        pts = self.pts[self.skip :]
        if len(pts) < 5:
            return None
        s = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        if not self.hib:
            y = -y
        best = None
        for tau in np.geomspace(max(s[-1] * 0.02, 1.0), s[-1] * 20, 120):
            X = np.stack(
                [np.ones_like(s), -np.exp(-(s - s[0]) / tau)], 1
            )  # y = y_inf - A*exp(-(s-s0)/tau)
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            sse = float(np.sum((X @ coef - y) ** 2))
            if coef[1] > 0 and (best is None or sse < best[0]):
                best = (sse, tau, coef[0], coef[1])
        if best is None:  # no saturating trend yet (flat or noisy)
            return None
        _, tau, y_inf, A = best
        return {"tau": tau, "y_inf": y_inf, "A": A, "s0": s[0], "y0": y_inf - A}

    def _y(self, f, s):
        return f["y_inf"] - f["A"] * np.exp(-(s - f["s0"]) / f["tau"])

    # -- estimates -----------------------------------------------------------------
    def state(self):
        f = self.fit()
        out = {"samples_per_sec": self.sps, "n_evals": len(self.pts), "fit": f}
        if f is None or not self.sps:
            return out
        s_now = self.pts[-1][0]
        rng = f["y_inf"] - f["y0"]
        # visits to reach target_frac of the fitted plateau improvement
        s_tgt = f["s0"] - f["tau"] * np.log(1 - self.target_frac)
        s_tgt = max(s_tgt, s_now)
        h_left = (s_tgt - s_now) / self.sps / 3600
        # predicted gain over the next hour of training, as fraction of range
        gain_h = (self._y(f, s_now + self.sps * 3600) - self._y(f, s_now)) / rng
        sign = 1 if self.hib else -1
        out.update(
            {
                "plateau": sign * f["y_inf"],
                "frac_done": float((self._y(f, s_now) - f["y0"]) / rng),
                "samples_to_target": float(s_tgt),
                "hours_to_target": float(h_left),
                "units_to_target": float(h_left * self.upr),
                "gain_next_hour_frac": float(gain_h),
                "stop_now": bool(gain_h < self.stop_gain or s_now >= s_tgt - 1e-9),
            }
        )
        return out

    def report(self):
        st = self.state()
        el = (time.time() - self.t0) / 3600
        lines = [
            f"[{self.name}] elapsed {el:.2f} h | {st['samples_per_sec'] or 0:.2f} samples/s | {st['n_evals']} evals"
        ]
        if "plateau" not in st:
            lines.append(
                "  curve not identifiable yet (need >=5 evals after warm-up and a saturating trend)"
            )
            return "\n".join(lines)
        lines.append(
            f"  fitted plateau {st['plateau']:.4f}; {st['frac_done']:.0%} of the way there"
        )
        lines.append(
            f"  to {self.target_frac:.0%} of plateau: {st['samples_to_target']:,.0f} samples = "
            f"{st['hours_to_target']:.2f} h more (~{st['units_to_target']:.1f} Colab units)"
        )
        lines.append(
            f"  predicted gain next hour: {st['gain_next_hour_frac']:.2%} of total improvement"
        )
        if self.max_hours and st["hours_to_target"] + el > self.max_hours:
            lines.append(
                f"  WARNING: exceeds {self.max_hours} h budget by {st['hours_to_target'] + el - self.max_hours:.2f} h"
            )
        lines.append(
            "  => STOP (target fraction of plateau reached or diminishing returns)"
            if st["stop_now"]
            else "  => keep training"
        )
        return "\n".join(lines)
