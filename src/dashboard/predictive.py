"""
Predictive attendance analytics presented in plain, HR-friendly terms:
  1. Upcoming shift/class lateness forecast (next 7 days): uses a regularized
     statistical classification model trained on past schedule compliance to
     estimate each upcoming block's chance of starting late and explain the
     main reason in everyday language.
  2. Employees needing a check-in (attendance check-in watchlist; it does not
     predict resignations, only attendance patterns worth a follow-up):
     combines absence rate, recent pattern changes, late arrivals, and early
     departures / missing time-outs into a simple 0-100 attention score.

Note on scope:
  Because the database stores schedules and attendance scans (not historical
  resignation records), the watchlist highlights *attendance disengagement*
  patterns so HR can follow up early.
"""

from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.database import schedule_rules
from src.database.days_off import day_off

MIN_TRAINING_BLOCKS = 12
MIN_CLASS_EXAMPLES = 2
MIN_HOLDOUT_TOTAL = 20
MIN_RETENTION_BLOCKS = 4

RISK_HIGH = "High"
RISK_MODERATE = "Moderate"
RISK_LOW = "Low"
RISK_INSUFFICIENT = "Not enough history"

EFFECT_INCREASES = "Increases late risk"
EFFECT_REDUCES = "Helps arrive on time"
EFFECT_NEUTRAL = "Little effect"

# Short labels so horizontal x-axis ticks fit cleanly without '...' truncation.
# The factors do not overlap: an earlier version also had "recent 7-day late
# rate" (overlaps past habit) and the start hour as a number (overlaps the
# morning/afternoon flags). Overlapping factors split their effect in odd
# directions, e.g. "Recent streak: helps arrive on time".
FEATURE_SPEC: List[Tuple[str, str]] = [
    ("prior_late_rate", "Past late habit"),
    ("is_early_morning", "Before 8:30 AM"),
    ("is_afternoon", "Afternoon shift"),
    ("is_monday", "Monday"),
    ("is_fri_or_sat", "Fri / Sat"),
    ("multi_block_day", "Split schedule"),
]
FEATURE_KEYS = [key for key, _ in FEATURE_SPEC]

# Forecast reliability from the ranking score (AUC) on held-out shifts:
# 0.5 is no better than chance, 1.0 is perfect.
RELIABILITY_GOOD = "Good"
RELIABILITY_FAIR = "Fair"
RELIABILITY_WEAK = "Weak"

UPCOMING_COLUMNS = [
    "Date", "Day", "Employee ID", "Name", "Category", "Class / Shift", "Time",
    "Chance of arriving late", "Risk", "Main reason",
]

DRIVER_COLUMNS = ["Factor", "Influence %", "Effect", "Strength"]

RETENTION_COLUMNS = [
    "Employee ID", "Name", "Category", "Shifts reviewed", "Attention score",
    "Priority", "Absent %", "Late %", "Early / no-out %", "Recent pattern",
    "Why flagged", "Suggested follow-up",
]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def _roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> Optional[float]:
    """Exact ROC-AUC via Mann-Whitney U rank statistic (pure NumPy, tie-aware)."""
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_prob, kind="mergesort")
    sorted_scores = y_prob[order]
    n = len(sorted_scores)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    u_stat = ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def _fit_logistic_l2(
    X: np.ndarray, y: np.ndarray, l2_penalty: float = 1.0, max_iter: int = 30, tol: float = 1e-6
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Fits standardized L2-regularized binary logistic regression via IRLS."""
    mu = X.mean(axis=0)
    raw_std = X.std(axis=0)
    sigma = np.where(raw_std > 1e-6, raw_std, 1.0)
    Z = (X - mu) / sigma
    Z[:, raw_std <= 1e-6] = 0.0

    n, d = Z.shape
    Z_aug = np.column_stack([np.ones(n, dtype=np.float64), Z])
    reg = np.diag([0.0] + [float(l2_penalty)] * d)
    theta = np.zeros(d + 1, dtype=np.float64)

    p_bar = float(np.clip(y.mean(), 0.02, 0.98))
    theta[0] = float(np.log(p_bar / (1.0 - p_bar)))

    for _ in range(max_iter):
        p = _sigmoid(Z_aug @ theta)
        w = np.maximum(p * (1.0 - p), 1e-6)
        grad = Z_aug.T @ (p - y) + reg @ theta
        hess = (Z_aug.T * w) @ Z_aug + reg + np.eye(d + 1) * 1e-6
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        theta_next = theta - step
        if float(np.max(np.abs(step))) < tol:
            theta = theta_next
            break
        theta = theta_next

    weights = theta[1:].copy()
    weights[raw_std <= 1e-6] = 0.0
    return float(theta[0]), weights, mu, sigma


def _parse_start_hour(scheduled_str: str) -> float:
    try:
        start_part = str(scheduled_str).split("-")[0].strip()
        t = schedule_rules.parse_hhmm(start_part)
        return t.hour + t.minute / 60.0
    except Exception:
        return 8.0


def _feature_vector(
    prior_total: int,
    prior_late: int,
    recent_total: int,
    recent_late: int,
    start_hour: float,
    weekday: int,
    blocks_that_day: int,
) -> np.ndarray:
    # recent_total / recent_late are kept in the signature for callers but are
    # no longer a model factor (see FEATURE_SPEC).
    prior_rate = (prior_late + 1.0) / (prior_total + 4.0)
    return np.array(
        [
            prior_rate,
            1.0 if start_hour < 8.5 else 0.0,
            1.0 if start_hour >= 13.0 else 0.0,
            1.0 if weekday == 0 else 0.0,
            1.0 if weekday in (4, 5) else 0.0,
            1.0 if blocks_that_day >= 2 else 0.0,
        ],
        dtype=np.float64,
    )


def _build_training_examples(compliance: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    if compliance.empty:
        return np.empty((0, len(FEATURE_SPEC))), np.empty((0,), dtype=np.float64)

    attended = compliance[compliance["result"].astype(str) != "Absent"].copy()
    if attended.empty:
        return np.empty((0, len(FEATURE_SPEC))), np.empty((0,), dtype=np.float64)

    attended["date_obj"] = pd.to_datetime(attended["date"]).dt.date
    attended["start_hour"] = attended["scheduled"].map(_parse_start_hour)
    attended["is_late"] = attended["result"].astype(str).str.contains("Late").astype(int)

    day_counts = compliance.groupby(["employee_id", pd.to_datetime(compliance["date"]).dt.date]).size().to_dict()
    attended = attended.sort_values(["date_obj", "start_hour", "employee_id"]).reset_index(drop=True)

    emp_day_history: Dict[str, List[Tuple[date, int]]] = {}
    X_rows: List[np.ndarray] = []
    y_rows: List[float] = []

    for day, day_grp in attended.groupby("date_obj", sort=True):
        cutoff_7d = day - timedelta(days=7)
        for row in day_grp.itertuples(index=False):
            hist = emp_day_history.get(row.employee_id, [])
            prior_total = len(hist)
            prior_late = sum(late_flag for _, late_flag in hist)
            recent = [late_flag for d_prev, late_flag in hist if d_prev >= cutoff_7d]
            recent_total = len(recent)
            recent_late = sum(recent)

            blocks_today = int(day_counts.get((row.employee_id, day), 1))
            feat = _feature_vector(
                prior_total=prior_total,
                prior_late=prior_late,
                recent_total=recent_total,
                recent_late=recent_late,
                start_hour=float(row.start_hour),
                weekday=day.weekday(),
                blocks_that_day=blocks_today,
            )
            X_rows.append(feat)
            y_rows.append(float(row.is_late))

        for row in day_grp.itertuples(index=False):
            emp_day_history.setdefault(row.employee_id, []).append((day, int(row.is_late)))

    return np.vstack(X_rows), np.array(y_rows, dtype=np.float64)


def reliability_label(auc: Optional[float]) -> str:
    """
    Plain-English reliability from the ranking score. Accuracy is not used:
    when most shifts are on time, always guessing "on time" already scores
    high, so accuracy can look good even for a useless forecast.
    """
    if auc is None:
        return RELIABILITY_WEAK
    if auc >= 0.75:
        return RELIABILITY_GOOD
    if auc >= 0.65:
        return RELIABILITY_FAIR
    return RELIABILITY_WEAK


def _strength_label(share_pct: float) -> str:
    if share_pct >= 22.0:
        return "Strong"
    if share_pct >= 10.0:
        return "Moderate"
    return "Minor"


def fit_lateness_model(compliance: pd.DataFrame, l2_penalty: float = 1.0) -> dict:
    """
    Trains the lateness forecast model on historical `schedule_compliance` rows
    and produces plain-English factor influence shares (0-100%).
    """
    X, y = _build_training_examples(compliance)
    n = len(y)
    n_late = int(y.sum()) if n else 0
    n_on_time = n - n_late

    if n < MIN_TRAINING_BLOCKS or n_late < MIN_CLASS_EXAMPLES or n_on_time < MIN_CLASS_EXAMPLES:
        return {
            "trained": False,
            "reason": (
                f"Forecasts unlock automatically once there are at least {MIN_TRAINING_BLOCKS} attended "
                f"classes or shifts with both on-time and late arrivals (currently {n} attended, {n_late} late)."
            ),
            "sample_size": n,
            "late_count": n_late,
            "metrics": None,
            "drivers": pd.DataFrame(columns=DRIVER_COLUMNS),
            "_params": None,
        }

    split_idx = int(round(n * 0.8))
    if (
        n >= MIN_HOLDOUT_TOTAL
        and split_idx >= MIN_TRAINING_BLOCKS
        and (n - split_idx) >= 4
        and 1 <= int(y[:split_idx].sum()) <= (split_idx - 1)
    ):
        b0_tr, w_tr, mu_tr, sig_tr = _fit_logistic_l2(X[:split_idx], y[:split_idx], l2_penalty=l2_penalty)
        Z_te = (X[split_idx:] - mu_tr) / sig_tr
        p_te = _sigmoid(b0_tr + Z_te @ w_tr)
        y_te = y[split_idx:]
        eval_scheme = f"Tested on the most recent {n - split_idx} shifts"
        acc = float(((p_te >= 0.5).astype(float) == y_te).mean() * 100.0)
        brier = float(np.mean((p_te - y_te) ** 2))
        auc = _roc_auc(y_te, p_te)
    else:
        b0_all, w_all, mu_all, sig_all = _fit_logistic_l2(X, y, l2_penalty=l2_penalty)
        p_in = _sigmoid(b0_all + ((X - mu_all) / sig_all) @ w_all)
        eval_scheme = f"Checked across {n} recorded shifts"
        acc = float(((p_in >= 0.5).astype(float) == y).mean() * 100.0)
        brier = float(np.mean((p_in - y) ** 2))
        auc = _roc_auc(y, p_in)

    intercept, weights, mu, sigma = _fit_logistic_l2(X, y, l2_penalty=l2_penalty)

    abs_weights = np.abs(weights)
    total_abs = float(abs_weights.sum()) or 1.0
    driver_rows = []
    for (_, label), weight, abs_w in zip(FEATURE_SPEC, weights, abs_weights):
        share_pct = round(float(abs_w / total_abs * 100.0), 1)
        if abs(weight) < 0.04 or share_pct < 3.0:
            effect = EFFECT_NEUTRAL
        elif weight > 0:
            effect = EFFECT_INCREASES
        else:
            effect = EFFECT_REDUCES
        driver_rows.append({
            "Factor": label,
            "Influence %": share_pct,
            "Effect": effect,
            "Strength": _strength_label(share_pct),
        })
    drivers_df = (
        pd.DataFrame(driver_rows)
        .sort_values("Influence %", ascending=False)
        .reset_index(drop=True)
    )

    metrics = {
        "evaluation": eval_scheme,
        "reliability": reliability_label(auc),
        "accuracy_pct": round(acc, 1),
        "always_on_time_accuracy_pct": round(float((1.0 - y.mean()) * 100.0), 1),
        "roc_auc": round(auc, 3) if auc is not None else None,
        "brier_score": round(brier, 3),
        "base_late_rate_pct": round(float(y.mean() * 100.0), 1),
    }

    return {
        "trained": True,
        "reason": None,
        "sample_size": n,
        "late_count": n_late,
        "metrics": metrics,
        "drivers": drivers_df[DRIVER_COLUMNS],
        "_params": (intercept, weights, mu, sigma),
    }


def _explain_block_prediction(
    prob: float,
    contrib: np.ndarray,
    prior_total: int,
    prior_late: int,
    recent_total: int,
    recent_late: int,
    start_str: str,
    weekday: int,
    blocks_that_day: int,
) -> str:
    """Everyday explanation for why an upcoming class or shift has higher/lower risk."""
    if prob < 0.25:
        if prior_total >= 3 and prior_late == 0:
            return f"Always on time so far ({prior_total} shifts)"
        if prior_total >= 3:
            return f"Usually on time ({prior_total - prior_late} of {prior_total} shifts)"
        return "Low typical risk for this time slot"

    start_12h = schedule_rules.format_12h(start_str)
    start_hour = _parse_start_hour(start_str)
    descriptions = {
        "prior_late_rate": f"Often late in past shifts ({prior_late} of {prior_total})",
        "is_early_morning": f"Early morning start ({start_12h})",
        "is_afternoon": f"Afternoon time slot ({start_12h})",
        "is_monday": "Monday pattern",
        "is_fri_or_sat": f"{schedule_rules.WEEKDAYS[weekday]} schedule pattern",
        "multi_block_day": f"Busy day ({blocks_that_day} scheduled blocks)",
    }
    # A factor is only given as a reason if it actually applies to this block.
    applies = {
        "prior_late_rate": prior_late > 0,
        "is_early_morning": start_hour < 8.5,
        "is_afternoon": start_hour >= 13.0,
        "is_monday": weekday == 0,
        "is_fri_or_sat": weekday in (4, 5),
        "multi_block_day": blocks_that_day >= 2,
    }

    valid_keys: List[str] = []
    for idx in np.argsort(contrib)[::-1]:
        if contrib[idx] <= 0.05:
            break
        key = FEATURE_KEYS[int(idx)]
        if applies[key] and key not in valid_keys:
            valid_keys.append(key)
        if len(valid_keys) == 2:
            break

    if not valid_keys:
        if prior_total and prior_late:
            return f"Past late arrivals ({prior_late} of {prior_total} shifts)"
        return "Time of day and overall group pattern"
    return " · ".join(descriptions[k] for k in valid_keys)


def _risk_band_lateness(prob_pct: float) -> str:
    if prob_pct >= 50.0:
        return RISK_HIGH
    if prob_pct >= 25.0:
        return RISK_MODERATE
    return RISK_LOW


def predict_upcoming_lateness(
    model_info: dict,
    compliance: pd.DataFrame,
    employees: pd.DataFrame,
    schedule_rows: list,
    from_date: Optional[date] = None,
    horizon_days: int = 7,
    now: Optional[datetime] = None,
    days_off: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Predicts chance of arriving late (%) and a plain-English reason for every
    upcoming scheduled block across enrolled employees over `horizon_days`.
    Holidays and approved leave (`days_off`) are skipped.
    """
    if not model_info.get("trained") or employees.empty or model_info.get("_params") is None:
        return pd.DataFrame(columns=UPCOMING_COLUMNS)

    now = now or datetime.now()
    start_day = from_date or now.date()
    intercept, weights, mu, sigma = model_info["_params"]

    emp_hist: Dict[str, List[Tuple[date, int]]] = {}
    if not compliance.empty:
        attended = compliance[compliance["result"].astype(str) != "Absent"].copy()
        if not attended.empty:
            attended["date_obj"] = pd.to_datetime(attended["date"]).dt.date
            attended["is_late"] = attended["result"].astype(str).str.contains("Late").astype(int)
            for r in attended.itertuples(index=False):
                if r.date_obj <= start_day:
                    emp_hist.setdefault(r.employee_id, []).append((r.date_obj, int(r.is_late)))

    cutoff_7d = start_day - timedelta(days=7)
    rows = []

    for offset in range(max(1, int(horizon_days))):
        day = start_day + timedelta(days=offset)
        for emp in employees.to_dict("records"):
            emp_id = emp["employee_id"]
            category = emp.get("category")
            if day_off(days_off, emp_id, day):
                continue
            _, blocks = schedule_rules.effective_blocks(schedule_rows, emp_id, category, day)
            if not blocks:
                continue

            hist = emp_hist.get(emp_id, [])
            prior_total = len(hist)
            prior_late = sum(flag for _, flag in hist)
            recent = [flag for d_prev, flag in hist if d_prev >= cutoff_7d]
            recent_total = len(recent)
            recent_late = sum(recent)
            blocks_today = len(blocks)

            for block in blocks:
                b_start, _ = schedule_rules.block_window(block, day)
                if day == now.date() and b_start <= now:
                    continue
                start_hour = _parse_start_hour(block["start"])
                x = _feature_vector(
                    prior_total=prior_total,
                    prior_late=prior_late,
                    recent_total=recent_total,
                    recent_late=recent_late,
                    start_hour=start_hour,
                    weekday=day.weekday(),
                    blocks_that_day=blocks_today,
                )
                z = (x - mu) / sigma
                contrib = weights * z
                prob = float(_sigmoid(np.array([intercept + float(contrib.sum())]))[0])
                prob_pct = round(prob * 100.0, 1)
                why = _explain_block_prediction(
                    prob=prob,
                    contrib=contrib,
                    prior_total=prior_total,
                    prior_late=prior_late,
                    recent_total=recent_total,
                    recent_late=recent_late,
                    start_str=block["start"],
                    weekday=day.weekday(),
                    blocks_that_day=blocks_today,
                )
                rows.append({
                    "Date": day,
                    "Day": schedule_rules.WEEKDAYS[day.weekday()],
                    "Employee ID": emp_id,
                    "Name": emp.get("full_name") or emp_id,
                    "Category": category or "Unassigned",
                    "Class / Shift": block.get("label") or "Scheduled shift",
                    "Time": f"{schedule_rules.format_12h(block['start'])} – {schedule_rules.format_12h(block['end'])}",
                    "Chance of arriving late": prob_pct,
                    "Risk": _risk_band_lateness(prob_pct),
                    "Main reason": why,
                })

    if not rows:
        return pd.DataFrame(columns=UPCOMING_COLUMNS)
    out = pd.DataFrame(rows, columns=UPCOMING_COLUMNS)
    return out.sort_values(["Chance of arriving late", "Date", "Employee ID"], ascending=[False, True, True]).reset_index(drop=True)


# ------------------------------------------- Attendance Check-In Watchlist

def retention_risk_table(
    compliance: pd.DataFrame,
    employees: pd.DataFrame,
) -> pd.DataFrame:
    """
    Computes a simple 0-100 Attention Score per enrolled employee from past
    `schedule_compliance` to highlight staff who may need an early HR check-in.
    """
    if employees.empty:
        return pd.DataFrame(columns=RETENTION_COLUMNS)

    comp = compliance.copy() if not compliance.empty else pd.DataFrame(columns=[
        "date", "employee_id", "result"
    ])
    if not comp.empty:
        comp["date_obj"] = pd.to_datetime(comp["date"]).dt.date

    rows = []
    for emp in employees.to_dict("records"):
        emp_id = emp["employee_id"]
        name = emp.get("full_name") or emp_id
        category = emp.get("category") or "Unassigned"
        emp_comp = comp[comp["employee_id"] == emp_id].sort_values("date_obj") if not comp.empty else comp

        n = len(emp_comp)
        if n < MIN_RETENTION_BLOCKS:
            rows.append({
                "Employee ID": emp_id,
                "Name": name,
                "Category": category,
                "Shifts reviewed": n,
                "Attention score": float("nan"),
                "Priority": RISK_INSUFFICIENT,
                "Absent %": float("nan"),
                "Late %": float("nan"),
                "Early / no-out %": float("nan"),
                "Recent pattern": "Too few shifts",
                "Why flagged": f"Needs at least {MIN_RETENTION_BLOCKS} past shifts (has {n})",
                "Suggested follow-up": "Wait for more attendance records",
            })
            continue

        res = emp_comp["result"].astype(str)
        absent_pct = float((res == "Absent").mean() * 100.0)
        late_pct = float(res.str.contains("Late").mean() * 100.0)
        under_miss_pct = float(res.str.contains("Undertime|Missing time-out").mean() * 100.0)

        mid = n // 2
        if n >= 6 and mid >= 3:
            n_recent = n - mid
            early_bad = float((res.iloc[:mid] != "On time").sum())
            recent_bad = float((res.iloc[mid:] != "On time").sum())
            early_issues = (early_bad + 1.0) / (mid + 4.0) * 100.0
            recent_issues = (recent_bad + 1.0) / (n_recent + 4.0) * 100.0
            delta_pts = recent_issues - early_issues
            if delta_pts >= 8.0:
                trend_text = "Slipping recently"
            elif delta_pts <= -8.0:
                trend_text = "Improving recently"
            else:
                trend_text = "Steady"
        else:
            delta_pts = 0.0
            trend_text = "Steady"

        abs_score = min(100.0, absent_pct * 2.5)
        trend_score = float(np.clip(delta_pts * 2.5, 0.0, 100.0))
        late_score = min(100.0, late_pct * 1.6)
        under_score = min(100.0, under_miss_pct * 1.5)

        score = round(
            0.35 * abs_score + 0.25 * trend_score + 0.25 * late_score + 0.15 * under_score,
            1,
        )

        if score >= 50.0:
            level = RISK_HIGH
            action = "Have a supportive check-in & review schedule"
        elif score >= 25.0:
            level = RISK_MODERATE
            action = "Keep an eye on recent attendance"
        else:
            level = RISK_LOW
            action = "None needed"

        factors = []
        if absent_pct >= 8.0:
            factors.append(f"Missed {absent_pct:.0f}% of shifts")
        if late_pct >= 15.0:
            factors.append(f"Late on {late_pct:.0f}% of shifts")
        if delta_pts >= 8.0:
            factors.append("More issues in recent weeks")
        if under_miss_pct >= 15.0:
            factors.append(f"Left early or missed time-out ({under_miss_pct:.0f}%)")
        if not factors:
            factors.append("Consistent attendance")

        rows.append({
            "Employee ID": emp_id,
            "Name": name,
            "Category": category,
            "Shifts reviewed": n,
            "Attention score": score,
            "Priority": level,
            "Absent %": round(absent_pct, 1),
            "Late %": round(late_pct, 1),
            "Early / no-out %": round(under_miss_pct, 1),
            "Recent pattern": trend_text,
            "Why flagged": ", ".join(factors),
            "Suggested follow-up": action,
        })

    out = pd.DataFrame(rows, columns=RETENTION_COLUMNS)
    return out.sort_values(["Attention score", "Absent %", "Late %"], ascending=[False, False, False], na_position="last").reset_index(drop=True)
