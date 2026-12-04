"""Відтворення ПР1 з інтелектуального аналізу даних.

Запуск: python translation_research.py [--output КАТАЛОГ]
Залежності: numpy (2+), pandas, scipy, statsmodels, matplotlib (3.9+).
Дані синтетичні. Контрольні пари текстів і демонстраційні оцінки вбудовано.
"""

import argparse
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from scipy.stats import linregress
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf


KEYS = ["S", "G", "L", "N"]
WEIGHTS = np.array([0.35, 0.25, 0.20, 0.20])
DOMAINS = ["ІТ", "Освіта", "Медіа", "Торгівля"]
SEED = 42


def demo():
    rng = np.random.default_rng(SEED)
    dates = pd.date_range("2023-01-01", periods=48, freq="MS")
    rows = []
    for month, date in enumerate(dates):
        shift = 0.30 * month + 4 * np.sin(2 * np.pi * month / 12)
        for domain in DOMAINS:
            scores = np.clip([66, 72, 63, 61] + shift + rng.normal(0, 5, 4), 0, 100)
            rows.append([f"D{len(rows) + 1:03}", date, domain, *scores.round(2)])
    return pd.DataFrame(rows, columns=["id", "date", "domain", *KEYS])


def ngram_f1(reference, candidate):
    left, right = [re.findall(r"[\w'-]+", value.lower()) for value in (reference, candidate)]
    scores = []
    for n in range(1, min(4, max(len(left), len(right))) + 1):
        counts = [Counter(tuple(s[i:i + n]) for i in range(len(s) - n + 1)) for s in (left, right)]
        overlap = sum((counts[0] & counts[1]).values())
        scores.append(2 * overlap / sum(sum(c.values()) for c in counts))
    return 100 * np.mean(scores) if scores else 0.0


def fuzzy(x):
    """Три трикутні терми, AND=min, 81 правило та центр ваги Мамдані."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    if x.shape[1] != 4 or not np.isfinite(x).all() or ((x < 0) | (x > 100)).any():
        raise ValueError("Для нечіткого виведення потрібні чотири бали від 0 до 100.")
    centers = np.array([0, 50, 100])
    rule_terms = np.array(list(product(range(3), repeat=4)))
    consequents = centers[rule_terms] @ WEIGHTS
    mu = np.maximum(1 - np.abs(x[:, :, None] - centers) / 50, 0)
    activation = np.stack([mu[:, j, rule_terms[:, j]] for j in range(4)], axis=-1).min(axis=-1)
    grid = np.linspace(0, 100, 1001)
    aggregate = np.zeros((len(x), len(grid)))
    for center in np.unique(consequents.round(8)):
        level = activation[:, np.isclose(consequents, center)].max(axis=1)
        output = np.maximum(1 - np.abs(grid - center) / 20, 0)
        aggregate = np.maximum(aggregate, np.minimum(level[:, None], output))
    mamdani = np.trapezoid(aggregate * grid, grid, axis=1) / np.trapezoid(aggregate, grid, axis=1)
    sugeno = (activation @ consequents) / activation.sum(axis=1)
    return mamdani, sugeno, activation


def score(frame):
    df = frame.copy()
    x = df[KEYS].to_numpy(float)
    df["Q"] = x @ WEIGHTS
    df["Mamdani"], df["Sugeno"], _ = fuzzy(x)
    df["weakest"] = df[KEYS].idxmin(axis=1)
    df["review"] = df.Q.lt(65) | df.S.lt(60)
    return df


def text_controls():
    reference = "Система аналізує якість перекладу та пояснює отримані результати."
    backup = "Перед зміною налаштувань збережіть резервну копію документа."
    cases = [
        ("T1", reference, reference, 94, 96, 92),
        ("T2", reference, "Програма перевіряє якість перекладеного тексту й пояснює підсумки.", 80, 88, 82),
        ("T3", backup, "Після зміна налаштування видаліть копію документа.", 45, 62, 48),
        ("T4", "Не видаляйте резервну копію документа.", "Видаляйте резервну копію документа.", 30, 96, 96),
    ]
    frame = pd.DataFrame(cases, columns=["id", "reference", "candidate", "S", "G", "L"])
    frame["N"] = [ngram_f1(r, c) for r, c in zip(frame.reference, frame.candidate)]
    out = score(frame)
    _, _, activation = fuzzy(out[KEYS].to_numpy())
    out["active_rules"] = (activation > 0).sum(axis=1)
    assert np.isclose(out.iloc[0].Q, 95.3) and not out.iloc[0].review
    assert np.isclose(out.iloc[1].Q, 67.65) and not out.iloc[1].review
    assert out.iloc[3].Q >= 65 and out.iloc[3].review
    return out


def silhouette(distance, labels):
    values = []
    for i, label in enumerate(labels):
        own = labels == label
        if own.sum() == 1:
            values.append(0.0)
            continue
        a = float(distance[i, own].sum() / (own.sum() - 1))
        b = min(float(distance[i, labels == other].mean()) for other in np.unique(labels) if other != label)
        values.append((b - a) / max(a, b) if max(a, b) else 0.0)
    return float(np.mean(values))


def cluster_profiles(df):
    x = df[KEYS].to_numpy()
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    distance = cdist(z, z)
    candidates = []
    for k in range(2, 6):
        runs = []
        for restart in range(12):
            centers, labels = kmeans2(z, k, iter=50, minit="++", missing="raise", seed=SEED + restart)
            sse = np.square(z - centers[labels]).sum()
            runs.append((sse, labels))
        sse, labels = min(runs, key=lambda row: row[0])
        candidates.append((k, float(sse), silhouette(distance, labels), labels))
    k, _, _, labels = max(candidates, key=lambda row: row[2])
    order = df.assign(raw=labels).groupby("raw").Q.mean().sort_values().index
    df["profile"] = [int(np.flatnonzero(order == label)[0] + 1) for label in labels]
    grouped = df.groupby("profile")
    profiles = grouped[KEYS + ["Q"]].mean()
    profiles["n"] = grouped.size()
    return k, [{"k": k, "sse": sse, "silhouette": s} for k, sse, s, _ in candidates], profiles.reset_index()


def association_rules(df):
    """Парні правила для ознак «оцінка нижче 70»."""
    flags = df[KEYS].lt(70)
    rows = []
    for a, b in combinations(KEYS, 2):
        support = float((flags[a] & flags[b]).mean())
        for left, right in ((a, b), (b, a)):
            confidence = support / flags[left].mean()
            lift = confidence / flags[right].mean()
            if support >= 0.10 and confidence >= 0.50:
                rows.append(dict(left=left, right=right, support=support,
                                 confidence=float(confidence), lift=float(lift)))
    return sorted(rows, key=lambda r: (-r["lift"], r["left"], r["right"]))


def errors(actual, prediction):
    residual = np.asarray(prediction) - np.asarray(actual)
    return dict(mae=float(np.abs(residual).mean()), rmse=float(np.sqrt(np.square(residual).mean())))


def choose_arima(y):
    adf_p = float(adfuller(y, autolag="AIC")[1])
    kpss_p = float(kpss(y, regression="c", nlags="auto")[1])
    d = 0 if adf_p < .05 <= kpss_p else 1
    fits = []
    for p, q in product(range(3), repeat=2):
        fit = ARIMA(y, order=(p, d, q), trend="t" if d else "ct").fit(method_kwargs={"maxiter": 150})
        if not fit.mle_retvals.get("converged", True) or not np.isfinite(fit.aic):
            continue
        residual = fit.filter_results.standardized_forecasts_error[0][fit.loglikelihood_burn:]
        lb_p = float(acorr_ljungbox(residual, lags=[12], model_df=p + q, return_df=True).lb_pvalue.iloc[0])
        fits.append((fit, lb_p))
    if not fits:
        raise RuntimeError("Жодна ARIMA не збіглася.")
    acceptable = [(fit, p) for fit, p in fits if p >= .05]
    best, lb_p = min(acceptable or fits, key=lambda pair: pair[0].aic)
    return best, dict(order=list(best.model.order), aic=float(best.aic), lb_p=lb_p,
                      adf_p=adf_p, kpss_p=kpss_p, converged=len(fits))


def forecast(y):
    train, test = y.iloc[:-6], y.iloc[-6:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, train_meta = choose_arima(train)
        full, full_meta = choose_arima(y)
    predictions = pd.DataFrame({
        "Спостереження": test.to_numpy(),
        "ARIMA": model.forecast(6).to_numpy(),
        "Наївний": np.repeat(train.iloc[-1], 6),
        "Сезонний наївний": train.iloc[-12:-6].to_numpy(),
    }, index=test.index)
    metrics = {name: errors(test, predictions[name]) for name in predictions.columns[1:]}
    future_fit = full.get_forecast(steps=6)
    future = future_fit.conf_int().set_axis(["Нижня межа", "Верхня межа"], axis=1)
    future.insert(0, "Прогноз", future_fit.predicted_mean)
    return train_meta, full_meta, predictions, metrics, future


def draw(output, df, y, profiles, predictions, future, events):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    blue, teal, amber = "#234d70", "#16847b", "#aa5d2b"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].boxplot([df[key] for key in KEYS], tick_labels=KEYS)
    axes[0].set_ylabel("Оцінка, бали")
    axes[0].set_title("Розподіл критеріїв")
    for _, profile in profiles.iterrows():
        axes[1].plot(KEYS, profile[KEYS].to_numpy(float), marker="o",
                     label=f"Профіль {int(profile.profile)}, n={int(profile.n)}")
    axes[1].set_title("Середні бали за профілем")
    axes[1].set_ylabel("Оцінка, бали")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "profiles.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(9.8, 5.8), gridspec_kw={"height_ratios": [1.15, 1]})
    axes[0].plot(y.index, y, color=blue, label="Середня Q")
    axes[0].scatter(events.index, events.to_numpy(), color="#a13635", marker="v", s=33, label="Падіння ≥ 4 балів")
    axes[0].plot(future.index, future["Прогноз"], color=teal, label="Прогноз")
    axes[0].fill_between(future.index, future["Нижня межа"], future["Верхня межа"], color=teal, alpha=.15, label="95% інтервал")
    axes[0].legend(ncol=4, loc="upper left", fontsize=8)
    axes[0].set_title("Місячний ряд і прогноз на січень–червень 2027 року")
    for label, color, linestyle in zip(predictions, [blue, teal, amber, "#7465a3"], ["-", "-", "--", ":"]):
        axes[1].plot(predictions.index, predictions[label], color=color, linestyle=linestyle, marker="o", ms=3, label=label)
    axes[1].set_title("Відкладені місяці: липень–грудень 2026 року")
    axes[1].legend(loc="lower left", ncol=2, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.set_ylabel("Q, бали")
    fig.tight_layout()
    fig.savefig(output / "forecast.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path.cwd() / "translation_research_results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw = demo()
    assert len(raw) == raw.id.nunique() == 192 and raw[KEYS].notna().all().all()
    assert raw[KEYS].ge(0).all().all() and raw[KEYS].le(100).all().all()
    df = score(raw)
    controls = text_controls()
    k, cluster_metrics, profiles = cluster_profiles(df)
    triage = df.loc[df.review]
    monthly = df.groupby("date").Q.mean().asfreq("MS")
    assert len(monthly) == 48 and monthly.notna().all() and df.groupby("date").size().eq(4).all()
    changes = monthly.diff()
    events = monthly[changes.le(-4)]
    trend = linregress(np.arange(len(monthly)), monthly)
    decomposition = seasonal_decompose(monthly, model="additive", period=12)
    acf_values = acf(monthly, nlags=12)
    train, full, predictions, metrics, future = forecast(monthly)
    domains = df.groupby("domain").agg(n=("id", "size"), q=("Q", "mean"), reviews=("review", "sum"))
    data = {
        "n": len(df), "months": len(monthly), "mean_q": float(df.Q.mean()),
        "median_q": float(df.Q.median()), "std_q": float(df.Q.std()), "min_q": float(df.Q.min()),
        "max_q": float(df.Q.max()), "high": int(df.Q.ge(75).sum()),
        "criteria": df[KEYS].mean().to_dict(), "domains": domains.reset_index().to_dict("records"),
        "review_count": len(triage), "review_examples": triage.nsmallest(3, "Q").drop(columns="date").to_dict("records"),
        "events": [{"date": t.strftime("%Y-%m"), "delta": float(changes[t])} for t in events.index],
        "controls": controls.to_dict("records"), "selected_k": k, "cluster_candidates": cluster_metrics,
        "profiles": profiles.to_dict("records"), "rules": association_rules(df),
        "fuzzy_metrics": {name: {**errors(df.Q, df[name]), "mean": float(df[name].mean())} for name in ["Mamdani", "Sugeno"]},
        "slope": float(trend.slope), "r2": float(trend.rvalue ** 2),
        "acf1": float(acf_values[1]), "acf12": float(acf_values[12]),
        "pacf1": float(pacf(monthly, nlags=12, method="ywm")[1]),
        "seasonal_range": [float(decomposition.seasonal.min()), float(decomposition.seasonal.max())],
        "train": train, "full": full, "metrics": metrics,
        "first_forecast": future.iloc[0].to_dict(),
    }
    df.to_csv(args.output / "segments.csv", index=False, encoding="utf-8-sig")
    predictions.join(future, how="outer").to_csv(args.output / "forecast.csv", encoding="utf-8-sig")
    (args.output / "summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    draw(args.output, df, monthly, profiles, predictions, future, events)
    print(f"Сегменти: {len(df)}, місяці: {len(monthly)}, середня Q: {data['mean_q']:.2f}")
    print(f"Редакторські сигнали: {len(triage)}, місячні падіння: {len(events)}, профілі: {k}")
    for name, m in metrics.items():
        print(f"{name}: MAE={m['mae']:.2f}, RMSE={m['rmse']:.2f}")
    print(f"Результати: {args.output.resolve()}")


if __name__ == "__main__":
    main()
