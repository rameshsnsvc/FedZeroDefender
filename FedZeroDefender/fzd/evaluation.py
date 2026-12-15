import pandas as pd
import numpy as np
from sklearn import metrics as M
from scipy.stats import wilcoxon
from pathlib import Path


def scores(y, p, threshold=0.5):
    pred = p > threshold
    tn, fp, fn, tp = M.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        accuracy=M.accuracy_score(y, pred),
        precision=M.precision_score(y, pred, zero_division=0),
        recall=tp / (tp + fn),
        specificity=tn / (tn + fp),
        fpr=fp / (tn + fp),
        fnr=fn / (fn + tp),
        macro_f1=M.f1_score(y, pred, average="macro"),
        weighted_f1=M.f1_score(y, pred, average="weighted"),
        auc=M.roc_auc_score(y, p),
        ap=M.average_precision_score(y, p),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )


def report(d, p, out, threshold=0.5):
    ids = np.r_[d.test, d.zero]
    y = d.y[ids]
    f = d.family[ids]
    np.savez_compressed(
        out / "predictions.npz", row=ids, family=f.astype(str), y=y, score=p
    )
    rows = {"known": scores(y[: len(d.test)], p[: len(d.test)], threshold)}
    for a in d.hold:
        keep = (f == "benign") | (f == a)
        rows[a] = scores(y[keep], p[keep], threshold)
    keep = (f == "benign") | np.isin(f, d.hold)
    rows["pooled"] = scores(y[keep], p[keep], threshold)
    frame = pd.DataFrame(rows).T
    frame.to_csv(out / "metrics.csv")
    return {
        **rows["known"],
        "macro_zadr": frame.loc[d.hold, "recall"].mean(),
        "micro_zadr": rows["pooled"]["recall"],
        "zero_macro_auc": frame.loc[d.hold, "auc"].mean(),
        "zero_macro_f1": frame.loc[d.hold, "macro_f1"].mean(),
    }


def summary(frame, out):
    from scipy.stats import t

    frame.to_csv(out / "runs.csv", index=False)
    rows = []
    tests = []
    for metric in [
        "accuracy",
        "macro_f1",
        "auc",
        "macro_zadr",
        "micro_zadr",
        "zero_macro_auc",
    ]:
        p = frame.pivot(index="seed", columns="method", values=metric)
        for name, v in p.items():
            x = v.dropna()
            n = len(x)
            ci = t.ppf(0.975, n - 1) * x.std() / np.sqrt(n) if n > 1 else np.nan
            rows.append(
                [name, metric, n, x.mean(), x.std(), x.mean() - ci, x.mean() + ci]
            )
            if "full" in p and name != "full":
                diff = (p.full - v).dropna()
                if len(diff) > 1:
                    nz = diff[diff != 0]
                    r = nz.abs().rank()
                    tests.append(
                        [
                            name,
                            metric,
                            len(diff),
                            wilcoxon(diff).pvalue if len(nz) else 1,
                            (r * np.sign(nz)).sum() / r.sum() if len(nz) else 0,
                        ]
                    )
    pd.DataFrame(
        rows, columns=["method", "metric", "runs", "mean", "sd", "ci_low", "ci_high"]
    ).to_csv(out / "summary.csv", index=False)
    if tests:
        a = pd.DataFrame(
            tests, columns=["method", "metric", "pairs", "p", "rank_biserial"]
        ).sort_values("p")
        a["holm"] = np.minimum(
            1, np.maximum.accumulate(a.p.values * np.arange(len(a), 0, -1))
        )
        a.to_csv(out / "paired.csv", index=False)


def plots(out, dpi=600):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(name):
        plt.tight_layout()
        for ext in ("pdf", "png"):
            plt.savefig(out / (name + "." + ext), dpi=dpi, bbox_inches="tight")
        plt.close()

    a = pd.read_csv(out / "metrics.csv", index_col=0)
    a.iloc[1:-1][["recall", "auc"]].plot.bar(
        figsize=(6, 3),
        rot=30,
        color=["#12766f", "#dd953b"],
        ylim=(0, 1.05),
        ylabel="Score",
    )
    save("families")
    v = np.load(out / "predictions.npz")
    m = ~np.isin(v["family"], a.index[1:-1])
    fig, ax = plt.subplots(1, 2, figsize=(7, 3))
    M.RocCurveDisplay.from_predictions(v["y"][m], v["score"][m], ax=ax[0])
    M.PrecisionRecallDisplay.from_predictions(v["y"][m], v["score"][m], ax=ax[1])
    save("curves")
    row = a.iloc[0]
    M.ConfusionMatrixDisplay(
        row[["tn", "fp", "fn", "tp"]].values.reshape(2, 2).astype(int),
        display_labels=["Benign", "Attack"],
    ).plot(cmap="Blues", colorbar=False)
    save("confusion")
    if (out / "rounds.csv").exists():
        df = pd.read_csv(out / "rounds.csv")
        for k in [
            "trust",
            "anomaly",
            "weight",
            "tau",
            "loss",
            "conditional_epsilon",
            "synthetic",
            "accepted",
            "critic",
            "generator",
            "bytes",
        ]:
            if k in df:
                df.pivot(index="round", columns="client", values=k).plot(
                    marker=".",
                    figsize=(6, 3),
                    legend=df.client.nunique() < 12,
                    ylabel=k.replace("_", " ").title(),
                    xlabel="Round",
                )
                save(k)
    if (out / "ranking.csv").exists():
        pd.read_csv(out / "ranking.csv").nsmallest(12, "rank").sort_values(
            "ig"
        ).plot.barh(x="name", y="ig", legend=False, xlabel="Information gain")
        save("features")
    pd.read_csv(out / "distribution.csv", index_col=0).plot.bar(
        stacked=True,
        figsize=(8, 4),
        xlabel="Client or evaluation split",
        ylabel="Flows",
    ).legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=7)
    save("distribution")
