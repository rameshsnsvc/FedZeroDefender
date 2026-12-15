"""Schema adaptation, client assignment and split-safe causal context."""

from pathlib import Path
import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mutual_info_score
from scipy.stats import rankdata
from types import SimpleNamespace

HOLD = ["webbruteforce", "webxss", "infiltration", "sqlinjection", "heartbleed"]


def key(x):
    return re.sub("[^a-z0-9]", "", str(x).lower())


def label(x):
    s = key(x)
    if s in ("0", "normal", "benign", "normaltraffic", "00", "benigntraffic"):
        return "benign"
    if "sqlinjection" in s:
        return "sqlinjection"
    if "xss" in s:
        return "webxss"
    if "bruteforce" in s and "web" in s:
        return "webbruteforce"
    if s == "infilteration":
        return "infiltration"
    return s


def demo(seed):
    r = np.random.default_rng(seed)
    a = np.repeat(
        ["benign", "hulk", "bot", "scan"] + HOLD, [900, 300, 250, 200] + [20] * 5
    )
    r.shuffle(a)
    x = r.normal(size=(len(a), 48))
    x[:, :20] += 4 * (a != "benign")[:, None]
    d = pd.DataFrame(x, columns=["f" + str(i) for i in range(48)])
    d["family"] = a
    d["src"] = r.integers(0, 8, len(a))
    d["time"] = np.arange(len(a))
    return d


def load(c):
    if not c.get("data"):
        return demo(c.get("data_seed", 42))
    p = Path(c["data"])
    files = sorted(p.rglob("*.csv")) if p.is_dir() else [p]
    if not files:
        raise ValueError("No CSV files")
    frames = []
    for f in files:
        d = pd.read_csv(f, encoding="latin1", low_memory=False)
        d.columns = [key(x) for x in d]
        d = d.loc[:, ~d.columns.duplicated()].rename(
            columns={key(k): key(v) for k, v in c.get("rename", {}).items()}
        )

        def find(names):
            return next((n for n in names if n in d), None)

        y = (
            key(c["label_column"])
            if c.get("label_column")
            else find(
                ["family", "attackcat", "attacktype", "type", "category", "label"]
            )
        )
        s = find(["src", "sourceip", "srcip", "ipsrc", "sourceaddress"])
        t = find(["time", "timestamp", "frametime", "stime", "ts"])
        if not y or y not in d:
            raise ValueError(f"Missing family column in {f}")
        if (not s or not t) and not c.get("single_flow"):
            raise ValueError(
                "Missing source/time. Supply rename map or explicitly enable single_flow for a separate experiment."
            )
        family = (
            d[y].fillna("normal").map(label) if y == "attackcat" else d[y].map(label)
        )
        if not c.get("single_flow"):
            src = d[s]
            tm = pd.to_numeric(d[t], errors="coerce")
            if tm.isna().any():
                tm = pd.to_datetime(
                    d[t],
                    format="mixed",
                    dayfirst=c.get("dayfirst", True),
                    utc=True,
                    errors="coerce",
                )
        else:
            src = np.arange(len(d))
            tm = src
        exclude = set(
            "family attackcat attacktype type category label src sourceip srcip ipsrc sourceaddress time timestamp frametime stime ts id flowid destinationip dstip ipdst attacklabel class".split()
            + [key(x) for x in c.get("exclude", [])]
        )
        exclude.add(y)
        for col in c.get("categorical", []):
            # Stable, fixed hashing for explicitly requested categorical fields.
            name = key(col)
            if name in exclude:
                raise ValueError("Cannot encode metadata or labels")
            bins = (
                pd.util.hash_pandas_object(d[name].astype(str), index=False).values % 16
            )
            for i in range(16):
                d[name + "bin" + str(i)] = (bins == i).astype("float32")
            exclude.add(name)
        x = (
            d.drop(columns=list(exclude), errors="ignore")
            .select_dtypes(include="number")
            .astype("float32")
        )
        x["family"] = family
        x["src"] = src
        x["time"] = tm
        frames.append(x.loc[d[y].notna() | (y == "attackcat")])
    d = (
        pd.concat(frames, join="inner", ignore_index=True)
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .drop_duplicates()
        .reset_index(drop=True)
    )
    if c.get("single_flow"):
        d = d.drop_duplicates(subset=d.columns.drop(["src", "time"])).reset_index(
            drop=True
        )
        d.src = np.arange(len(d))
    return d


def select(d, train, marked, c):
    cols = list(c.get("features") or d.columns.drop(["family", "src", "time"]))
    if c.get("hist_bounds"):
        import json, secrets

        bounds = json.loads(Path(c["hist_bounds"]).read_text())
        if set(bounds) & {"family", "src", "time"}:
            raise ValueError("Only feature bounds allowed")
        r = np.random.default_rng(secrets.randbits(128))
        # One joint release. Each fixed block contributes at most ten rows.
        noise = 10 * np.sqrt(len(bounds)) * c.get("hist_noise", 50)
        scores = []
        limits = []
        labels = np.where(
            np.isin(train, marked),
            1 + (d.family.to_numpy()[train] != "benign").astype(int),
            0,
        )
        for col, (l, h) in bounds.items():
            edges = np.linspace(l, h, 65)
            x = d[col].to_numpy()
            b = np.clip(np.digitize(x[train], edges) - 1, 0, 63)
            hist = np.zeros((64, 3))
            np.add.at(hist, (b, labels), 1)
            hist = np.maximum(0, np.rint(hist + r.normal(0, noise, hist.shape)))
            mass = hist.sum(1).cumsum()
            if not mass[-1]:
                continue
            lo, hi = np.searchsorted(mass, [0.001 * mass[-1], 0.999 * mass[-1]])
            table = hist[:, 1:]
            exp = table.sum(0) * table.sum(1)[:, None] / max(1, table.sum())
            ig = mutual_info_score(None, None, contingency=table) if table.sum() else 0
            scores.append(
                [col, ig, (((table - exp) ** 2) / np.maximum(exp, 1e-10)).sum()]
            )
            limits.append((edges[lo], edges[hi + 1]))
        tab = pd.DataFrame(scores, columns=["name", "ig", "chi2"])
        tab["rank"] = rankdata(-tab.ig) + rankdata(-tab.chi2)
        idx = tab.sort_values("rank", kind="stable").index[:40]
        if len(idx) != 40:
            raise ValueError("Need bounds for at least 40 numeric columns")
        return tab.name.loc[idx].tolist(), *np.array(limits)[idx].T, tab
    if c.get("public_scaler"):
        import json

        s = json.loads(Path(c["public_scaler"]).read_text())
        return s["columns"], np.array(s["low"]), np.array(s["high"]), None
    y = pd.factorize(d.family.iloc[marked])[0]
    scores = []
    limits = []
    for name in cols:
        x = d[name].to_numpy()
        lo, hi = np.quantile(x[train], [0.001, 0.999])
        if hi <= lo:
            continue
        b = np.clip((x[marked] - lo) * 32 / (hi - lo), 0, 31).astype(int)
        hist = np.zeros((32, y.max() + 1))
        np.add.at(hist, (b, y), 1)
        exp = hist.sum(0) * hist.sum(1)[:, None] / len(y)
        scores.append(
            [
                name,
                mutual_info_score(None, None, contingency=hist),
                (((hist - exp) ** 2) / np.maximum(exp, 1e-10)).sum(),
            ]
        )
        limits.append((lo, hi))
    tab = pd.DataFrame(scores, columns=["name", "ig", "chi2"])
    tab["rank"] = rankdata(-tab.ig) + rankdata(-tab.chi2)
    idx = tab.sort_values("rank", kind="stable").index[:40]
    if len(idx) < 40:
        raise ValueError(
            f"Need 40 usable numeric features, found {len(idx)}. Supply an aligned feature schema."
        )
    return tab.name.loc[idx].tolist(), *np.array(limits)[idx].T, tab


def context(d, group, block=False):
    # The preceding nine original positions are never filled from another silo.
    order = d.sort_values(["src", "time"], kind="stable").index.to_numpy()
    src = pd.factorize(d.src)[0][order]
    mat = np.full((len(d), 10), len(d), np.int32)
    if block:
        order = order[np.lexsort((group[order], src))]
        frame = pd.DataFrame(dict(src=pd.factorize(d.src)[0][order], g=group[order]))
        pos = frame.groupby(["src", "g"]).cumcount().to_numpy()
        bid = np.cumsum(pos % 10 == 0)
    else:
        bid = src
    for j in range(10):
        a = order[j:]
        b = order[: len(order) - j]
        valid = (bid[j:] == bid[: len(order) - j]) & (
            (group[a] == group[b]) | ((group[a] == -3) & (group[b] == -2))
        )
        mat[a[valid], 9 - j] = b[valid]
    blocks = np.empty(len(d), int)
    blocks[order] = bid
    return mat, blocks


def prepare(c, seed, out):
    d = load(c)
    r = np.random.default_rng(seed)
    k = c["clients"]
    y = d.family.to_numpy()
    hold = list(map(label, c.get("hold", HOLD)))
    if c.get("temporal"):
        if pd.api.types.is_numeric_dtype(d.time):
            raise ValueError("Temporal protocol needs parsed calendar timestamps")
        days = pd.to_datetime(d.time).dt.dayofweek.to_numpy()
        early = np.where(days <= 2)[0]
        late = np.where(days >= 3)[0]
        hold = sorted(set(y[late]) - set(y[early]))
        tr, val = train_test_split(
            early, test_size=0.125, stratify=y[early], random_state=seed
        )
        test = late[~np.isin(y[late], hold)]
    else:
        ids = np.where(~np.isin(y, hold))[0]
        trv, test = train_test_split(
            ids, test_size=0.2, stratify=y[ids], random_state=seed
        )
        tr, val = train_test_split(
            trv, test_size=0.125, stratify=y[trv], random_state=seed
        )
    zero = np.where(np.isin(y, hold))[0]
    if not hold or set(y[zero]) != set(hold) or "benign" in hold:
        raise ValueError("Check hold list against " + str(np.unique(y)))
    g = np.full(len(d), -3)
    g[test] = -2
    g[val] = -1
    for family in np.unique(y[tr]):
        rows = r.permutation(tr[y[tr] == family])
        g[rows] = r.choice(k, len(rows), p=r.dirichlet([c.get("alpha", 0.5)] * k))
    ids = [np.where(g == i)[0] for i in range(k)]
    if len(tr) < 2 * k:
        raise ValueError("Not enough training flows")
    for i in range(k):
        if len(ids[i]) < 2:
            donor = np.argmax(list(map(len, ids)))
            take = 2 - len(ids[i])
            g[ids[donor][:take]] = i
            ids[donor] = ids[donor][take:]
            ids[i] = np.where(g == i)[0]
    mark = np.zeros(len(d) + 1, bool)
    for a in ids:
        mark[
            r.choice(a, max(1, round(len(a) * c.get("fraction", 0.1))), replace=False)
        ] = True
    marked = np.flatnonzero(mark)
    cols, lo, hi, table = select(d, tr, marked, c)
    if set(cols) & {"src", "family", "time"}:
        raise ValueError("Metadata in features")
    if len(cols) != 40 or np.any(hi <= lo):
        raise ValueError("Invalid scaler")
    x = np.zeros((len(d) + 1, 40), np.float32)
    for j, col in enumerate(cols):
        x[:-1, j] = np.clip((d[col].values - lo[j]) / (hi[j] - lo[j]), 0, 1)
    ref = r.permutation(val[y[val] == "benign"])[: min(2000, len(val) // 5)]
    audit = r.permutation(np.setdiff1d(val, ref))[:10000]
    if len(np.unique(y[audit] == "benign")) != 2:
        raise ValueError("Audit set requires both classes")
    g[ref] = -4
    g[audit] = -5
    win, blocks = context(d, g, c.get("dp", False))
    known = sorted(set(y[tr]) - {"benign"})
    code = pd.Categorical(y, categories=known).codes.astype(int)
    np.savez_compressed(
        out / "partition.npz", group=g, labelled=mark[:-1], audit=audit, reference=ref
    )
    if table is not None:
        table.to_csv(out / "ranking.csv", index=False)
    import json

    (out / "scaler.json").write_text(
        json.dumps(dict(columns=cols, low=lo.tolist(), high=hi.tolist()))
    )
    pd.crosstab(g, y).to_csv(out / "distribution.csv")
    return SimpleNamespace(
        x=x,
        w=win,
        b=blocks,
        ids=ids,
        mark=mark,
        y=(y != "benign").astype("float32"),
        family=y,
        code=code,
        known=known,
        ref=ref,
        audit=audit,
        test=test,
        zero=zero,
        train=tr,
        cols=cols,
        hold=hold,
        g=g,
    )
