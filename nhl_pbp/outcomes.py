"""Laukauksen lopputulosmallit (MoneyPuckin xRebound, xFreeze jne.), samat piirteet kuin xG-mallissa.

  outcome : P(lopputulos | ei maalia): rebound, froze, stopped, cont_in, cont_out  -> kerrottuna (1 - xG)
  ongoal  : P(laukaus menee maalia kohti)                                          -> xShotsOnGoal
  rebxg   : E[reboundin xG | alkuperäinen laukaus]                                 -> created xG

Lopputulos päätellään laukausta seuraavasta tapahtumasta. Ero MoneyPuckiin: freeze ilman 1 s rajaa (NHL kirjaa
katkon 1-3 s myöhässä), ja "peli jatkui" ei tarkista pelaajavaihtoja (vaihtodata puuttuu).

Ajo: .venv/bin/python nhl_pbp/outcomes.py   (vaatii nhl_shots.parquet ja oof_skater.parquet)
"""
import json
import os
import pathlib

import numpy as np
import pandas as pd

from features import CATEGORICAL, FEATURES, SHOT_EVENTS, _sec

DATA = os.environ.get("XG_DATA", "data")
HERE = pathlib.Path(__file__).resolve().parent
CLASSES = ["rebound", "froze", "stopped", "cont_in", "cont_out"]
BLUE_LINE_X = 25


def label(plays, i, flip):
    """Ei-maaliin päättyneen laukauksen plays[i] lopputulos. flip kääntää koordinaatit ampujan hyökkäyssuuntaan."""
    shot = plays[i]
    team, t0 = shot["details"]["eventOwnerTeamId"], _sec(shot["timeInPeriod"])
    for p in plays[i + 1:]:
        typ, det = p["typeDescKey"], p.get("details", {})
        if p["periodDescriptor"]["number"] != shot["periodDescriptor"]["number"] or typ in ("period-end", "faceoff"):
            return "stopped"
        if typ == "stoppage":
            return "froze" if det.get("reason") == "goalie-stopped-after-sog" else "stopped"
        if typ in SHOT_EVENTS and det.get("eventOwnerTeamId") == team and _sec(p["timeInPeriod"]) - t0 <= 3:
            return "rebound"
        if "xCoord" in det:
            return "cont_in" if det["xCoord"] * flip > BLUE_LINE_X else "cont_out"
    return "stopped"


def game_labels(d, shots):
    """shots: tämän pelin rivit features.game_shots-muodossa. Palauttaa eventId, outcome, nextShotId (rebound)."""
    plays = sorted(d["plays"], key=lambda p: p["sortOrder"])
    pos = {p["eventId"]: i for i, p in enumerate(plays)}
    out = []
    for r in shots.itertuples():
        if r.goal:
            continue
        i = pos[r.eventId]
        flip = 1 if plays[i]["details"]["xCoord"] == r.x else -1
        o, nxt = label(plays, i, flip), None
        if o == "rebound":
            nxt = next(p["eventId"] for p in plays[i + 1:] if p["typeDescKey"] in SHOT_EVENTS)
        out.append((d["id"], r.eventId, o, nxt))
    return out


def matrix(d, cats):
    x = d[FEATURES].copy()
    for c in CATEGORICAL:
        x[c] = pd.Categorical(x[c], categories=cats[c])
    return x


def predict(shots):
    """Laukausrivit (features.build) -> DataFrame: xg, x_on_goal, x_<lopputulos>, x_reb_xg, created_xg."""
    from xgboost import XGBClassifier, XGBRegressor

    cats = json.loads((HERE / "model_meta.json").read_text())["categories"]
    x = matrix(shots, cats)

    def load(cls, name):
        m = cls(enable_categorical=True)
        m.load_model(HERE / f"model_{name}.json")
        return m

    res = shots[["gameId", "eventId"]].copy()
    res["xg"] = load(XGBClassifier, "skater").predict_proba(x)[:, 1]
    res["x_on_goal"] = load(XGBClassifier, "ongoal").predict_proba(x)[:, 1]
    p = load(XGBClassifier, "outcome").predict_proba(x) * (1 - res.xg.to_numpy())[:, None]
    for k, c in enumerate(CLASSES):
        res[f"x_{c}"] = p[:, k]
    res["x_reb_xg"] = res.x_rebound * load(XGBRegressor, "rebxg").predict(x).clip(0, 1)
    # created xG: rebound-laukauksesta ei krediittiä, tilalle odotettu rebound-xG
    res["created_xg"] = res.xg * (shots.rebound.to_numpy() == 0) + res.x_reb_xg
    return res


def train():
    from sklearn.metrics import log_loss, roc_auc_score
    from xgboost import XGBClassifier, XGBRegressor

    shots = pd.read_parquet(f"{DATA}/nhl_shots.parquet")
    cats = json.loads((HERE / "model_meta.json").read_text())["categories"]
    rows = []
    for gid, g in shots.groupby("gameId"):
        rows += game_labels(json.loads(pathlib.Path(f"{DATA}/pbp/{gid}.json").read_text()), g)
    lab = pd.DataFrame(rows, columns=["gameId", "eventId", "outcome", "nextId"])
    oof_xg = pd.read_parquet(f"{DATA}/oof_skater.parquet")
    d = shots.merge(lab, on=["gameId", "eventId"], how="left")
    d = d.merge(oof_xg.rename(columns={"eventId": "nextId", "xg": "next_xg"}), on=["gameId", "nextId"], how="left")
    print(d.outcome.value_counts(normalize=True).round(4).to_string())

    common = dict(learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.7, min_child_weight=50,
                  reg_lambda=5, tree_method="hist", enable_categorical=True, n_jobs=-1)
    non_goal = d[d.outcome.notna()]
    jobs = {
        "outcome": (non_goal, non_goal.outcome.map(CLASSES.index), lambda: XGBClassifier(n_estimators=300, **common)),
        "ongoal": (d, d.onGoal, lambda: XGBClassifier(n_estimators=300, **common)),
        "rebxg": (d[d.next_xg.notna()], d.next_xg.dropna(), lambda: XGBRegressor(n_estimators=200, **common)),
    }
    for name, (part, y, make) in jobs.items():
        x = matrix(part, cats)
        oof = np.zeros((len(part), len(CLASSES))) if name == "outcome" else np.zeros(len(part))
        for s in sorted(part.season.unique()):
            tr, te = (part.season != s).to_numpy(), (part.season == s).to_numpy()
            m = make().fit(x[tr], y[tr])
            if name == "outcome":
                oof[te] = m.predict_proba(x[te])
            elif name == "ongoal":
                oof[te] = m.predict_proba(x[te])[:, 1]
            else:
                oof[te] = m.predict(x[te])
        yv = y.to_numpy()
        if name == "outcome":
            base = np.tile(np.bincount(yv) / len(yv), (len(yv), 1))
            print(f"\noutcome logloss {log_loss(yv, oof):.4f} (vakioennuste {log_loss(yv, base):.4f})")
            for k, c in enumerate(CLASSES):
                top = oof[:, k] >= np.quantile(oof[:, k], 0.9)
                print(f"  {c:9s} AUC {roc_auc_score(yv == k, oof[:, k]):.3f} | osuus {np.mean(yv == k):.3f} ennuste {oof[:, k].mean():.3f}"
                      f" | ylin desiili: toteutunut {np.mean(yv[top] == k):.3f} ennuste {oof[top, k].mean():.3f}")
        elif name == "ongoal":
            print(f"ongoal AUC {roc_auc_score(yv, oof):.3f} logloss {log_loss(yv, oof):.4f} (vakio {log_loss(yv, np.full(len(yv), yv.mean())):.4f})")
        else:
            print(f"rebxg R2 {1 - np.mean((yv - oof) ** 2) / np.var(yv):.3f} | keskiarvo {yv.mean():.3f} ennuste {oof.mean():.3f}")
        make().fit(x, y).save_model(HERE / f"model_{name}.json")

    res = predict(shots)
    assert np.allclose(res.xg + res[[f"x_{c}" for c in CLASSES]].sum(axis=1), 1, atol=1e-4)
    print(f"\nsumma created_xg / summa xG = {res.created_xg.sum() / res.xg.sum():.3f}")


def demo():
    def ev(typ, t, **det):
        return {"typeDescKey": typ, "timeInPeriod": t, "periodDescriptor": {"number": 1}, "details": det}

    shot = ev("shot-on-goal", "01:00", eventOwnerTeamId=1, xCoord=70)
    assert label([shot, ev("shot-on-goal", "01:02", eventOwnerTeamId=1, xCoord=80)], 0, 1) == "rebound"
    assert label([shot, ev("stoppage", "01:01", reason="goalie-stopped-after-sog")], 0, 1) == "froze"
    assert label([shot, ev("stoppage", "01:01", reason="puck-in-netting")], 0, 1) == "stopped"
    assert label([shot, ev("hit", "01:05", xCoord=60)], 0, 1) == "cont_in"
    assert label([shot, ev("hit", "01:05", xCoord=60)], 0, -1) == "cont_out"


if __name__ == "__main__":
    demo()
    train()
