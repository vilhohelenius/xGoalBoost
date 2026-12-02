"""Korjauskertoimet ja Game Score (ei koneoppimista).

  score/venue : paino, joka tasoittaa pelitilanteen (maaliero) ja kotiedun vaikutuksen 5v5-pelissä
  flurry      : saman hyökkäyssarjan (reboundit) laukaukset diskontataan todennäköisyydellä, ettei maalia vielä syntynyt
  season      : kausikohtainen toteutunut/ennustettu -suhde (vanhat kaudet kirjattu eri tavalla)
  game score  : Dom Luszczyszyn, https://hockey-graphs.com/2016/07/13/measuring-single-game-productivity-an-introduction-to-game-score/

Tuottaa nhl_pbp/adjustments.json. Ajo: .venv/bin/python nhl_pbp/adjust.py   (lukee data/pbp ja data/history/pbp)
"""
import json
import os
import pathlib

import numpy as np
import pandas as pd

import features
import outcomes

DATA = os.environ.get("XG_DATA", "data")
HERE = pathlib.Path(__file__).resolve().parent
ATTEMPTS = features.SHOT_EVENTS | {"blocked-shot"}
FACTOR_SEASONS = (2023, 2024, 2025)

SKATER_GS = {"goals": 0.75, "a1": 0.7, "a2": 0.55, "sog": 0.075, "blocks": 0.05, "pen_drawn": 0.15, "pen_taken": -0.15,
             "fo_won": 0.01, "fo_lost": -0.01, "cf5": 0.05, "ca5": -0.05, "gf5": 0.15, "ga5": -0.15}
GOALIE_GS = {"goals_against": -0.75, "saves": 0.1}


def game_score(df, weights=SKATER_GS):
    """df: yksi rivi / pelaaja / ottelu, sarakkeet weights-avaimina. Puuttuva sarake = virhe, ei hiljaista nollaa."""
    return sum(df[c] * w for c, w in weights.items())


def flurry_xg(shots, xg):
    """shots: features.build-järjestyksessä. Sarja jatkuu, kun rivi on rebound. Sarjan summa on aina <= 1."""
    out, no_goal, prev = np.zeros(len(shots)), 1.0, None
    for i, (gid, team, reb, p) in enumerate(zip(shots.gameId, shots.teamId, shots.rebound, np.asarray(xg))):
        if not (reb and prev == (gid, team)):
            no_goal = 1.0
        out[i] = no_goal * p
        no_goal *= 1 - p
        prev = (gid, team)
    return out


def attempts_5v5(d):
    """(eventId, koti?, ampujan maaliero [-3, 3], torjuttu?) jokaisesta 5v5-laukausyrityksestä."""
    home = d["homeTeam"]["id"]
    hs = as_ = 0
    for p in sorted(d["plays"], key=lambda p: p["sortOrder"]):
        typ, det = p["typeDescKey"], p.get("details", {})
        if typ in ATTEMPTS and p.get("situationCode") == "1551" and p["periodDescriptor"]["periodType"] != "SO":
            is_home = det["eventOwnerTeamId"] == home       # torjutussakin omistaja on ampuva joukkue
            diff = (hs - as_) * (1 if is_home else -1)
            yield p["eventId"], int(is_home), int(np.clip(diff, -3, 3)), int(typ == "blocked-shot")
        if typ == "goal":
            hs, as_ = det.get("homeScore", hs), det.get("awayScore", as_)


def factors(tot):
    """tot: Series indeksillä (home, diff). Paino = tilanteen (molempien joukkueiden) keskiarvo / oma summa."""
    return {f"{h}|{d}": round(float((v + tot[(1 - h, -d)]) / (2 * v)), 4) for (h, d), v in tot.items()}


def weight(adj, metric, is_home, score_diff):
    """adj = adjustments.json; metric = 'xg' | 'corsi' | 'fenwick'."""
    return adj["score_venue"][metric][f"{int(is_home)}|{int(np.clip(score_diff, -3, 3))}"]


def season_files(y):
    return sorted(f for base in (DATA, f"{DATA}/history") for f in pathlib.Path(f"{base}/pbp").glob(f"{y}02*.json"))


def main():
    att, calib = [], {}
    years = sorted({int(f.stem[:4]) for base in (DATA, f"{DATA}/history") for f in pathlib.Path(f"{base}/pbp").glob("*.json")})
    for y in years:
        games = [json.loads(f.read_text()) for f in season_files(y)]
        shots = pd.DataFrame([r for d in games for r in features.game_shots(d)])
        pred = outcomes.predict(shots)
        if y in FACTOR_SEASONS:                  # kausille 2023-25 rehellisempi OOF-xG
            oof = pd.read_parquet(f"{DATA}/oof_skater.parquet").rename(columns={"xg": "oof"})
            pred = pred.merge(oof, on=["gameId", "eventId"], how="left")
            pred["xg"] = pred.oof.fillna(pred.xg)
            xg = dict(zip(zip(pred.gameId, pred.eventId), pred.xg))
            att += [(h, diff, 1, 1 - blocked, xg.get((d["id"], e), 0.0))
                    for d in games for e, h, diff, blocked in attempts_5v5(d)]
        lab = [r for d in games for r in outcomes.game_labels(d, shots[shots.gameId == d["id"]])]
        act = pd.Series([r[2] for r in lab]).value_counts()
        calib[f"{y}{y + 1}"] = {"games": len(games), "goal": shots.goal.sum() / pred.xg.sum(),
                                "on_goal": shots.onGoal.sum() / pred.x_on_goal.sum(),
                                **{c: act.get(c, 0) / pred[f"x_{c}"].sum() for c in outcomes.CLASSES}}
        calib[f"{y}{y + 1}"] = {k: round(float(v), 3) for k, v in calib[f"{y}{y + 1}"].items()}
        print(y, calib[f"{y}{y + 1}"], flush=True)

    a = pd.DataFrame(att, columns=["home", "diff", "corsi", "fenwick", "xg"]).groupby(["home", "diff"]).sum()
    out = {"score_venue": {m: factors(a[m]) for m in ("xg", "corsi", "fenwick")}, "season_calibration": calib,
           "game_score": {"skater": SKATER_GS, "goalie": GOALIE_GS}}
    (HERE / "adjustments.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["score_venue"]["corsi"]))


def demo():
    s = pd.DataFrame({"gameId": [1, 1, 1], "teamId": [5, 5, 5], "rebound": [0, 1, 0]})
    assert np.allclose(flurry_xg(s, [0.5, 0.5, 0.2]), [0.5, 0.25, 0.2])
    tot = pd.Series({(1, 1): 40.0, (0, -1): 60.0})
    f = factors(tot)
    assert np.isclose(40 * f["1|1"], 60 * f["0|-1"], rtol=1e-3)         # korjauksen jälkeen tasan


if __name__ == "__main__":
    demo()
    main()
