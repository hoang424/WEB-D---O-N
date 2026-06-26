import json
import math
import os
import pickle
import re
import sys
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
WEB_PACKAGES = BASE_DIR / ".web_packages"
if WEB_PACKAGES.exists():
    sys.path.insert(0, str(WEB_PACKAGES))

try:
    import sklearn._loss._loss as cy_loss

    sys.modules.setdefault("_loss", cy_loss)
except Exception:
    pass

warnings.filterwarnings("ignore")

from Orange.classification import Model
from Orange.data import Table

COUNTRY_FILE = BASE_DIR / "thong_so_cac_quoc_gia_wc2026.csv"
TEST_FILE = BASE_DIR / "WC_2026_Test_Orange.csv"
NB_MODEL_FILE = BASE_DIR / "MODEL" / "Native bayer.pkcls"
GB_MODEL_FILE = BASE_DIR / "MODEL" / "gradient boosting.pkcls"
INDEX_FILE = BASE_DIR / "index.html"


def load_model(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


COUNTRIES = pd.read_csv(COUNTRY_FILE).set_index("National_Team")
TEMPLATE_DOMAIN = Table.from_file(str(TEST_FILE)).domain
NB_MODEL = load_model(NB_MODEL_FILE)
GB_MODEL = load_model(GB_MODEL_FILE)
CLASS_VALUES = list(NB_MODEL.domain.class_var.values)


def number(value, default=0.0):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def parse_formation(value):
    parts = [int(x) for x in re.findall(r"\d+", str(value))]
    if len(parts) < 3:
        raise ValueError("Sơ đồ phải có dạng như 4-3-3 hoặc 4-2-3-1.")
    defenders = parts[0]
    midfielders = parts[1]
    attacking_mids = sum(parts[2:-1]) if len(parts) > 3 else 0
    forwards = parts[-1]
    total = defenders + midfielders + attacking_mids + forwards
    if total != 10:
        raise ValueError(f"Sơ đồ {value} có {total} cầu thủ ngoài thủ môn, cần bằng 10.")
    attack = attacking_mids + forwards
    posture = 1 if defenders >= 5 else 3 if defenders <= 3 or attack >= 4 else 2
    return {
        "Defenders": float(defenders),
        "Midfielders": float(midfielders),
        "Attacking_Mids": float(attacking_mids),
        "Forwards": float(forwards),
        "Style_Ratio": float((defenders + midfielders) / max(attack, 1)),
        "Tactical_Posture": float(posture),
    }


def team_stats(name):
    if name not in COUNTRIES.index:
        raise ValueError(f"Không tìm thấy quốc gia: {name}")
    return COUNTRIES.loc[name].to_dict()


def build_row(home_team, away_team, home_formation, away_formation):
    home = team_stats(home_team)
    away = team_stats(away_team)
    home_form = parse_formation(home_formation)
    away_form = parse_formation(away_formation)

    row = {
        "league": "INT-World Cup",
        "season": "2026",
        "week": 1,
        "day": "",
        "date": "",
        "time": "",
        "home_team": home_team,
        "score": "",
        "away_team": away_team,
        "attendance": math.nan,
        "venue": "Neutral Site",
        "referee": "",
        "match_report": "",
        "notes": "",
        "game_id": "web-input",
        "home_score": math.nan,
        "away_score": math.nan,
        "result": math.nan,
        "round": "Prediction",
        "btts": "",
        "Home_url_Prev": "",
        "Away_url_Prev": "",
        "url_Diff_Prev": 0.0,
    }

    for col in COUNTRIES.columns:
        row[f"Home_{col}_Prev"] = number(home.get(col))
        row[f"Away_{col}_Prev"] = number(away.get(col))
        row[f"{col}_Diff_Prev"] = row[f"Home_{col}_Prev"] - row[f"Away_{col}_Prev"]

    for key, value in home_form.items():
        row[f"Home_{key}_Prev"] = value
    for key, value in away_form.items():
        row[f"Away_{key}_Prev"] = value
    for key in home_form:
        row[f"{key}_Diff_Prev"] = row[f"Home_{key}_Prev"] - row[f"Away_{key}_Prev"]

    row["Tactical_Posture_Diff_Prev"] = (
        row["Home_Tactical_Posture_Prev"] - row["Away_Tactical_Posture_Prev"]
    )
    row["Tactical_Matchup_Prev"] = (
        row["Home_Tactical_Posture_Prev"] * 10 + row["Away_Tactical_Posture_Prev"]
    )
    row["Tactical_Sum_Posture_Prev"] = (
        row["Home_Tactical_Posture_Prev"] + row["Away_Tactical_Posture_Prev"]
    )
    return row


def table_from_row(row):
    values = []
    for variable in TEMPLATE_DOMAIN.variables + TEMPLATE_DOMAIN.metas:
        values.append(row.get(variable.name, math.nan))
    return Table.from_list(TEMPLATE_DOMAIN, [values])


def model_probs(model, source_table):
    model_table = source_table.transform(model.domain)
    _, probs = model(model_table, Model.ValueProbs)
    return {label: float(probs[0][idx]) for idx, label in enumerate(CLASS_VALUES)}


def text_label(label):
    return {"1": "Chủ nhà thắng", "0": "Hòa", "-1": "Khách thắng"}[str(label)]


def final_decision(row, nb_probs, gb_probs):
    p_nb = np.array([nb_probs["0"], nb_probs["1"], nb_probs["-1"]], dtype=float)
    p_gb = np.array([gb_probs["0"], gb_probs["1"], gb_probs["-1"]], dtype=float)
    p_final = 0.76 * p_gb + 0.24 * ((1.0 - 0.56) * p_nb + 0.56 * np.array([1 / 3] * 3))
    reasons = []

    elo_diff = float(row.get("Elo_Diff_Prev", 0.0))
    if elo_diff > 175.0:
        p_final[1] += 0.09
        p_final[2] -= 0.09
        reasons.append("Elo chủ nhà vượt trội")
    elif elo_diff < -175.0:
        p_final[2] += 0.09
        p_final[1] -= 0.09
        reasons.append("Elo khách vượt trội")

    home_attack = float(row.get("Home_Attacking_Mids_Prev", 0)) + float(row.get("Home_Forwards_Prev", 0))
    away_attack = float(row.get("Away_Attacking_Mids_Prev", 0)) + float(row.get("Away_Forwards_Prev", 0))
    home_def = float(row.get("Home_Defenders_Prev", 4))
    away_def = float(row.get("Away_Defenders_Prev", 4))
    home_defending = (home_def >= 5.0 or home_attack <= 1.0 or elo_diff < -157.0) and not (elo_diff > 157.0)
    away_defending = (away_def >= 5.0 or away_attack <= 1.0 or elo_diff > 157.0) and not (elo_diff < -157.0)

    block_breakers = ["France", "Norway", "Germany", "Argentina"]
    block_victims = ["Spain", "Portugal", "Uruguay", "Belgium", "Brazil"]

    if home_defending and not away_defending:
        factor = 0.23 if row["away_team"] in block_breakers else 1.94 if row["away_team"] in block_victims else 1.0
        p_final[0] += 0.06 * factor
        p_final[2] -= 0.09 * factor
        p_final[1] += 0.03 * factor
        reasons.append("Chủ nhà tử thủ")
    elif away_defending and not home_defending:
        factor = 0.23 if row["home_team"] in block_breakers else 1.94 if row["home_team"] in block_victims else 1.0
        p_final[0] += 0.06 * factor
        p_final[1] -= 0.09 * factor
        p_final[2] += 0.03 * factor
        reasons.append("Khách tử thủ")

    age_diff = float(row.get("Age_Diff_Prev", 0.0))
    if age_diff > 1.3 and float(row.get("Home_Age_Prev", 26.0)) > 28.5:
        p_final[1] -= 0.06
        p_final[2] += 0.03
        p_final[0] += 0.03
        reasons.append("Chủ nhà xuống sức")
    elif age_diff < -1.3 and float(row.get("Away_Age_Prev", 26.0)) > 28.5:
        p_final[2] -= 0.06
        p_final[1] += 0.03
        p_final[0] += 0.03
        reasons.append("Khách xuống sức")

    p_final = np.clip(p_final, 0.001, 0.999)
    p_final = p_final / np.sum(p_final)
    labels = ["0", "1", "-1"]
    pred = labels[int(np.argmax(p_final))]
    return {
        "prediction": pred,
        "prediction_text": text_label(pred),
        "probabilities": {"0": float(p_final[0]), "1": float(p_final[1]), "-1": float(p_final[2])},
        "reason": ", ".join(reasons) if reasons else "Bình thường",
    }


def predict(payload):
    if payload["home_team"] == payload["away_team"]:
        raise ValueError("Hai đội phải khác nhau.")
    row = build_row(
        payload["home_team"],
        payload["away_team"],
        payload["home_formation"],
        payload["away_formation"],
    )
    source_table = table_from_row(row)
    nb_probs = model_probs(NB_MODEL, source_table)
    gb_probs = model_probs(GB_MODEL, source_table)
    nb_pred = max(nb_probs, key=nb_probs.get)
    gb_pred = max(gb_probs, key=gb_probs.get)
    return {
        "match": {
            "home_team": payload["home_team"],
            "away_team": payload["away_team"],
            "home_formation": payload["home_formation"],
            "away_formation": payload["away_formation"],
        },
        "naive_bayes": {
            "prediction": nb_pred,
            "prediction_text": text_label(nb_pred),
            "probabilities": nb_probs,
        },
        "gradient_boosting": {
            "prediction": gb_pred,
            "prediction_text": text_label(gb_pred),
            "probabilities": gb_probs,
        },
        "final_decision": final_decision(row, nb_probs, gb_probs),
        "features": {
            "Home_Elo_Prev": row["Home_Elo_Prev"],
            "Away_Elo_Prev": row["Away_Elo_Prev"],
            "Elo_Diff_Prev": row["Elo_Diff_Prev"],
            "Home_Defenders_Prev": row["Home_Defenders_Prev"],
            "Away_Defenders_Prev": row["Away_Defenders_Prev"],
            "Home_Attacking_Mids_Prev": row["Home_Attacking_Mids_Prev"],
            "Away_Attacking_Mids_Prev": row["Away_Attacking_Mids_Prev"],
            "Home_Forwards_Prev": row["Home_Forwards_Prev"],
            "Away_Forwards_Prev": row["Away_Forwards_Prev"],
        },
    }


class Handler(BaseHTTPRequestHandler):
    def send_data(self, status, content_type, data):
        if isinstance(data, str):
            data = data.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, data):
        self.send_data(status, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False))

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self.send_data(200, "text/html; charset=utf-8", INDEX_FILE.read_text(encoding="utf-8"))
        elif path == "/api/meta":
            details = {}
            for name, row in COUNTRIES.iterrows():
                details[name] = {
                    "Elo": float(row.get("Elo", 1500)),
                    "Cohesion": float(row.get("Cohesion", 0)),
                    "Experience": float(row.get("Experience", 150))
                }
            self.send_json(200, {
                "teams": sorted(COUNTRIES.index.tolist()),
                "details": details
            })
        else:
            self.send_json(404, {"error": "Không tìm thấy đường dẫn."})

    def do_POST(self):
        try:
            if urlparse(self.path).path != "/api/predict":
                self.send_json(404, {"error": "Không tìm thấy đường dẫn."})
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            self.send_json(200, predict(payload))
        except Exception as exc:
            self.send_json(400, {"error": str(exc)})

    def log_message(self, fmt, *args):
        print(fmt % args)


def main():
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Web server: http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
