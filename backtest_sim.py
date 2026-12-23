"""
sim_engine.py のモデルが実際の結果をどれだけ当てられているかを測るバックテスト。

パラメータを変えたときに「本当に正確になったか」を数字で比べるための物差し。

データ源:
  - Google Sheets の throw_logs（投げる前の配置・狙った番号・投擲結果・倒れた番号・得点）
  - Google Sheets の match_logs（試合の勝敗）
  - Postgres の throw_logs（アプリが成功率の計算に使う、プレイヤーごとの過去データ）

2つのバックテストを行う:
  1. 投擲結果（デフォルト）
     投げる前の盤面から、モデルが出す「成功／得点あり失敗／ガシャ／完全ミス」の
     確率を計算し、実際の結果と比べる（多クラスBrierスコア・対数損失・
     キャリブレーション表）。期待得点と実際の得点も比べる。
  2. 勝率（--win を付けたとき）
     実際に選んだ番号を狙った場合の勝率をシミュレーションで計算し、その試合の
     実際の勝敗と比べる。

リーク対策: get_success_rate に渡す過去データは、そのプレイヤーの「その投擲より前」
（タイムスタンプが10秒以上前）の行だけに絞る。アプリが実際にその時点で持っていた
データに近い条件で予測させるため。
ただし BASE_RATE や _other_rate_for などの定数は、ここで評価するのと同じ throw_logs
から作っているため、その部分は「学習に使ったデータでの評価」になっていることに注意
（絶対値よりも、パラメータを変えたときの前後比較に使う）。

kota（実験者）の投擲もデフォルトで含める（モデルの調整・検証には実際の投擲データとして
使ってよい。評価実験の被験者としての集計ではないため）。被験者だけで見たいときは
--exclude-kota を付ける。

使い方:
  python backtest_sim.py
  python backtest_sim.py --win --n-sim 300
  python backtest_sim.py --csv backtest_result.csv
  python backtest_sim.py --save-data snap.pkl   # データを保存し、以降 --data snap.pkl で同じデータで比べる
  ※保存したデータには被験者の投擲記録が入るので、リポジトリやOneDriveの外に置くこと
"""
import argparse
import json
import math
import os
import pickle
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta

import pandas as pd

import sim_engine as se

CLASSES = ["成功", "得点あり失敗", "ガシャ（複数本倒れた）", "完全ミス"]
CLASS_SHORT = {"成功": "成功", "得点あり失敗": "単発", "ガシャ（複数本倒れた）": "ガシャ", "完全ミス": "ミス"}
LEAK_MARGIN = timedelta(seconds=10)
PG_COLS = ["dist", "target_no", "is_success", *se.DIRS, "player", "timestamp"]


# ---------------------------------------------------------------- データ読み込み
def load_data():
    import gspread
    import psycopg2
    import psycopg2.extras
    import toml
    from google.oauth2.service_account import Credentials

    here = os.path.dirname(os.path.abspath(__file__))
    secrets = toml.load(os.path.join(here, ".streamlit", "secrets.toml"))
    creds = Credentials.from_service_account_info(
        dict(secrets["gcp_service_account"]),
        scopes=["https://www.googleapis.com/auth/spreadsheets"],
    )
    sh = gspread.authorize(creds).open_by_key(secrets["gsheets"]["sheet_id"])
    throws = sh.worksheet("throw_logs").get_all_records()
    matches = sh.worksheet("match_logs").get_all_records()

    url = secrets["connections"]["sql"]["url"].replace("postgresql+psycopg2://", "postgresql://")
    conn = psycopg2.connect(url)
    try:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute("SELECT * FROM throw_logs ORDER BY id")
        pg = pd.DataFrame([dict(r) for r in cur.fetchall()])
    finally:
        conn.close()
    return throws, matches, pg


def parse_coords(v):
    if not v:
        return None
    try:
        d = json.loads(v)
    except Exception:
        return None
    if not isinstance(d, dict) or not d:
        return None
    return {int(k): (float(xy[0]), float(xy[1])) for k, xy in d.items() if xy is not None}


def parse_fallen(v):
    if v in ("", None):
        return []
    return [int(x) for x in str(v).split("・") if x.strip()]


def is_opening_break(coords):
    """初手ブレイク（公式の初期配置のまま12本が固まっている盤面）かどうか"""
    if coords is None or len(coords) < 12:
        return False
    pts = list(coords.values())
    return max(math.hypot(a[0] - b[0], a[1] - b[1]) for a in pts for b in pts) < 0.5


def actual_points(result, target, fallen):
    if result == "成功":
        return target
    if result == "得点あり失敗":
        return fallen[0] if len(fallen) == 1 else (len(fallen) if fallen else None)
    if result == "ガシャ（複数本倒れた）":
        return len(fallen) if fallen else None
    return 0


# ---------------------------------------------------------------- 1投ごとの予測
def predict_throw(target, coords, df_hist):
    """sim_engine と同じ式で、1投の結果の確率を返す。
    シミュレーション内（_simulate_candidate_chunk）と同じく、巻き込み候補が
    0本のときの「得点あり失敗」側は0点になるので、ここでは完全ミスに含める"""
    obs, close_count, near_count, has_rear = se.get_obstacle_info(target, coords)
    d = max(3.0, min(10.0, round(coords[target][1] / 0.5) * 0.5))
    dir_count = df_hist[se.DIRS].sum(axis=1) if len(df_hist) else None
    rate = se.get_success_rate(d, obs, df_hist, close_count, near_count, dir_count=dir_count)
    flag_count = sum(obs.values())
    other = se._other_rate_for(flag_count, has_rear)
    cands, _ = se._collateral_candidates(target, coords)
    p_other = (1 - rate) * other
    if cands:
        gp = se._gasha_prob_for_candidate_count(se._near_candidate_count(target, coords))
        probs = {"成功": rate, "得点あり失敗": p_other * (1 - gp),
                 "ガシャ（複数本倒れた）": p_other * gp, "完全ミス": (1 - rate) * (1 - other)}
        w, total = se._gasha_count_weights_for(coords)
        max_k = len(cands) + 1
        gasha_mean = sum(min(k, max_k) * v for k, v in w.items()) / total
    else:
        probs = {"成功": rate, "得点あり失敗": 0.0, "ガシャ（複数本倒れた）": 0.0, "完全ミス": 1 - rate}
        gasha_mean = None
    exp_pts = rate * target + p_other * se._expected_partial_hit_value(target, coords)
    return {
        "probs": probs, "dist": d, "flag_count": flag_count, "has_rear": has_rear,
        "close_count": close_count, "near_count": near_count, "n_cands": len(cands),
        "cands": set(cands), "exp_pts": exp_pts, "gasha_mean": gasha_mean,
    }


# ---------------------------------------------------------------- 評価指標
def brier(probs, actual):
    return sum((probs[c] - (1.0 if c == actual else 0.0)) ** 2 for c in CLASSES)


def logloss(probs, actual):
    return -math.log(max(probs[actual], 1e-6))


def calib_table(pairs, title, bins=10):
    """pairs: [(予測確率, 実際に起きたか0/1)]"""
    print(f"\n  {title}")
    print(f"    {'予測確率の範囲':<14}{'件数':>6}{'予測平均':>10}{'実際':>10}{'差':>8}")
    buckets = defaultdict(list)
    for p, y in pairs:
        buckets[min(int(p * bins), bins - 1)].append((p, y))
    for b in sorted(buckets):
        items = buckets[b]
        mp = sum(p for p, _ in items) / len(items)
        my = sum(y for _, y in items) / len(items)
        lo, hi = b / bins, (b + 1) / bins
        print(f"    {lo:.1f}〜{hi:.1f}      {len(items):>6}{mp:>10.3f}{my:>10.3f}{my - mp:>+8.3f}")


def summarize_group(rows, base_probs):
    n = len(rows)
    b = sum(r["brier"] for r in rows) / n
    bb = sum(brier(base_probs, r["actual"]) for r in rows) / n
    ll = sum(r["logloss"] for r in rows) / n
    skill = 1 - b / bb if bb > 0 else float("nan")
    return n, b, bb, skill, ll


# ---------------------------------------------------------------- 勝率（並列実行用）
def _win_task(args):
    i, seed, target, my_score, my_miss, opp_score, opp_miss, coords, df_hist, n_sim = args
    random.seed(seed)
    wins = se._simulate_candidate_chunk(
        target, my_score, my_miss, [{"score": opp_score, "miss": opp_miss}], coords, df_hist, n_sim)
    return i, wins / n_sim


# ---------------------------------------------------------------- メイン
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--win", action="store_true", help="勝率のバックテストも行う（時間がかかる）")
    ap.add_argument("--n-sim", type=int, default=300, help="勝率計算の1投あたりの試行回数（デフォルト300）")
    ap.add_argument("--exclude-kota", action="store_true", help="実験者kotaの投擲を除く（被験者だけで見るとき）")
    ap.add_argument("--csv", help="1投ごとの予測と結果をCSVに書き出す")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-data", help="読み込んだデータをこのファイル（pickle）に保存する（比較用に同じデータを使い回すため）")
    ap.add_argument("--data", help="--save-dataで保存したデータを読み込む（Sheets/Postgresに接続しない）")
    args = ap.parse_args()

    print("データを読み込み中...", flush=True)
    if args.data:
        with open(args.data, "rb") as f:
            throws, matches, pg = pickle.load(f)
    else:
        throws, matches, pg = load_data()
    if args.save_data:
        with open(args.save_data, "wb") as f:
            pickle.dump((throws, matches, pg), f)
    pg["ts"] = pd.to_datetime(pg["timestamp"], errors="coerce")
    for c in se.DIRS:
        pg[c] = pg[c].fillna(0).astype(int)
    pg_by_player = {p: g for p, g in pg.groupby("player")}

    for m in matches:
        m["ts"] = pd.to_datetime(m["タイムスタンプ"], errors="coerce")
    matches_by_key = defaultdict(list)
    for m in matches:
        matches_by_key[(m["ユーザーID"], m["試合番号"], m["条件"])].append(m)
    for v in matches_by_key.values():
        v.sort(key=lambda m: m["ts"])

    skipped = Counter()
    rows = []
    for t in throws:
        player = t["ユーザーID"]
        if player == "kota" and args.exclude_kota:
            skipped["kota（実験者）"] += 1
            continue
        coords = parse_coords(t["スキットル配置"])
        target = t["実際に選んだスキットル番号"]
        result = t["投擲結果"]
        ts = pd.to_datetime(t["タイムスタンプ"], errors="coerce")
        if coords is None:
            skipped["投げる前の配置なし"] += 1
            continue
        if target == "ガシャ":
            # 特定の番号を狙わない「ガシャ狙い」の投擲。アプリもPostgresに保存せず、
            # モデルの予測対象でもないので除く
            skipped["番号を狙わないガシャ狙い"] += 1
            continue
        if target == "" or int(target) not in coords:
            skipped["狙った番号が配置に無い"] += 1
            continue
        if result not in CLASSES:
            skipped["投擲結果が不明"] += 1
            continue
        if pd.isna(ts):
            skipped["タイムスタンプなし"] += 1
            continue
        target = int(target)
        hist = pg_by_player.get(player)
        if hist is None:
            df_hist = pd.DataFrame(columns=PG_COLS)
        else:
            df_hist = hist[hist["ts"] < ts - LEAK_MARGIN]
        pred = predict_throw(target, coords, df_hist)
        fallen = parse_fallen(t["倒れたスキットル番号"])

        # この投擲が属する試合の勝敗（同じ番号の試合がやり直されている場合があるため、
        # この投擲より後で最初に記録された試合結果を使う）
        won = None
        for m in matches_by_key.get((player, t["試合番号"], t["条件"]), []):
            if pd.notna(m["ts"]) and m["ts"] >= ts - LEAK_MARGIN:
                won = 1 if m["勝敗"] == "勝ち" else 0
                break

        ai = {}
        for k in (1, 2, 3):
            n, p = t[f"AI{k}位スキットル番号"], t[f"AI{k}位勝率"]
            if n != "" and p != "":
                ai[int(n)] = float(p) / 100.0

        rows.append({
            "player": player, "match": t["試合番号"], "cond": t["条件"], "throw_no": t["何投目か"],
            "ts": ts, "target": target, "actual": result, "fallen": fallen, "coords": coords,
            "my_score": int(t["自分の得点（投擲前）"] or 0), "opp_score": int(t["相手の得点（投擲前）"] or 0),
            "my_miss": int(t["自分の連続ミス回数（投擲前）"] or 0), "opp_miss": int(t["相手の連続ミス回数（投擲前）"] or 0),
            "opening": is_opening_break(coords), "n_hist": len(df_hist), "df_hist": df_hist,
            "won": won, "ai_win": ai.get(target),
            "act_pts": actual_points(result, target, fallen),
            **pred,
        })
        rows[-1]["brier"] = brier(pred["probs"], result)
        rows[-1]["logloss"] = logloss(pred["probs"], result)

    print(f"\n対象の投擲: {len(rows)}件（{len({r['player'] for r in rows})}人）")
    for k, v in skipped.items():
        print(f"  除外: {k} {v}件")

    # ---------------- 1. 投擲結果
    print("\n" + "=" * 70)
    print("1. 投擲結果の予測（成功／得点あり失敗／ガシャ／完全ミス）")
    print("=" * 70)
    freq = Counter(r["actual"] for r in rows)
    base_probs = {c: freq[c] / len(rows) for c in CLASSES}
    print("\n  実際の内訳: " + "  ".join(f"{CLASS_SHORT[c]} {freq[c]}件({base_probs[c]:.1%})" for c in CLASSES))
    mean_pred = {c: sum(r["probs"][c] for r in rows) / len(rows) for c in CLASSES}
    print("  予測の平均: " + "  ".join(f"{CLASS_SHORT[c]} {mean_pred[c]:.1%}" for c in CLASSES))

    n, b, bb, skill, ll = summarize_group(rows, base_probs)
    print(f"\n  Brierスコア（小さいほど良い、0〜2）: モデル {b:.4f} / 比較用(全体の割合を毎回出すだけ) {bb:.4f}")
    print(f"  スキルスコア（1-モデル/比較用、0より大きければ比較用より良い）: {skill:+.3f}")
    print(f"  対数損失（小さいほど良い）: {ll:.4f}")

    print("\n  グループ別（スキル>0なら、全体の割合を出すだけより良い）")
    print(f"    {'グループ':<22}{'件数':>6}{'Brier':>9}{'比較用':>9}{'スキル':>9}")

    def show(label, sub):
        if not sub:
            return
        n, b, bb, skill, _ = summarize_group(sub, base_probs)
        print(f"    {label:<22}{n:>6}{b:>9.4f}{bb:>9.4f}{skill:>+9.3f}")

    show("初手ブレイク", [r for r in rows if r["opening"]])
    show("初手以外", [r for r in rows if not r["opening"]])
    for lo, hi in ((3.0, 4.0), (4.0, 5.0), (5.0, 6.0), (6.0, 99)):
        show(f"距離 {lo:.1f}〜{hi if hi < 99 else '':}m", [r for r in rows if not r["opening"] and lo <= r["dist"] < hi])
    for fc, label in ((0, "密着方位 0"), (1, "密着方位 1"), (2, "密着方位 2以上")):
        show(label, [r for r in rows if not r["opening"] and (r["flag_count"] >= 2 if fc == 2 else r["flag_count"] == fc)])
    show("過去データ 30件未満", [r for r in rows if r["n_hist"] < 30])
    show("過去データ 30件以上", [r for r in rows if r["n_hist"] >= 30])
    for cond in sorted({r["cond"] for r in rows}):
        show(f"条件: {cond}", [r for r in rows if r["cond"] == cond])

    print("\n  キャリブレーション（予測確率ごとに、実際にどれだけ起きたか）")
    calib_table([(r["probs"]["成功"], int(r["actual"] == "成功")) for r in rows], "成功（狙った1本だけ倒れる）")
    calib_table([(1 - r["probs"]["完全ミス"], int(r["actual"] != "完全ミス")) for r in rows], "得点が入る（完全ミス以外）")
    calib_table([(r["probs"]["ガシャ（複数本倒れた）"], int(r["actual"] == "ガシャ（複数本倒れた）")) for r in rows], "ガシャ")

    # ---------------- 得点
    pts_rows = [r for r in rows if r["act_pts"] is not None]
    print("\n  1投の得点（期待得点 vs 実際の得点）")
    print(f"    {'グループ':<22}{'件数':>6}{'予測平均':>10}{'実際平均':>10}{'平均誤差':>10}")
    for label, sub in (("全体", pts_rows),
                       ("初手ブレイク", [r for r in pts_rows if r["opening"]]),
                       ("初手以外", [r for r in pts_rows if not r["opening"]])):
        if not sub:
            continue
        mp = sum(r["exp_pts"] for r in sub) / len(sub)
        ma = sum(r["act_pts"] for r in sub) / len(sub)
        mae = sum(abs(r["exp_pts"] - r["act_pts"]) for r in sub) / len(sub)
        print(f"    {label:<22}{len(sub):>6}{mp:>10.2f}{ma:>10.2f}{mae:>10.2f}")

    g_rows = [r for r in rows if r["actual"] == "ガシャ（複数本倒れた）" and r["fallen"] and r["gasha_mean"] is not None]
    if g_rows:
        mp = sum(r["gasha_mean"] for r in g_rows) / len(g_rows)
        ma = sum(len(r["fallen"]) for r in g_rows) / len(g_rows)
        print(f"\n  ガシャで倒れた本数: 予測平均 {mp:.2f}本 / 実際 {ma:.2f}本（{len(g_rows)}件、初手含む）")

    # ---------------- 巻き込み半径のチェック
    print(f"\n  巻き込み半径（{se._COLLATERAL_RADIUS_M}m）の妥当性")
    single = [r for r in rows if r["actual"] == "得点あり失敗" and len(r["fallen"]) == 1]
    if single:
        inside = sum(1 for r in single if r["fallen"][0] in r["cands"])
        print(f"    得点あり失敗で倒れた1本が候補内だった割合: {inside}/{len(single)}（{inside / len(single):.1%}）")
    gasha = [r for r in rows if r["actual"] == "ガシャ（複数本倒れた）" and r["fallen"] and not r["opening"]]
    if gasha:
        tot = sum(len(r["fallen"]) for r in gasha)
        inside = sum(1 for r in gasha for n in r["fallen"] if n in r["cands"] or n == r["target"])
        print(f"    ガシャ（初手以外）で倒れた本数のうち候補内（的自身含む）: {inside}/{tot}（{inside / tot:.1%}）")
    no_cand_other = [r for r in rows if r["n_cands"] == 0 and r["actual"] in ("得点あり失敗", "ガシャ（複数本倒れた）")]
    no_cand = [r for r in rows if r["n_cands"] == 0]
    print(f"    候補0本の投擲 {len(no_cand)}件のうち、実際は得点あり失敗/ガシャだった: {len(no_cand_other)}件"
          f"（モデルはこれらを0点扱いにしている）")

    # ---------------- 2. 勝率
    if args.win:
        win_rows = [r for r in rows if r["won"] is not None]
        print("\n" + "=" * 70)
        print(f"2. 勝率の予測（実際に選んだ番号を狙った場合の勝率 vs その試合の勝敗、試行{args.n_sim}回/投）")
        print("=" * 70)
        print(f"  対象: {len(win_rows)}投（{len({(r['player'], r['match'], r['cond']) for r in win_rows})}試合）。計算中...", flush=True)
        tasks = [(i, args.seed * 100003 + i, r["target"], r["my_score"], r["my_miss"], r["opp_score"], r["opp_miss"],
                  r["coords"], r["df_hist"], args.n_sim) for i, r in enumerate(win_rows)]
        done = 0
        with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as ex:
            for i, p in ex.map(_win_task, tasks, chunksize=4):
                win_rows[i]["p_win"] = p
                done += 1
                if done % 50 == 0:
                    print(f"    {done}/{len(win_rows)}", flush=True)

        def win_metrics(sub, key):
            n = len(sub)
            b = sum((r[key] - r["won"]) ** 2 for r in sub) / n
            base = sum(r["won"] for r in sub) / n
            bb = sum((base - r["won"]) ** 2 for r in sub) / n
            ll = -sum(math.log(max(min(r[key], 1 - 1e-6), 1e-6)) if r["won"] else math.log(max(1 - r[key], 1e-6))
                      for r in sub) / n
            return n, b, bb, 1 - b / bb if bb > 0 else float("nan"), ll

        n, b, bb, skill, ll = win_metrics(win_rows, "p_win")
        print(f"\n  Brierスコア（0〜1、小さいほど良い）: モデル {b:.4f} / 比較用(全体の勝率を毎回出すだけ) {bb:.4f}")
        print(f"  スキルスコア: {skill:+.3f}   対数損失: {ll:.4f}")
        print(f"  予測勝率の平均 {sum(r['p_win'] for r in win_rows) / n:.3f} / 実際の勝率 {sum(r['won'] for r in win_rows) / n:.3f}")
        print("  ※同じ試合の投擲どうしは結果を共有しているので、実質的なサンプル数は試合数に近い")
        for cond in sorted({r["cond"] for r in win_rows}):
            sub = [r for r in win_rows if r["cond"] == cond]
            n, b, bb, skill, _ = win_metrics(sub, "p_win")
            print(f"    条件: {cond:<8} {n:>4}投  Brier {b:.4f} / 比較用 {bb:.4f}  スキル {skill:+.3f}")
        calib_table([(r["p_win"], r["won"]) for r in win_rows], "勝率のキャリブレーション")

        ai_rows = [r for r in win_rows if r["ai_win"] is not None]
        if ai_rows:
            n, b, bb, skill, _ = win_metrics(ai_rows, "ai_win")
            n2, b2, _, skill2, _ = win_metrics(ai_rows, "p_win")
            print(f"\n  参考: 当時アプリが表示した勝率（選んだ番号がTOP3にあった{n}投）")
            print(f"    当時の表示  Brier {b:.4f}  スキル {skill:+.3f}")
            print(f"    今のモデル  Brier {b2:.4f}  スキル {skill2:+.3f}")

    if args.csv:
        out = []
        for r in rows:
            out.append({
                "player": r["player"], "match": r["match"], "cond": r["cond"], "throw_no": r["throw_no"],
                "timestamp": r["ts"], "target": r["target"], "dist": r["dist"], "flag_count": r["flag_count"],
                "has_rear": r["has_rear"], "n_cands": r["n_cands"], "opening": r["opening"], "n_hist": r["n_hist"],
                **{f"p_{CLASS_SHORT[c]}": round(r["probs"][c], 4) for c in CLASSES},
                "actual": CLASS_SHORT[r["actual"]], "fallen": "・".join(map(str, r["fallen"])),
                "exp_pts": round(r["exp_pts"], 3), "act_pts": r["act_pts"], "brier": round(r["brier"], 4),
                "won": r["won"], "p_win": r.get("p_win"), "ai_win": r["ai_win"],
            })
        pd.DataFrame(out).to_csv(args.csv, index=False, encoding="utf-8-sig")
        print(f"\n1投ごとの結果を {args.csv} に書き出しました")


if __name__ == "__main__":
    main()
