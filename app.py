import os
import sys
import json
import base64
import streamlit as st
import pandas as pd
from datetime import datetime, timezone, timedelta
from sqlalchemy import text
from streamlit_drawable_canvas import st_canvas
import streamlit.components.v1 as components
import gspread
from google.oauth2.service_account import Credentials

_JST = timezone(timedelta(hours=9))

def _now_jst():
    """記録用の現在時刻（日本時間）。サーバーが別タイムゾーンで動いていても
    スプレッドシート上のタイムスタンプが実際の日本時間とずれないようにする"""
    return datetime.now(_JST)

def _coords_json(coords_dict):
    """スキットル配置をスプレッドシート記録用のJSON文字列にする。
    座標は浮動小数点の誤差で3.8000000000000003のような桁数になりがちなので、
    小数点第一位に丸めてから書き出す"""
    return json.dumps(
        {n: [round(c[0], 1), round(c[1], 1)] for n, c in coords_dict.items() if c},
        ensure_ascii=False
    )

st.set_page_config(page_title="モルック戦術支援アプリ", layout="centered")

db_conn = st.connection("sql", type="sql")

_SWIPE_HISTORY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend_components", "swipe_history")
_swipe_history_component = components.declare_component("swipe_history", path=_SWIPE_HISTORY_DIR)

_FULLSCREEN_COURT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend_components", "fullscreen_court")
_fullscreen_court_component = components.declare_component("fullscreen_court", path=_FULLSCREEN_COURT_DIR)

_PLAYER_STORAGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend_components", "player_storage")
_player_storage_component = components.declare_component("player_storage", path=_PLAYER_STORAGE_DIR)

_SCORE_STORAGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend_components", "score_storage")
_score_storage_component = components.declare_component("score_storage", path=_SCORE_STORAGE_DIR)

_TARGET_SELECT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend_components", "target_select")
_target_select_component = components.declare_component("target_select", path=_TARGET_SELECT_DIR)

_NAV_ICON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nav_icons")

@st.cache_data
def _nav_icon_data_uri(filename):
    with open(os.path.join(_NAV_ICON_DIR, filename), "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{encoded}"

# --- 1. データベース準備 ---
@st.cache_resource
def init_db():
    with db_conn.session as s:
        s.execute(text('''CREATE TABLE IF NOT EXISTS throw_logs
                     (id SERIAL PRIMARY KEY,
                      dist REAL, target_no INTEGER, is_success INTEGER,
                      timestamp TEXT)'''))
        s.execute(text('''CREATE TABLE IF NOT EXISTS players
                     (id SERIAL PRIMARY KEY,
                      name TEXT UNIQUE)'''))
        s.execute(text('''CREATE TABLE IF NOT EXISTS skittle_layouts
                     (identity TEXT PRIMARY KEY,
                      coords TEXT,
                      updated_at TIMESTAMPTZ DEFAULT now())'''))
        s.execute(text('''CREATE TABLE IF NOT EXISTS player_scores
                     (player_name TEXT PRIMARY KEY,
                      score INTEGER,
                      miss INTEGER,
                      updated_at TIMESTAMPTZ DEFAULT now())'''))
        s.execute(text('''CREATE TABLE IF NOT EXISTS pair_turn
                     (identity TEXT PRIMARY KEY,
                      current_turn TEXT,
                      updated_at TIMESTAMPTZ DEFAULT now())'''))
        s.execute(text('''CREATE TABLE IF NOT EXISTS experiment_state
                     (player_name TEXT PRIMARY KEY,
                      recording BOOLEAN,
                      match_number INTEGER,
                      condition TEXT,
                      throw_count INTEGER,
                      my_bounce_count INTEGER,
                      opp_bounce_count INTEGER,
                      opp_score_prev INTEGER,
                      miss_loss BOOLEAN,
                      updated_at TIMESTAMPTZ DEFAULT now())'''))
        s.execute(text('''CREATE TABLE IF NOT EXISTS match_win_events
                     (target_player TEXT PRIMARY KEY,
                      winner_name TEXT,
                      winner_final_score INTEGER,
                      created_at TIMESTAMPTZ DEFAULT now())'''))
        obstacle_cols = ['n', 'ne', 'e', 'se', 's', 'sw', 'w', 'nw']
        for col in obstacle_cols:
            s.execute(text(f"ALTER TABLE throw_logs ADD COLUMN IF NOT EXISTS {col} INTEGER DEFAULT 0"))
        s.execute(text("ALTER TABLE throw_logs ADD COLUMN IF NOT EXISTS player TEXT"))
        s.execute(text("ALTER TABLE throw_logs ADD COLUMN IF NOT EXISTS gasha_count INTEGER"))
        s.execute(text("ALTER TABLE players ADD COLUMN IF NOT EXISTS share_partner TEXT"))
        s.execute(text("ALTER TABLE match_win_events ADD COLUMN IF NOT EXISTS result_for_target TEXT DEFAULT '負け'"))

        # 導入前の既存データ（プレイヤー未設定）は kota のデータとして移行
        s.execute(text("INSERT INTO players (name) VALUES ('kota') ON CONFLICT (name) DO NOTHING"))
        s.execute(text("UPDATE throw_logs SET player = 'kota' WHERE player IS NULL"))
        s.commit()

init_db()

# --- 2. Google Sheets連携（実験データ収集用） ---
# secrets.toml に [gcp_service_account] と [gsheets] が未設定の場合は
# サイレントに無効化され、アプリ本体の動作には影響しない。
THROW_LOG_COLUMNS = [
    "ユーザーID", "試合番号", "条件", "何投目か",
    "自分の得点（投擲前）", "相手の得点（投擲前）",
    "自分の連続ミス回数（投擲前）", "相手の連続ミス回数（投擲前）",
    "AI1位スキットル番号", "AI1位勝率",
    "AI2位スキットル番号", "AI2位勝率",
    "AI3位スキットル番号", "AI3位勝率",
    "実際に選んだスキットル番号", "投擲結果", "倒れたスキットル番号",
    "スキットル配置", "タイムスタンプ",
    "スキットル配置（投擲後）",
]
MATCH_LOG_COLUMNS = [
    "ユーザーID", "試合番号", "条件", "勝敗",
    "25点戻り回数（自分）", "25点戻り回数（相手）",
    "3連続ミスによる敗北", "総投擲数", "タイムスタンプ",
    "自分の最終得点", "相手の最終得点",
]
SKITTLE_SNAPSHOT_COLUMNS = ["ユーザーID", "タイムスタンプ", "試合番号", "条件", "スキットル配置"]
SKITTLE_SAVE_SNAPSHOT_COLUMNS = ["ユーザーID", "タイムスタンプ", "試合番号", "条件", "スキットル配置",
                                  "カメラ投擲後配置", "選択元"]

def _gsheets_log_error(context, e):
    import traceback
    print(f"[gsheets] {context} failed: {e}", file=sys.stderr)
    traceback.print_exc(file=sys.stderr)

@st.cache_resource
def _gsheets_client():
    if "gcp_service_account" not in st.secrets:
        print("[gsheets] gcp_service_account not found in st.secrets", file=sys.stderr)
        return None
    try:
        creds = Credentials.from_service_account_info(
            dict(st.secrets["gcp_service_account"]),
            scopes=["https://www.googleapis.com/auth/spreadsheets"],
        )
        return gspread.authorize(creds)
    except Exception as e:
        _gsheets_log_error("authorize", e)
        return None

@st.cache_resource
def _gsheets_worksheet(sheet_name, columns):
    client = _gsheets_client()
    if client is None:
        return None
    if "gsheets" not in st.secrets:
        print("[gsheets] gsheets not found in st.secrets", file=sys.stderr)
        return None
    try:
        sh = client.open_by_key(st.secrets["gsheets"]["sheet_id"])
        try:
            ws = sh.worksheet(sheet_name)
        except gspread.WorksheetNotFound:
            ws = sh.add_worksheet(title=sheet_name, rows=1000, cols=max(len(columns), 10))
        if not ws.row_values(1):
            ws.append_row(columns, value_input_option="USER_ENTERED")
        return ws
    except Exception as e:
        _gsheets_log_error(f"open worksheet {sheet_name}", e)
        return None

def append_throw_log(row: dict):
    """1投擲分のデータをGoogle Sheetsのthrow_logsシートに追記する。
    以前はこの書き込みをバックグラウンドスレッドに逃がして保存ボタンの
    応答を速くしていたが、スレッドが完了する前にアプリが再起動（デプロイの
    度に起きる）すると、そのまま書き込みが失われる実害が確認されたため、
    研究データの確実性を優先して同期処理に戻した"""
    ws = _gsheets_worksheet("throw_logs", THROW_LOG_COLUMNS)
    if ws is None:
        return
    try:
        ws.append_row([row.get(c, "") for c in THROW_LOG_COLUMNS], value_input_option="USER_ENTERED")
    except Exception as e:
        _gsheets_log_error("append throw_logs row", e)

def append_match_log(row: dict):
    """1試合分のデータをGoogle Sheetsのmatch_logsシートに追記する"""
    ws = _gsheets_worksheet("match_logs", MATCH_LOG_COLUMNS)
    if ws is None:
        return
    try:
        ws.append_row([row.get(c, "") for c in MATCH_LOG_COLUMNS], value_input_option="USER_ENTERED")
    except Exception as e:
        _gsheets_log_error("append match_logs row", e)

def append_skittle_snapshot(row: dict):
    """評価実験画面の「配置を記録する」ボタンから、今の配置をskittle_snapshotsシートに追記する
    （記録中フラグに関係なく常に書き込める。実験者が別セッションから配置だけ記録する用途）"""
    ws = _gsheets_worksheet("skittle_snapshots", SKITTLE_SNAPSHOT_COLUMNS)
    if ws is None:
        return False
    try:
        ws.append_row([row.get(c, "") for c in SKITTLE_SNAPSHOT_COLUMNS], value_input_option="USER_ENTERED")
        return True
    except Exception as e:
        _gsheets_log_error("append skittle_snapshots row", e)
        return False

def append_skittle_save_snapshot(row: dict):
    """投擲データ記録画面の「記録を保存する」ボタンを押した段階＝投げる前（この投擲の
    障害物判定などに使ってきた、pending_camera_coordsをまだ確定反映する前）の
    スキットル配置だけを、記録中かどうかに関わらず毎回skittle_save_snapshotsシートに
    追記する（throw_logsの「スキットル配置」は記録中だけにしか書かれないため、
    それとは別に配置の推移だけを常に追えるようにする用途）"""
    ws = _gsheets_worksheet("skittle_save_snapshots", SKITTLE_SAVE_SNAPSHOT_COLUMNS)
    if ws is None:
        return
    try:
        ws.append_row([row.get(c, "") for c in SKITTLE_SAVE_SNAPSHOT_COLUMNS], value_input_option="USER_ENTERED")
    except Exception as e:
        _gsheets_log_error("append skittle_save_snapshots row", e)

import math
import random

def _assign_colocated_dirs(target_num, co_located_nums, flags, dirs):
    """同じマスに重なった本数ぶんだけ方位を割り当てる（同じ方位が重複して
    選ばれてもよい＝実際に同じ方向にあった可能性もあるため）。対象＋重なって
    いるスキットル番号だけで決まる、純粋な整数演算の決定論的な割り当て
    （同じ配置なら常に同じ結果になる。random.Random()はホットパスで毎回
    インスタンス生成するコストが無視できないため使わない）"""
    seed = target_num
    for num in sorted(co_located_nums):
        seed = (seed * 1000003 + num) & 0xFFFFFFFF
    for i in range(len(co_located_nums)):
        idx = (seed + i * 2654435761) % 8
        flags[dirs[idx]] = 1

def get_obstacle_flags(target_num, skittle_coords, threshold=0.225, skittle_diameter=0.059):
    """狙ったスキットルの周囲の障害物フラグを返す
    threshold: スキットル側面同士の隙間の閾値（デフォルト22.5cm）"""
    if skittle_coords[target_num] is None:
        return {}

    tx, ty = skittle_coords[target_num]
    dirs = ['n', 'ne', 'e', 'se', 's', 'sw', 'w', 'nw']
    flags = {d: 0 for d in dirs}
    center_threshold = threshold + skittle_diameter  # 側面間隙間→中心間距離に変換

    co_located_nums = []
    for num, coord in skittle_coords.items():
        if num == target_num or coord is None:
            continue
        dx = coord[0] - tx  # 右が正
        dy = coord[1] - ty  # 奥が正
        dist = math.sqrt(dx**2 + dy**2)

        if dist <= center_threshold:
            if dist < 1e-6:
                # 0.2m刻みのグリッドでは同じマスに重なることがあり、その場合は
                # 方向が定まらない（atan2(0,0)で常に「奥」扱いになってしまう）
                co_located_nums.append(num)
                continue
            angle = math.degrees(math.atan2(dx, dy))
            if   -22.5 <= angle <  22.5: flags['n']  = 1
            elif  22.5 <= angle <  67.5: flags['ne'] = 1
            elif  67.5 <= angle < 112.5: flags['e']  = 1
            elif 112.5 <= angle < 157.5: flags['se'] = 1
            elif angle >= 157.5 or angle < -157.5: flags['s'] = 1
            elif -157.5 <= angle < -112.5: flags['sw'] = 1
            elif -112.5 <= angle <  -67.5: flags['w']  = 1
            elif  -67.5 <= angle <  -22.5: flags['nw'] = 1

    if co_located_nums:
        _assign_colocated_dirs(target_num, co_located_nums, flags, dirs)

    return flags

# 0.2m以内（密着）にある本数ごとのペナルティの初期値（cold-start用）。
# 「1→2本」で急に厳しくなり、「2→3本以上」はそこまで変わらない、という
# 体感の形に合わせた段階的な値（キーに無い本数＝3本以上はcapの値を使う）。
# このプレイヤー自身のデータが同じ本数で十分貯まれば、get_success_rate内で
# こちらより実データが優先される
_CLOSE_PENALTY_BY_COUNT = {0: 0.0, 1: 0.10, 2: 0.35}
_CLOSE_PENALTY_CAP = 0.50

# 0.2〜0.4m以内（近接）はDBに距離が記録されておらず実データが無いため、
# 密着側の初期値（同じ本数のもの）を単純に割り引いて使う。近接は密着ほど
# 深刻ではない、という前提の係数
_NEAR_PENALTY_FACTOR = 0.5

def get_obstacle_proximity_counts(target_num, skittle_coords, close=0.2, near=0.4):
    """狙ったスキットルの周囲にある本数を、close(m)以内（密着）と
    close〜near(m)以内（近接）に分けて数える。方位は見ない"""
    if skittle_coords.get(target_num) is None:
        return 0, 0

    tx, ty = skittle_coords[target_num]
    close_count = 0
    near_count = 0
    for num, coord in skittle_coords.items():
        if num == target_num or coord is None:
            continue
        dx = coord[0] - tx
        dy = coord[1] - ty
        dist = math.sqrt(dx**2 + dy**2)
        if dist <= close + 1e-6:
            close_count += 1
        elif dist <= near + 1e-6:
            near_count += 1

    return close_count, near_count

def _angle_to_dir(angle):
    if   -22.5 <= angle <  22.5: return 'n'
    elif  22.5 <= angle <  67.5: return 'ne'
    elif  67.5 <= angle < 112.5: return 'e'
    elif 112.5 <= angle < 157.5: return 'se'
    elif angle >= 157.5 or angle < -157.5: return 's'
    elif -157.5 <= angle < -112.5: return 'sw'
    elif -112.5 <= angle <  -67.5: return 'w'
    elif  -67.5 <= angle <  -22.5: return 'nw'

def get_obstacle_info(target_num, skittle_coords, threshold=0.225, skittle_diameter=0.059,
                       close=0.2, near=0.4):
    """get_obstacle_flags()とget_obstacle_proximity_counts()を1回の走査で
    まとめて計算する版（シミュレーションのホットパス用）。
    close_count/near_countは「本数」ではなく「その範囲に障害物がある方位の
    数」（同じ方角に複数本重なっていても1として数える。塞がれているかは
    方角の種類で決まるため。throw_logs側のclose_count＝8方位フラグの合計も
    方位の種類数なので、意味を揃えている）
    戻り値は (flags辞書, close_count, near_count)"""
    if skittle_coords[target_num] is None:
        return {}, 0, 0

    tx, ty = skittle_coords[target_num]
    dirs = ['n', 'ne', 'e', 'se', 's', 'sw', 'w', 'nw']
    flags = {d: 0 for d in dirs}
    center_threshold = threshold + skittle_diameter
    close_dirs = set()
    near_dirs = set()

    co_located_nums = []
    for num, coord in skittle_coords.items():
        if num == target_num or coord is None:
            continue
        dx = coord[0] - tx
        dy = coord[1] - ty
        dist = math.sqrt(dx**2 + dy**2)

        if dist < 1e-6:
            co_located_nums.append(num)
            continue

        direction = _angle_to_dir(math.degrees(math.atan2(dx, dy)))

        if dist <= close + 1e-6:
            close_dirs.add(direction)
        elif dist <= near + 1e-6:
            near_dirs.add(direction)

        if dist <= center_threshold:
            flags[direction] = 1

    if co_located_nums:
        _assign_colocated_dirs(target_num, co_located_nums, flags, dirs)

    close_count = len(close_dirs) + len(co_located_nums)
    near_count = len(near_dirs - close_dirs)
    return flags, close_count, near_count

def get_fall_offset():
    """倒れたスキットルの移動量を返す（dx, dy）。
    距離は1m付近にピーク（裾の長い分布）、方向は奥(投擲方向)を中心に左右にブレる"""
    distance = min(5.0, random.lognormvariate(0.0, 0.6))
    angle_deg = random.gauss(0, 30)
    angle_rad = math.radians(angle_deg)
    dx = distance * math.sin(angle_rad)
    dy = distance * math.cos(angle_rad)
    return dx, dy

# 「成功（狙った番号だけが倒れる）」以外に何か起きる（得点あり失敗+ガシャ）
# 確率。周囲の障害物方位数（flag_count）ごとのthrow_logs実データ（2026-12-08
# 時点、Postgres直接集計、1047件）から算出：0本=15.9%(786件)、
# 1本=33.5%(173件)、2本以上=56.8%(88件、2/3/4/6本をまとめて集計)。
# 旧版(813件時点)では3本以上が17件しかなくノイズが大きいとして2本の
# 実測値だけを上限に使っていたが、今は3本単独でも24件まで増え2本と近い
# 値（55.7%/54.2%）になったため、2本以上をまとめた値を上限として使う
_OTHER_RATE_BY_FLAG_COUNT = {0: 0.159, 1: 0.335}
_OTHER_RATE_CAP = 0.568

def _other_rate_for(flag_count):
    return _OTHER_RATE_BY_FLAG_COUNT.get(flag_count, _OTHER_RATE_CAP)

# 「得点あり失敗」のうち、別の1本だけに当たるか、複数本まとめて倒れる
# 「ガシャ」（本数が得点）になるかの比率。0.5m以内の候補数に応じて段階的に
# 変える。2026-12-08時点でthrow_logsの「スキットル配置（投擲前）」から
# 実際に0.5m以内にあった候補数を再構成し、得点あり失敗／ガシャどちらに
# なったかを候補数別に集計した（テストアカウント除く。0〜2本=27件中14件が
# ガシャ、3〜5本=12件中7件、6本以上=19件中15件）。2026-12-01時点
# （8/1/10件）よりサンプルが大きく増え、get_success_rateと同じ考え方
# （件数nに対しweight=n/(n+K)、K=4）で元のcold-start仮値（0.20/0.31/0.45）
# とブレンドした値を採用する。特に0〜2本は観測値が前回よりさらに実データ
# 側（0.52近辺）に寄ってきており、密着ペアはむしろ2本まとめてドミノ式に
# 倒れやすい、という傾向が見えている（3〜5本は散らばった配置が多く、
# 1本だけ倒れて他は無事というパターンが相対的に多い可能性がある）
_GASHA_PROB_LOW = 0.48   # 0〜2本（前回0.23、実データ27件: 観測0.52）
_GASHA_PROB_MID = 0.52   # 3〜5本（前回0.45、実データ12件: 観測0.58）
_GASHA_PROB_HIGH = 0.73  # 6本以上（前回0.70、実データ19件: 観測0.79）

def _gasha_prob_for_candidate_count(n):
    if n <= 2:
        return _GASHA_PROB_LOW
    elif n <= 5:
        return _GASHA_PROB_MID
    else:
        return _GASHA_PROB_HIGH

# throw_logsの「得点あり失敗」かつ密着フラグが1方向だけ立っている行
# （＝倒れたのがほぼ確実にその方向と推定できるケース）を母数込みで集計した
# 結果、前後（奥28.6%・手前25.0%）はほぼ差が無かった一方、左右で明確な差
# （左40.7%・右16.7%、比は約2.44倍）が出たため、奥優遇ではなく左右優遇の
# 係数に変更。値は「真左/真右の重み比が2.44倍になる」よう(1+f)/(1-f)=2.44
# から逆算（f≈0.42）。個人ごとの推定は「どれが倒れたか」自体が間接推定で
# 1人あたりのサンプルが少なすぎるため行わず、全員共通の値として使う
_COLLATERAL_DIRECTION_FACTOR = 0.42

# 実際に記録されたガシャの倒れた本数の内訳（2026-12-08時点、Postgres
# throw_logsのgasha_count列から直接集計、テストデータ除く、全61件）。件数
# 自体をrandom.choicesの重みとしてそのまま使うため、観測値をブレンドせず
# 直接反映する。2026-12-01時点（35件）では6〜9本が1件も無かったが、
# 6本・9本に1件ずつ観測され、単にサンプル不足だった可能性が高いことが
# 裏付けられた（7・8・12本は依然0件）
_GASHA_COUNT_WEIGHTS = {2: 37, 3: 11, 4: 6, 5: 2, 6: 1, 9: 1, 10: 1, 11: 2}
# _GASHA_COUNT_WEIGHTS自体は変わらないので、その合計も_expected_partial_hit_value
# が呼ばれるたび計算し直さず1回だけ計算しておく
_GASHA_COUNT_TOTAL_WEIGHT = sum(_GASHA_COUNT_WEIGHTS.values())

def _weighted_sample_without_replacement(candidates, weights, k):
    candidates = list(candidates)
    weights = list(weights)
    chosen = []
    for _ in range(min(k, len(candidates))):
        picked = random.choices(candidates, weights=weights, k=1)[0]
        idx = candidates.index(picked)
        chosen.append(candidates.pop(idx))
        weights.pop(idx)
    return chosen

# 巻き込み候補とみなす狙った的からの距離。2026-12-01時点ではまだ
# 検証中の値（hit_no+投擲前座標の実データ8件では中央値0.78m・1.0m以内で
# 75%捕捉という結果が出ており、0.5mは狭すぎる可能性がある）
_COLLATERAL_RADIUS_M = 0.5

def _collateral_candidates(target_num, coords_dict):
    """targetの周囲_COLLATERAL_RADIUS_M以内にある候補番号と、それぞれの
    巻き込まれやすさの重みを返す（resolve_partial_hitとEV計算側の
    _expected_partial_hit_valueの両方から使う共通ロジック）"""
    target_coord = coords_dict.get(target_num)
    if target_coord is None:
        return [], []
    candidates = []
    weights = []
    for n, c in coords_dict.items():
        if n == target_num or c is None:
            continue
        dx = c[0] - target_coord[0]
        dy = c[1] - target_coord[1]
        dist = math.sqrt(dx**2 + dy**2)
        if dist <= _COLLATERAL_RADIUS_M:
            candidates.append(n)
            # 近いほど重みが大きい。実データ上、狙った的より左側にある
            # 候補の方が右側にある候補より巻き込まれやすい傾向があった
            # ため、角度成分(dx/dist、右向きで+1・左向きで-1)による補正を
            # 加える（前後方向は実データ上ほぼ差が無かったため中立のまま）
            direction_mult = 1.0 - _COLLATERAL_DIRECTION_FACTOR * (dx / dist if dist > 0 else 0)
            weights.append((1.0 / (dist + 0.1)) * direction_mult)
    return candidates, weights

# ガシャ（2本以上倒れる方）で的自身も倒れた本数に混ざる時の重み。的は投げた
# 本人からすれば距離0の最優先候補なので、他の候補と同じ式(1/(dist+0.1))に
# dist=0を当てはめた値（方向補正は的自身には意味が無いため中立の1.0）。
# _COLLATERAL_RADIUS_M同様、実データでの検証はまだできていない仮の値
_TARGET_SELF_FALL_WEIGHT = 1.0 / 0.1

# 「動いた＝倒れて立て直された」と判定する移動距離のしきい値。カメラの
# 格子が0.1m単位であることを踏まえた仮の値で、_COLLATERAL_RADIUS_M同様
# まだ実データでの検証はしていない
_FALLEN_MOVE_THRESHOLD_M = 0.3

def _moved_candidates(before, after):
    """投擲前(before)と、カメラが検知した投擲後の立て直し後(after)の座標を
    比較し、_FALLEN_MOVE_THRESHOLD_M以上動いた番号の集合を返す。狙った的
    からの距離で「倒れたかもしれない」候補を推測する_collateral_candidates
    の静的な予想より、実際にカメラが観測した移動そのものを使う方が正確な
    はずなので、倒れたスキットル番号グリッドの初期選択（デフォルト）に使う"""
    moved = set()
    for n in range(1, 13):
        b = before.get(n)
        a = after.get(n)
        if b is None and a is None:
            continue
        if b is None or a is None:
            moved.add(n)
            continue
        if math.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) >= _FALLEN_MOVE_THRESHOLD_M:
            moved.add(n)
    return moved

def _expected_partial_hit_value(target_num, coords_dict):
    """pick_target/_greedy_valueのEV計算用に、「得点あり失敗・ガシャ」に
    なった場合に平均してどれだけ得点が見込めるかの期待値を返す
    （resolve_partial_hitと違い実際には盤面を動かさず、1回サンプリングも
    しない）。ガシャになる確率はresolve_partial_hitと同じ
    _gasha_prob_for_candidate_countを使い、単発ヒットの期待値は候補の
    番号を重み付き平均、ガシャの期待値は_GASHA_COUNT_WEIGHTSの本数を
    重み付き平均（_weighted_sample_without_replacementと同じく候補数で
    頭打ち）して混ぜ合わせる。個々の候補・本数ごとに分けて評価するわけ
    ではなく単一の期待値（点数の期待値）に潰した上でEV計算に使うため、
    「部分成功でちょうど50に届く」ケースを厳密には区別できない近似で
    あることに注意（的を外れた場合の点数のブレ自体は小さいため実用上の
    影響は限定的と考えている）。
    なおガシャ（2本以上倒れる方）は的自身が倒れた本数に混ざることもある
    （resolve_partial_hitと同じ想定）ため、本数の頭打ちmax_kは候補＋的
    自身の数にする。gasha_value自体は番号ではなく本数だけで決まる値
    なので、的を含めても単発ヒット側（single_hit_value、的は含まない）
    には影響しない"""
    candidates, weights = _collateral_candidates(target_num, coords_dict)
    if not candidates:
        return 0.0
    total_w = sum(weights)
    single_hit_value = sum(c * w for c, w in zip(candidates, weights)) / total_w if total_w > 0 else 0.0
    n_neighbors = len(candidates)
    max_k = n_neighbors + 1
    gasha_value = sum(min(k, max_k) * w for k, w in _GASHA_COUNT_WEIGHTS.items()) / _GASHA_COUNT_TOTAL_WEIGHT
    gasha_prob = _gasha_prob_for_candidate_count(n_neighbors)
    return gasha_prob * gasha_value + (1 - gasha_prob) * single_hit_value

def resolve_partial_hit(target_num, coords_dict, move_fn):
    """「得点あり失敗」の分岐（_other_rate_forで決まる確率）の中身を解決する。別の1本だけに
    当たるか、複数本まとめて倒れる「ガシャ」（倒した本数が得点）になる
    かは、0.5m以内の候補数が多いほど起きやすいという実データの傾向に
    合わせて段階的に確率を変える。倒れたスキットルはmove_fnで移動させる。
    ガシャ（2本以上倒れる方）は的自身も一緒に倒れることがある（的だけ
    1本倒れるケースは既に「成功」側で扱っているため、ここで的を混ぜて
    良いのは2本以上倒れるガシャの時だけ。単発の「得点あり失敗」側は
    的自身が倒れたら「成功」と区別できなくなるため、的を含めない）。
    戻り値は加算すべき得点（候補が無ければ0）"""
    candidates, weights = _collateral_candidates(target_num, coords_dict)
    if not candidates:
        return 0

    gasha_prob = _gasha_prob_for_candidate_count(len(candidates))
    if random.random() < gasha_prob:
        count = random.choices(
            list(_GASHA_COUNT_WEIGHTS.keys()),
            weights=list(_GASHA_COUNT_WEIGHTS.values()), k=1
        )[0]
        gasha_candidates = candidates + [target_num]
        gasha_weights = weights + [_TARGET_SELF_FALL_WEIGHT]
        fallen = _weighted_sample_without_replacement(gasha_candidates, gasha_weights, count)
        for n in fallen:
            move_fn(coords_dict, n)
        return len(fallen)
    else:
        hit = random.choices(candidates, weights=weights, k=1)[0]
        move_fn(coords_dict, hit)
        return hit

# 3.5〜7.0mは全プレイヤー合計のthrow_logs実データ（is_success==1、＝狙った
# 番号だけがそのまま倒れた割合。「得点あり失敗」やガシャ経由の加点は別枠
# （_other_rate_for）で扱われるため含まない）に置き換え済み。2026-12-08
# 時点、Postgres直接集計で再更新（30件以上ある距離のみ実測値を採用し、
# それ未満（3.0m・7.5m以降）は元の手打ちの仮定カーブ（距離が伸びるほど
# 滑らかに下がる想定）のまま残した。3.0mは今も0件、7.5m以降は4〜18件）
BASE_RATE = {
    3.0: 0.70, 3.5: 0.28, 4.0: 0.28, 4.5: 0.40,
    5.0: 0.32, 5.5: 0.41, 6.0: 0.37, 6.5: 0.39,
    7.0: 0.26, 7.5: 0.25, 8.0: 0.20, 8.5: 0.15,
    9.0: 0.12, 9.5: 0.10, 10.0: 0.08
}
K = 4  # データ件数による信頼度の調整値（大きいほどベース値を重視）
DIRS = ['n', 'ne', 'e', 'se', 's', 'sw', 'w', 'nw']

def _obstacle_exact_mask(df, obstacle_flags):
    """障害物8方位が完全一致する行だけを対象にする"""
    mask = pd.Series(True, index=df.index)
    for d in DIRS:
        mask &= (df[d] == obstacle_flags.get(d, 0))
    return mask

def _obstacle_near_mask(df, obstacle_flags):
    """障害物ありの方位は、隣接する方位にあったデータも一致とみなす
    （障害物なしの方位は、隣の方位が障害物あり判定の許容範囲に使われて
    いない限り、従来どおり完全一致＝空であることを要求する。隣接方位の
    許容に使われた方位は、そこに障害物があってもなくても問わない）"""
    n = len(DIRS)
    flagged_idx = [i for i, d in enumerate(DIRS) if obstacle_flags.get(d, 0)]
    allowed_idx = set()
    for i in flagged_idx:
        allowed_idx.update({(i - 1) % n, i, (i + 1) % n})

    mask = pd.Series(True, index=df.index)
    for i in flagged_idx:
        neighbors = [DIRS[(i - 1) % n], DIRS[i], DIRS[(i + 1) % n]]
        near = pd.Series(False, index=df.index)
        for nd in neighbors:
            near |= (df[nd] == 1)
        mask &= near
    for i, d in enumerate(DIRS):
        if i not in allowed_idx:
            mask &= (df[d] == 0)
    return mask

def get_success_rate(dist, obstacle_flags, df, close_count=0, near_count=0, personalize=True, dir_count=None):
    """ベース値（距離別）に過去データの実測値を重み付けして混ぜる。
    一致するデータが見つかるまで、以下の順でマッチング条件を緩める：
    1. 距離完全一致 ＋ 障害物パターン完全一致
    2. 距離完全一致 ＋ 障害物は隣接方位も許容
    3. 距離±0.5m ＋ 障害物パターン完全一致
    4. 距離±1.0m ＋ 障害物パターン完全一致
    5. 距離完全一致（障害物パターンは問わない）＝ 距離が成功率への影響が
       一番大きいため、障害物条件を諦めてでも距離の一致を優先する
    6. どれも見つからなければ、距離だけで決まる基準値から密集度ペナルティ
       （cold-start用の初期値）を差し引いた値を使う
    ただし6の初期値も、このプレイヤー自身の「密着本数が同じ」過去データが
    あれば、その分だけ実データ側に寄せる（近接本数はDB未記録のため常に
    初期値のまま）。どの段階でも、実データの件数が多いほどベース値側の
    影響は薄まる＝このプレイヤーのデータが貯まるほど、密集度ペナルティは
    データに基づいた値へと自然に置き換わっていく。
    personalize=Falseの場合、過去データとのブレンドを一切せず、距離と
    密集度だけで決まる素の値を返す（対戦相手の強さがログイン中の
    プレイヤー自身の癖に引きずられないようにするため、シミュレーション
    内で相手の番を評価する時に使う）。
    dir_countはdf[DIRS].sum(axis=1)を呼び出し元が1回だけ計算した結果
    （行ごとの密着方位数）。この値はdf自体が変わらない限りどのdist・
    obstacle_flagsで呼んでも同じなのに、毎回ここで計算し直すと
    （pandasのaxis=1方向の合計は遅い）シミュレーション全体で見ると
    無視できないコストになる（プロファイルで判明）。渡されなければ
    従来通りここで計算する"""
    close_penalty = _CLOSE_PENALTY_BY_COUNT.get(close_count, _CLOSE_PENALTY_CAP)
    near_penalty = _CLOSE_PENALTY_BY_COUNT.get(near_count, _CLOSE_PENALTY_CAP) * _NEAR_PENALTY_FACTOR
    base = max(0.05, BASE_RATE.get(round(dist * 2) / 2, 0.5) - close_penalty - near_penalty)

    if not personalize:
        return base

    if dir_count is None:
        dir_count = df[DIRS].sum(axis=1)
    same_close_count = dir_count == close_count
    matched_cc = df[same_close_count]
    n_cc = len(matched_cc)
    if n_cc > 0:
        actual_cc_rate = (matched_cc['is_success'] == 1).mean()
        weight_cc = n_cc / (n_cc + K)
        base = base * (1 - weight_cc) + actual_cc_rate * weight_cc

    dist_exact = df['dist'] == dist
    dist_05 = (df['dist'] - dist).abs() <= 0.5
    dist_10 = (df['dist'] - dist).abs() <= 1.0
    obstacle_exact = _obstacle_exact_mask(df, obstacle_flags)
    obstacle_near = _obstacle_near_mask(df, obstacle_flags)

    stages = [
        dist_exact & obstacle_exact,
        dist_exact & obstacle_near,
        dist_05 & obstacle_exact,
        dist_10 & obstacle_exact,
        dist_exact,
    ]

    for stage_mask in stages:
        matched = df[stage_mask]
        n = len(matched)
        if n > 0:
            actual_rate = (matched['is_success'] == 1).mean()
            weight = n / (n + K)
            return base * (1 - weight) + actual_rate * weight

    return base

def _non_bust_candidates(score, candidates):
    """実際の試合では、安全な（当てても50点を超えない）的がある限り、わざわざ
    バーストする的を自分から狙う選手はいない（バーストは「狙った的を外して
    別の的に当たってしまった」時に意図せず起きるものであり、狙って起こす
    ものではない）。この前提をシミュレーション内の的選び（自分・相手の
    その後の手、トップ画面の推薦候補のどちらも）に反映するため、安全な
    候補が1本でもあればバースト確定の候補を検討対象から除外する。
    安全な的が1本も残っていない（どれを狙っても必ずバーストする）場合だけは
    選択の余地がないので、全候補をそのまま返す"""
    candidates = list(candidates)
    safe = [n for n in candidates if score + n <= 50]
    return safe if safe else candidates

def _closeness(score, n):
    """的nを当てた時の50点への近さ（0が一番近い）。_get_shortlist・
    _greedy_value・pick_targetの3箇所で同じ式をクロージャとして定義し直して
    いたが、_greedy_valueは387万回呼ばれる超ホットパスで、しかも
    depth>=1（再帰の途中）の時はこのクロージャを定義しても一度も使わずに
    捨てていた（プロファイルで判明）。トップレベル関数にしてscoreを引数で
    渡すことで、使われない時はクロージャ自体を作らずに済む"""
    return abs(score + n - 50) if score + n <= 50 else abs(score + n - 25 - 50)

def run_simulation(
    my_score, my_miss, opponents,
    skittle_coords, df,
    n_sim=800
):
    base_active = {n: c for n, c in skittle_coords.items() if c is not None}
    if not base_active:
        return {}

    rate_memo = {}
    # 盤面（coords_dict）が変わらない間、同じ番号を何度問い合わせても
    # 幾何情報（障害物フラグ・密着/近接本数）は同じになる。1手先読みで
    # 同じ候補のレートを何度も参照するため、盤面が動くまでキャッシュする
    # （move_skittleで駒が動いたら必ずクリアする）
    geom_cache = {}
    # get_partial_hit_value（「得点あり失敗・ガシャ」になった場合の期待点数）
    # のキャッシュ。geom_cacheと同じ理由・同じタイミングでクリアする
    partial_hit_cache = {}
    # get_flag_count_for（_other_rate_forに渡す「障害物フラグが立っている
    # 方位の数」）のキャッシュ。geom_cache[n][0]（方位フラグの辞書）が
    # 変わらない間はsum(...)の結果も同じなのに、EV計算のループで候補nの
    # other_rateを毎回計算し直すたびsum()を呼び直していた。geom_cacheと
    # 同じ理由・同じタイミングでクリアする
    flag_count_cache = {}
    # _greedy_valueの結果キャッシュ。盤面（coords_dict）が変わらない間は同じ
    # (score, active_now, depth)に対する評価値は必ず同じになる。50点を超えた
    # 手は点数に関わらず一律25点に戻るため、shortlist中の複数候補が同じ
    # new_score=25に着地することがよくあり、pick_target/_greedy_value内で
    # 同じ局面を何度も再計算していた。move_skittleで盤面が動いたら必ず
    # geom_cacheと一緒にクリアする
    greedy_memo = {}
    # shortlist（近さで絞り込んだ候補）は得点(score)と盤上の的集合(active_tuple)
    # だけで決まり、盤面の座標（coords_dict）にも depth にも personalize にも
    # 依存しない。なのに今まではpick_target/_greedy_valueが呼ばれるたび
    # （move_skittleでの盤面変化に関係なく）毎回ソートし直していた。
    # 同じscoreは別の試行・別のdepth・自分/相手どちらの番でも何度も出てくる
    # （特にバーストで25点に着地するケースが多い）ため、盤面が動いても
    # クリアせず、run_simulation全体で使い回す
    shortlist_cache = {}

    def _get_shortlist(score, active_now, active_tuple, shortlist_size):
        key = (score, active_tuple, shortlist_size)
        cached = shortlist_cache.get(key)
        if cached is not None:
            return cached
        def _closeness_of(n):
            return abs(score + n - 50) if score + n <= 50 else abs(score + n - 25 - 50)
        result = sorted(_non_bust_candidates(score, active_now), key=_closeness_of)[:shortlist_size]
        shortlist_cache[key] = result
        return result

    # get_rate_forのキャッシュキー(d, 障害物フラグをソートしたタプル)。
    # geom_cacheがヒットしている間はdもこのタプルも同じ値になるのに、
    # 以前はrate_memoがヒットする場合でもキー生成のためだけに毎回
    # tuple(sorted(obs.items()))を作り直していた（プロファイルで全体の
    # 7割がget_rate_for、その大半がこの再ソートだと判明）。geom_cacheと
    # 同じタイミングでクリアする
    rate_key_cache = {}
    # df[DIRS].sum(axis=1)（行ごとの密着方位数）はdfが変わらない限り常に同じ
    # 結果になるのに、get_success_rate内で呼ばれるたび計算し直すと
    # pandasのaxis=1方向の合計は遅く、プロファイルで無視できないコストだと
    # 判明した。シミュレーション全体で1回だけ計算して使い回す
    _df_dir_count = df[DIRS].sum(axis=1)

    def get_rate_for(num, coords_dict, personalize=True):
        """現在の配置に基づいてnum番の成功率を計算（キャッシュ付き）。
        personalize=Falseなら過去データとブレンドせず素の値を返す"""
        if num not in geom_cache:
            geom_cache[num] = get_obstacle_info(num, coords_dict)
        obs, close_count, near_count = geom_cache[num]
        if num not in rate_key_cache:
            d = round(coords_dict[num][1] / 0.5) * 0.5
            d = max(3.0, min(10.0, d))
            rate_key_cache[num] = (d, tuple(sorted(obs.items())))
        d, obs_tuple = rate_key_cache[num]
        key = (d, obs_tuple, close_count, near_count, personalize)
        if key not in rate_memo:
            rate_memo[key] = get_success_rate(d, obs, df, close_count, near_count, personalize=personalize, dir_count=_df_dir_count)
        return rate_memo[key]

    def get_partial_hit_value(num, coords_dict):
        """_expected_partial_hit_value（的ごとに周囲の巻き込み候補を毎回
        幾何計算し直す、get_obstacle_infoと同じくらい重い処理）のキャッシュ
        付きラッパー。geom_cache等と同じく盤面が動くまでは使い回し、
        move_skittleで一緒にクリアする"""
        if num not in partial_hit_cache:
            partial_hit_cache[num] = _expected_partial_hit_value(num, coords_dict)
        return partial_hit_cache[num]

    def get_flag_count_for(num, coords_dict):
        """_other_rate_forに渡す「障害物フラグが立っている方位の数」の
        キャッシュ付きラッパー。EV計算のループで同じ候補numのother_rateを
        何度も参照する（_greedy_value・pick_targetどちらからも）ため、
        geom_cache同様に盤面が動くまで使い回す"""
        if num not in flag_count_cache:
            if num not in geom_cache:
                geom_cache[num] = get_obstacle_info(num, coords_dict)
            flag_count_cache[num] = sum(geom_cache[num][0].values())
        return flag_count_cache[num]

    def move_skittle(coords_dict, num):
        """num番のスキットルを倒れた位置に移動"""
        if coords_dict.get(num) is None:
            return
        x, y = coords_dict[num]
        dx, dy = get_fall_offset()
        new_x = max(-2.0, min(2.0, x + dx))
        new_y = max(0.1, min(10.0, y + dy))
        coords_dict[num] = (new_x, new_y)
        geom_cache.clear()
        rate_key_cache.clear()
        greedy_memo.clear()
        partial_hit_cache.clear()
        flag_count_cache.clear()

    def _greedy_value(score, active_now, active_tuple, coords_dict, shortlist_size=8, personalize=True, depth=1):
        """局面の良さの見積もり。depth段階先読みする。depth<=0の時は「近さ×
        成功率」だけの簡易値（従来の計算）。depth>=1の時は、候補ごとに
        「成功した場合」「得点あり失敗・ガシャで部分的に点が入った場合」
        「完全に外した場合」の3通りの次局面をdepth-1段で評価し、それぞれの
        確率で重み付けしたEVを使う（pick_targetのEV計算と同じ考え方を、的選びの
        内部評価にも適用したもの）。
        簡易値だけだと、的を当てた後の残り点数が小さいほど高く評価されて
        しまい、その後に続けやすいかを無視してしまう（実際にはフル
        シミュレーションの真の勝率と逆転するケースがあった）ための修正。
        active_tupleは呼び出し元（pick_target）が1回だけソートした
        tuple(sorted(active_now))。1手先読みの再帰中はactive_now自体が
        変わらない（倒れた的は移動するだけで盤から消えないため）のに、
        再帰のたびにここでソートし直すと無駄が大きい（プロファイルで
        全体の1割前後を占めていた）ため、呼び出し元から渡してもらう"""
        if not active_now:
            return 0.0
        memo_key = (score, active_tuple, shortlist_size, personalize, depth)
        cached = greedy_memo.get(memo_key)
        if cached is not None:
            return cached

        shortlist = _get_shortlist(score, active_now, active_tuple, shortlist_size)

        if depth <= 0:
            # closeness_of(n)をここだけの内側関数として毎回定義し直すと、
            # depth>=1（再帰の途中）の呼び出しでは一度も使わずに捨てる
            # クロージャを387万回分作ることになる（プロファイルで判明）ため、
            # トップレベルの_closenessをこのif節の中だけで直接呼ぶ
            best = -1.0
            for n in shortlist:
                c = get_rate_for(n, coords_dict, personalize) / (1 + _closeness(score, n))
                if c > best:
                    best = c
            greedy_memo[memo_key] = best
            return best

        value_miss = _greedy_value(score, active_now, active_tuple, coords_dict, shortlist_size, personalize, depth - 1)
        best = -1.0
        for n in shortlist:
            rate = get_rate_for(n, coords_dict, personalize)
            # 「成功」でも「完全ミス」でもない「得点あり失敗・ガシャ」の分岐
            # （resolve_partial_hitが実際に処理する側）も期待値に含める。
            # 以前はrate（きれいに成功する確率）とその補集合（＝完全ミス）
            # の2択だけで評価しており、外しても部分的に点が入る可能性を
            # 一切見ていなかった（run_simulationの実際の試行では
            # resolve_partial_hitで正しく得点しているのに、pick_target/
            # _greedy_valueが「どの的を狙うか」を決める段階ではその得点を
            # 無視していた、という食い違いがあった）
            other_rate = _other_rate_for(get_flag_count_for(n, coords_dict))
            new_score = score + n
            if new_score == 50:
                # 簡易値(rate/(1+closeness))のスケールは0〜1（closeness=0・
                # rate=1の時に最大1.0）なので、即勝ちもそれと同じ1.0に揃える。
                # ここを10.0のような規模違いの値にすると、深い先読みで
                # 「数手先に即勝ちの的があるかも」を見つけた時に値が異常に
                # 膨らんでしまう（depthを増やした際に実際に発生した不具合）
                value_success = 1.0
            else:
                if new_score > 50:
                    new_score = 25
                # nを当てても的は盤面から消えず移動するだけなので、次局面の
                # 候補からnを除外しない（除外すると「nを当てた直後にまた
                # ちょうどnを当てれば勝てる」局面を正しく評価できなくなる。
                # 実際にこれが原因で的の優劣を取り違えるケースがあった）
                value_success = _greedy_value(new_score, active_now, active_tuple, coords_dict, shortlist_size, personalize, depth - 1)
            # 得点あり失敗・ガシャになった場合の期待点数を1つの数値に潰して
            # 次局面を評価する近似（本当は候補・本数ごとの分布を評価すべきだが、
            # 1手ごとにその分布をさらに先読みするのは重すぎるため）。
            # ちょうど50に乗る偶然は拾えないが、外れた時の得点のブレ自体は
            # 小さいため実用上の影響は限定的と考えている。
            # なお、周囲0.5m以内に巻き込み候補が1つも無い的（実際の盤面では
            # 過半数を占める）は期待点数が0になり、これは「完全ミス」と全く
            # 同じ局面（スコア・盤面とも不変）なので、わざわざ_greedy_valueを
            # 呼び直さずvalue_missをそのまま使い回す（同じ引数での再帰呼び出し
            # はどのみちgreedy_memoでキャッシュされ結果は同じだが、関数呼び出し
            # 自体の回数を減らせる）
            expected_delta = get_partial_hit_value(n, coords_dict)
            if expected_delta == 0.0:
                value_partial = value_miss
            else:
                partial_score = score + expected_delta
                if partial_score >= 50:
                    value_partial = 1.0 if partial_score == 50 else _greedy_value(25, active_now, active_tuple, coords_dict, shortlist_size, personalize, depth - 1)
                else:
                    value_partial = _greedy_value(round(partial_score), active_now, active_tuple, coords_dict, shortlist_size, personalize, depth - 1)
            miss_rate = max(0.0, 1 - rate - other_rate)
            ev = rate * value_success + other_rate * value_partial + miss_rate * value_miss
            if ev > best:
                best = ev
        greedy_memo[memo_key] = best
        return best

    def pick_target(score, active_now, coords_dict, shortlist_size=8, personalize=True, miss_count=0, active_tuple=None):
        """1手先読みで番号を選ぶ。候補ごとに「成功した場合」「得点あり失敗・
        ガシャで部分的に点が入った場合」「完全に外した場合」それぞれの次局面の
        だいたいの良さ（_greedy_value、先読み無し）を見積もり、それぞれの
        確率で重み付けした期待値が一番高い候補を選ぶ。
        単純な「近さ×成功率」だけだと、残り点数の数字の相性次第で
        バーストしやすい手を選んでしまうことがあったため。
        成功率の計算は重いので、まず近さだけで候補をshortlist_size件に
        絞ってから、その中だけ先読み込みで比較する（高速化）。
        personalize=Falseなら、対戦相手の手番として、過去データとの
        ブレンドをせず距離・密集度だけで決まる素の成功率で評価する。
        miss_countは現在の連続ミス数。2（＝今外したら3連続ミスで即失格）
        の時は、外した場合の価値を「ゲームが続く前提」の_greedy_valueでは
        なく確実な負け(0)として評価する（それ以外の時は従来通り）。
        戻り値は (選んだ番号, その成功率)"""
        # active_now（盤上にある的の番号）はこの呼び出し・再帰全体を通して
        # 変わらないので、ソート済みタプルを1回だけ作って_greedy_valueに渡す
        # （_greedy_value内で毎回ソートし直すのを避けるため）。呼び出し元
        # （run_simulationの試行ループ）側で既に作って使い回している場合は
        # それをそのまま使い、再計算しない
        if active_tuple is None:
            active_tuple = tuple(sorted(active_now))
        shortlist = _get_shortlist(score, active_now, active_tuple, shortlist_size)
        # 外した場合の評価値はどの候補を選んでも同じ（スコア・盤面が
        # 変わらないため）なので、候補ループの外で1回だけ計算する
        if miss_count >= 2:
            value_miss = 0.0
        else:
            value_miss = _greedy_value(score, active_now, active_tuple, coords_dict, shortlist_size, personalize)

        best_n = None
        best_ev = -1.0
        best_rate = 0.0
        for n in shortlist:
            rate = get_rate_for(n, coords_dict, personalize)
            # _greedy_valueと同じく、「得点あり失敗・ガシャ」で部分的に点が
            # 入る可能性もEVに含める（詳しい理由は_greedy_value内のコメント
            # 参照）。この分岐は得点が入った扱いなので、value_missと違い
            # miss_countによるゼロ扱いの対象にはしない（＝ここで点が入れば
            # 連続ミスはリセットされ、確実な負けではなくなるため）
            other_rate = _other_rate_for(get_flag_count_for(n, coords_dict))
            new_score = score + n
            if new_score == 50:
                value_success = 1.0  # 即勝ち。_greedy_valueと同じ0〜1スケールに揃える
            else:
                if new_score > 50:
                    new_score = 25
                # nを当てても的は消えず移動するだけなので、次局面の候補から
                # nを除外しない（_greedy_value内と同じ理由）
                value_success = _greedy_value(new_score, active_now, active_tuple, coords_dict, shortlist_size, personalize)
            expected_delta = get_partial_hit_value(n, coords_dict)
            if expected_delta == 0.0:
                # 巻き込み候補が無い的（実際の盤面では過半数を占める）は
                # 得点あり失敗になってもスコア・盤面は変わらない。ただし
                # 実際の試合では「得点あり失敗」に分類された時点で連続ミス数は
                # リセットされる（巻き込みが0本でも3連続ミス落ちの対象には
                # ならない）ので、miss_count>=2でvalue_missを確実な負け(0)に
                # 上書きしている場合はそれをそのまま使い回せない。その場合だけ
                # 「普通に続いた場合の価値」を別途求める（_greedy_valueの結果は
                # memo化されているので、同じ引数で呼んでも毎回計算し直しには
                # ならない）
                if miss_count >= 2:
                    value_partial = _greedy_value(score, active_now, active_tuple, coords_dict, shortlist_size, personalize)
                else:
                    value_partial = value_miss
            else:
                partial_score = score + expected_delta
                if partial_score >= 50:
                    value_partial = 1.0 if partial_score == 50 else _greedy_value(25, active_now, active_tuple, coords_dict, shortlist_size, personalize)
                else:
                    value_partial = _greedy_value(round(partial_score), active_now, active_tuple, coords_dict, shortlist_size, personalize)
            miss_rate = max(0.0, 1 - rate - other_rate)
            ev = rate * value_success + other_rate * value_partial + miss_rate * value_miss
            if ev > best_ev:
                best_ev = ev
                best_n = n
                best_rate = rate
        return best_n, best_rate

    results = {}

    # 盤面の初期状態（まだ1本も倒れていない状態）でのgeom_cache/rate_key_cache
    # は、どの候補・どの試行で使っても共通（coords_dictが同じなため）。
    # 試行ループの中で毎回空にしてから同じ計算をn_sim回やり直していた
    # （get_obstacle_infoがプロファイルで全体の2割近くを占めていた）ので、
    # ここで1回だけ計算し、各試行の開始時はこの「素の状態」を複製するだけに
    # する（的を倒して盤面が動いたら、move_skittle側で通常通り空にする）
    for _n in base_active:
        get_rate_for(_n, skittle_coords)
        get_partial_hit_value(_n, skittle_coords)
        get_flag_count_for(_n, skittle_coords)
    _pristine_geom_cache = dict(geom_cache)
    _pristine_rate_key_cache = dict(rate_key_cache)
    _pristine_partial_hit_cache = dict(partial_hit_cache)
    _pristine_flag_count_cache = dict(flag_count_cache)

    # 盤上にある的の番号集合（active_now）は、的が倒れても盤から消えずに
    # 移動するだけ（move_skittle参照）なので、run_simulation全体を通して
    # base_active.keys()と常に同じ集合になる。以前は試行ごと・ターンごとに
    # sim_coords.items()を毎回全走査して作り直していたが、集合自体は
    # 常に同じなので1回だけ作って使い回す（active_tupleもソートし直さず
    # 併せて使い回す）
    active_now = list(base_active.keys())
    active_tuple = tuple(sorted(active_now))

    # 安全な（当てても50点を超えない）的が1本でもあれば、バースト確定の的は
    # そもそも推薦候補にしない（_non_bust_candidatesの説明の通り、実際の
    # 試合でわざわざ狙う選手はいないため）。全部バーストする状況だけは
    # 選択の余地がないので、全部を候補に残す
    for target_num in _non_bust_candidates(my_score, base_active.keys()):
        win_count = 0

        for _ in range(n_sim):
            # 各試行ごとに座標をコピー（独立した盤面で進行）
            sim_coords = {n: c for n, c in skittle_coords.items()}
            # 空にするのではなく、初期盤面の内容（_pristine_*）を複製するだけに
            # することで、試行開始直後（まだ1本も倒れていない間）の
            # get_obstacle_info再計算を避ける
            geom_cache.clear()
            geom_cache.update(_pristine_geom_cache)
            rate_key_cache.clear()
            rate_key_cache.update(_pristine_rate_key_cache)
            partial_hit_cache.clear()
            partial_hit_cache.update(_pristine_partial_hit_cache)
            flag_count_cache.clear()
            flag_count_cache.update(_pristine_flag_count_cache)
            greedy_memo.clear()

            ms = my_score
            mm = my_miss

            # 自分の1投目
            my_rate = get_rate_for(target_num, sim_coords)
            my_other_rate = _other_rate_for(get_flag_count_for(target_num, sim_coords))
            result = random.random()
            if result < my_rate:
                ms += target_num
                mm = 0
                move_skittle(sim_coords, target_num)
                if ms == 50:
                    win_count += 1
                    continue
                elif ms > 50:
                    ms = 25
            elif result < my_rate + my_other_rate:
                mm = 0
                delta = resolve_partial_hit(target_num, sim_coords, move_skittle)
                if delta > 0:
                    ms += delta
                    if ms == 50:
                        win_count += 1
                        continue
                    elif ms > 50:
                        ms = 25
            else:
                mm += 1
                if mm >= 3:
                    continue

            # 以降のターン（自分の評価対象の投擲の直後なので、次は相手の番から始まる）
            MAX_TURNS = 80
            # aliveは3連続ミスで失格したかどうか。相手が2人以上いる場合、1人が
            # 失格してもその相手だけがゲームから抜けるだけで、他の相手や自分
            # との勝負は続く（全員が失格して初めて自分の勝ちになる）
            opp_states = [{"score": o["score"], "miss": o["miss"], "alive": True} for o in opponents]
            turn_idx = 1  # 0=自分、1=相手1、2=相手2...

            for _ in range(MAX_TURNS):
                if turn_idx != 0 and not opp_states[turn_idx - 1]["alive"]:
                    # 既に失格した相手の番はスキップする
                    turn_idx = (turn_idx + 1) % (len(opponents) + 1)
                    continue

                if turn_idx == 0:
                    # 自分のターン
                    best, rate2 = pick_target(ms, active_now, sim_coords, miss_count=mm, active_tuple=active_tuple)
                    other_rate2 = _other_rate_for(get_flag_count_for(best, sim_coords))

                    r2 = random.random()
                    if r2 < rate2:
                        ms += best
                        mm = 0
                        move_skittle(sim_coords, best)
                        if ms == 50:
                            win_count += 1
                            break
                        elif ms > 50:
                            ms = 25
                    elif r2 < rate2 + other_rate2:
                        mm = 0
                        delta2 = resolve_partial_hit(best, sim_coords, move_skittle)
                        if delta2 > 0:
                            ms += delta2
                            if ms == 50:
                                win_count += 1
                                break
                            elif ms > 50:
                                ms = 25
                    else:
                        mm += 1
                        if mm >= 3:
                            break
                else:
                    # 相手のターン（turn_idx-1番目の相手）。狙う番号の決め方・
                    # 距離/密集度による難易度は自分と同じロジックを使う（相手
                    # だけ無戦略・障害物無視という不自然な有利/不利が出ない
                    # ように）。ただし成功率は過去データとブレンドしない
                    # （対戦相手の強さがログイン中プレイヤー自身の癖に
                    # 引きずられて人によって変わってしまうのはおかしいため）
                    opp = opp_states[turn_idx - 1]
                    opp_target, opp_rate = pick_target(opp["score"], active_now, sim_coords, personalize=False, miss_count=opp["miss"], active_tuple=active_tuple)
                    other_rate3 = _other_rate_for(get_flag_count_for(opp_target, sim_coords))

                    r3 = random.random()
                    if r3 < opp_rate:
                        opp["score"] += opp_target
                        opp["miss"] = 0
                        move_skittle(sim_coords, opp_target)
                        if opp["score"] == 50:
                            break
                        elif opp["score"] > 50:
                            opp["score"] = 25
                    elif r3 < opp_rate + other_rate3:
                        opp["miss"] = 0
                        delta3 = resolve_partial_hit(opp_target, sim_coords, move_skittle)
                        if delta3 > 0:
                            opp["score"] += delta3
                            if opp["score"] == 50:
                                break
                            elif opp["score"] > 50:
                                opp["score"] = 25
                    else:
                        opp["miss"] += 1
                        if opp["miss"] >= 3:
                            # この相手だけ失格。残りの相手が1人でもまだ
                            # 生きていればゲームは続く。全員失格した時だけ
                            # 自分の勝ちとする
                            opp["alive"] = False
                            if not any(o["alive"] for o in opp_states):
                                win_count += 1
                                break

                # 次のターンへ（自分→相手1→相手2→...→自分→...）
                turn_idx = (turn_idx + 1) % (len(opponents) + 1)

        results[target_num] = win_count / n_sim

    return results

# --- ログイン画面 ---
if 'current_player' not in st.session_state:
    st.session_state.current_player = None
    st.session_state.player_restore_checked = False
    st.session_state.player_saved_to_storage = False
    st.session_state.score_restore_checked = False

# アプリ切り替え等でセッションが切れた場合、ブラウザのlocalStorageから
# 前回ログインしていたプレイヤーを自動復元する（URLと違い他人とは共有されない）
if st.session_state.current_player is None and not st.session_state.player_restore_checked:
    _restored_player = _player_storage_component(action="load", key="player_restore")
    if _restored_player is not None:
        st.session_state.player_restore_checked = True
        if _restored_player:
            _match = db_conn.query(
                "SELECT name FROM players WHERE name = :name",
                params={"name": _restored_player}, ttl=0
            )
            if not _match.empty:
                st.session_state.current_player = _restored_player
        st.rerun()

if st.session_state.current_player is None:
    st.markdown("""
        <style>
        .stApp {
            background: #FFE4B5;
        }
        div[data-testid="stSelectbox"] div[role="group"] {
            background-color: #FFFFFF !important;
            border: 2px solid #8C6239 !important;
            border-radius: 12px !important;
        }
        div[data-testid="stSelectbox"] input {
            background-color: #FFFFFF !important;
            color: #1e293b !important;
        }
        div[data-testid="stSelectbox"] button svg {
            fill: #FF6B35 !important;
        }
        [role="listbox"] {
            background-color: #FFFFFF !important;
            border: 2px solid #8C6239 !important;
        }
        [role="option"] {
            background-color: #FFFFFF !important;
            color: #1e293b !important;
        }
        [role="option"][aria-selected="true"],
        [role="option"]:hover {
            background-color: #FFE4B5 !important;
        }
        div[data-testid="stTextInputRootElement"] {
            background-color: #FFFFFF !important;
            border: 2px solid #FF6B35 !important;
            border-radius: 12px !important;
        }
        div[data-testid="stTextInput"] input {
            background-color: #FFFFFF !important;
            color: #1e293b !important;
        }
        div.stButton > button {
            border-radius: 16px !important;
            font-weight: 700 !important;
            font-size: 16px !important;
            padding: 0.6rem 0.5rem !important;
            border: none !important;
            color: #FF6B35 !important;
            background: #FFFFFF !important;
            transition: transform .08s ease, box-shadow .08s ease;
            box-shadow: 0 2px 0 rgba(255,107,53,0.25);
        }
        div.stButton > button:hover {
            background: #FFF1E6 !important;
        }
        div.stButton > button:active {
            transform: translateY(2px);
            box-shadow: none;
        }
        div.stButton > button[kind="primary"] {
            background: #FF6B35 !important;
            color: #FFFFFF !important;
            border: none !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background: #FF8156 !important;
        }
        </style>
        """, unsafe_allow_html=True)

    import base64 as _base64
    with open("assets/skittles.png", "rb") as _f:
        _skittles_b64 = _base64.b64encode(_f.read()).decode()
    st.markdown(f"""
        <div style="text-align:center;">
            <img src="data:image/png;base64,{_skittles_b64}" width="110" />
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
        <div style="text-align:center; padding: 4px 0 20px;">
            <div style="font-size:26px; font-weight:800; color:#1e293b; line-height:1.3;">
                モルック戦術<br>支援アプリ
            </div>
            <div style="font-size:14px; color:#94a3b8; margin-top:4px; font-weight:600;">
                プレイヤーを選んでスタート！
            </div>
        </div>
        """, unsafe_allow_html=True)

    existing_players = db_conn.query(
        "SELECT name FROM players ORDER BY name", ttl=0
    )['name'].tolist()

    if existing_players:
        st.markdown(
            "<div style='font-size:13px; font-weight:700; color:#94a3b8; margin-bottom:8px;'>"
            "👥 登録済みプレイヤー</div>",
            unsafe_allow_html=True,
        )
        selected_player = st.selectbox(
            "登録済みプレイヤー", existing_players,
            index=None, placeholder="選択してください",
            label_visibility="collapsed",
            filter_mode=None,
        )
        if st.button("このプレイヤーでログイン", type="primary", use_container_width=True):
            if selected_player:
                st.session_state.current_player = selected_player
                st.rerun()
            else:
                st.warning("プレイヤーを選択してください。")
        st.write("")

    st.markdown(
        "<div style='font-size:13px; font-weight:700; color:#94a3b8; margin: 12px 0 8px;'>"
        "➕ 新しいプレイヤーを追加</div>",
        unsafe_allow_html=True,
    )
    new_player_name = st.text_input("プレイヤー名", label_visibility="collapsed", placeholder="名前を入力")
    if st.button("追加してログイン", type="primary", use_container_width=True):
        name = new_player_name.strip()
        if name:
            with db_conn.session as s:
                s.execute(
                    text("INSERT INTO players (name) VALUES (:name) ON CONFLICT (name) DO NOTHING"),
                    {"name": name}
                )
                s.commit()
            st.session_state.current_player = name
            st.rerun()
        else:
            st.warning("名前を入力してください。")

    st.stop()

if not st.session_state.player_saved_to_storage:
    _player_storage_component(
        action="save", player=st.session_state.current_player,
        key=f"player_save_{st.session_state.current_player}",
    )
    st.session_state.player_saved_to_storage = True

if 'player_game_state' not in st.session_state:
    st.session_state.player_game_state = {}

def _score_storage_key():
    return f"molkky_score_{st.session_state.current_player}"

def _mark_score_dirty():
    st.session_state.score_dirty = True

# アプリ切り替え等でセッションが切れた場合、得点はセッション内にしか
# 保持していないため0に戻ってしまう。プレイヤー名の自動復元と同様に、
# ブラウザのlocalStorageから前回の得点状態を一度だけ読み戻す
if not st.session_state.score_restore_checked:
    _restored_score = _score_storage_component(
        action="load", storageKey=_score_storage_key(), key="score_restore",
    )
    if _restored_score is not None:
        st.session_state.score_restore_checked = True
        if isinstance(_restored_score, dict) and _restored_score:
            st.session_state.player_game_state[st.session_state.current_player] = {
                'my_score_game': _restored_score.get('my_score_game', 0),
                'my_miss_game': _restored_score.get('my_miss_game', 0),
                'my_total_score': _restored_score.get('my_total_score', 0),
                'game_message': None,
            }
        st.rerun()

def get_player_state():
    """ログイン中のプレイヤーごとに得点状態を分けて保持する"""
    p = st.session_state.current_player
    if p not in st.session_state.player_game_state:
        st.session_state.player_game_state[p] = {
            'my_score_game': 0,
            'my_miss_game': 0,
            'my_total_score': 0,
            'game_message': None,
        }
    return st.session_state.player_game_state[p]

def _reset_current_game():
    ps = get_player_state()
    ps['my_score_game'] = 0
    ps['my_miss_game'] = 0
    _mark_score_dirty()
    # 前の試合のシミュレーション結果が新しい試合に紛れ込んで見えてしまう
    # ことがないよう、試合の区切り（開始・終了）でクリアする
    st.session_state.pop('sim_top3_result', None)

def _save_own_score_to_db(score, miss):
    """自分の得点・連続ミスをDBに保存する。board_share_partnerで組んだ相手が
    いれば、相手側の画面がこれを読みに行くことで自分の得点が相手にも映る"""
    with db_conn.session as s:
        s.execute(
            text('''INSERT INTO player_scores (player_name, score, miss, updated_at)
                    VALUES (:name, :score, :miss, now())
                    ON CONFLICT (player_name) DO UPDATE SET score = :score, miss = :miss, updated_at = now()'''),
            {"name": st.session_state.current_player, "score": score, "miss": miss}
        )
        s.commit()

def _load_partner_score(partner_name):
    """共有相手の得点・連続ミスをDBから読む。記録がまだ無ければNone。
    自分がこの値を書き込むことは無い（書くのは常に自分自身の名前の行）ため、
    短くキャッシュしても「書いた直後に読み直して古い値が返る」事故は起きない。
    同じ瞬間に複数のフラグメントが同じ相手の得点を別々に取りに行く重複を、
    このキャッシュ1本にまとめて無駄なDBアクセスを減らす"""
    result = db_conn.query(
        "SELECT score, miss FROM player_scores WHERE player_name = :name",
        params={"name": partner_name}, ttl=2
    )
    if result.empty:
        return None
    return int(result.iloc[0]["score"]), int(result.iloc[0]["miss"])

def _notify_partner_of_match_end(partner_name, self_name, self_final_score, result_for_target):
    """自分の試合がちょうど50点到達・3連続ミスのいずれかで終わった瞬間、記録中の
    相手にもそれを伝えるためのイベントをDBに置く。相手側はこれを
    _poll_skittle_layout_from_camera()で検知し、相手自身のmatch_logsにも自動で
    結果を記録する。result_for_targetは相手側が記録すべき勝敗（自分が50点到達で
    勝った場合は相手側は「負け」、自分が3連続ミスで敗北した場合は相手側は「勝ち」）。
    自分の得点はこの時点で渡しておかないと、相手がイベントを検知する頃には
    自分の得点がすでに0にリセットされてしまっている"""
    with db_conn.session as s:
        s.execute(
            text('''INSERT INTO match_win_events
                    (target_player, winner_name, winner_final_score, result_for_target, created_at)
                    VALUES (:target, :self_name, :self_score, :result, now())
                    ON CONFLICT (target_player) DO UPDATE SET
                        winner_name = :self_name, winner_final_score = :self_score,
                        result_for_target = :result, created_at = now()'''),
            {"target": partner_name, "self_name": self_name, "self_score": self_final_score, "result": result_for_target}
        )
        s.commit()

def _consume_win_event(player_name):
    """自分宛てに「相手の試合が終わった」イベントが無いか確認し、あれば取り出して
    消費する（読んだら即削除し、同じイベントを二重処理しないようにする）。
    戻り値は(相手の名前, 相手の最終得点, 自分が記録すべき勝敗)、無ければNone"""
    with db_conn.session as s:
        result = s.execute(
            text('''DELETE FROM match_win_events WHERE target_player = :name
                    RETURNING winner_name, winner_final_score, result_for_target'''),
            {"name": player_name}
        )
        row = result.fetchone()
        s.commit()
    return (row[0], row[1], row[2]) if row is not None else None

def _score_card_html(name, score, miss, icon="👤", dashed=False, placeholder=False, active=None):
    """得点カードのHTML（ユーザー名／大きな得点／連続ミスを表す3つの丸）を組み立てる。
    dashedは共有相手カードであることを示す破線枠、placeholderは相手未設定時の表示。
    activeは「今の番」強調用：Trueなら緑の太枠＋発光、Falseなら薄いグレー枠、
    Noneなら番の概念自体が無い時（共有相手なし）のデフォルト枠"""
    circles = "".join(
        f'<span style="width:15px;height:15px;border-radius:50%;display:inline-block;'
        f'margin:0 3px;background:{"#FF6B35" if i < miss else "transparent"};'
        f'border:2px solid {"#FF6B35" if i < miss else "#e3cfae"};"></span>'
        for i in range(3)
    )
    score_display = "―" if placeholder else f"{score}"
    border_style = "dashed" if dashed else "solid"
    if active is True:
        border_width, border_color, shadow = "3px", "#22C55E", "box-shadow:0 0 12px rgba(34,197,94,.45);"
    elif active is False:
        border_width, border_color, shadow = "2px", "#e5d9c3", ""
    else:
        border_width, border_color, shadow = "2px", "#f1dcb8", ""
    return f'''
    <div style="text-align:center; padding:14px 10px; background:#FFFDF9;
                border-radius:18px; border:{border_width} {border_style} {border_color}; {shadow}">
        <div style="font-size:14px; font-weight:700; color:#9A8C7A; white-space:nowrap;
                    overflow:hidden; text-overflow:ellipsis;">{icon} {name}</div>
        <div style="font-family:'M PLUS Rounded 1c',sans-serif; font-size:50px; font-weight:800;
                    color:#FF6B35; line-height:1.15; margin:2px 0;">{score_display}<span
                    style="font-size:16px; font-weight:600; color:#9A8C7A; margin-left:2px;">点</span></div>
        <div style="margin-top:2px;">{circles}</div>
    </div>
    '''

def _turn_identity():
    """「今どちらの番か」を保存するキー。盤面共有・得点共有と同じ識別子を使う"""
    return _skittle_identity()

def _load_current_turn(identity):
    """保存されている「今の番」をDBから読む。記録がまだ無ければNone"""
    result = db_conn.query(
        "SELECT current_turn FROM pair_turn WHERE identity = :identity",
        params={"identity": identity}, ttl=0
    )
    if result.empty:
        return None
    return result.iloc[0]["current_turn"]

def _load_turn_with_timestamp(identity):
    """「今の番」とその更新日時をまとめて読む。番の交代（＝相手が記録を
    保存した瞬間）をポーリング側で検知するために使う。記録が無ければ
    (None, None)"""
    result = db_conn.query(
        "SELECT current_turn, updated_at FROM pair_turn WHERE identity = :identity",
        params={"identity": identity}, ttl=0
    )
    if result.empty:
        return None, None
    row = result.iloc[0]
    return row["current_turn"], row["updated_at"]

def _set_current_turn(identity, player_name):
    """「今の番」をDBに保存する（記録を保存するたびに相手へ交代させる）"""
    with db_conn.session as s:
        s.execute(
            text('''INSERT INTO pair_turn (identity, current_turn, updated_at)
                    VALUES (:identity, :turn, now())
                    ON CONFLICT (identity) DO UPDATE SET current_turn = :turn, updated_at = now()'''),
            {"identity": identity, "turn": player_name}
        )
        s.commit()

@st.fragment(run_every=5)
def _render_score_section(my_name, my_score, my_miss):
    """自分の得点カード・共有相手の得点カードをまとめて5秒おきに表示し直す。
    run_every内でst.rerun()を呼んでいないため、このフラグメント自身の再描画
    だけで完結し、画面1の投擲記録ボタンの処理中にアプリ全体を巻き込んで
    再実行してしまう心配がない（カメラ配置のポーリングを画面1で止めている
    理由と同じ問題を避けるため）。自分のカードの枠は「今の番」に応じて緑に
    強調／グレーに沈めるので、2枚のカードを同じタイミングで更新する必要が
    あり、1つのフラグメントにまとめている"""
    partner = st.session_state.get('board_share_partner')
    current_turn = _load_current_turn(_turn_identity()) if partner else None
    my_turn = (not partner) or current_turn is None or current_turn == my_name

    st.markdown(
        _score_card_html(my_name, my_score, my_miss, active=(my_turn if partner else None)),
        unsafe_allow_html=True,
    )
    st.write("")

    if not partner:
        st.markdown(
            _score_card_html("共有相手なし", 0, 0, icon="🔗", dashed=True, placeholder=True),
            unsafe_allow_html=True,
        )
        st.write("")
        return
    partner_data = _load_partner_score(partner)
    p_score, p_miss = partner_data if partner_data is not None else (0, 0)
    st.markdown(
        _score_card_html(partner, p_score, p_miss, icon="🤝", dashed=True, active=not my_turn),
        unsafe_allow_html=True,
    )
    st.write("")

@st.fragment(run_every=5)
def _opponent1_inputs(opp):
    """シミュレーター画面の「相手1」の得点・連続ミス入力。board_share_partnerで
    組んだ相手がいれば、相手が自分の端末で記録した最新の得点を5秒おきに取り込んで
    スライダー/ラジオボタンの値に反映する。「前回自動反映した値」を覚えておき、
    それと変わっていない間は上書きしない＝ユーザーが手動で値を変えても、相手が
    次に新しく記録するまではその手動の値のまま。_show_partner_score()と同じ理由で
    st.rerun()は呼ばず、このフラグメント自身の再描画だけで完結させている"""
    partner = st.session_state.get('board_share_partner')
    if partner and partner != st.session_state.get('_opp1_synced_partner'):
        # 共有相手を切り替えた直後は、前の相手から自動反映した値を引きずらない
        # よう、同期済みマーカーを一旦クリアしてから新しい相手の値で取り直す
        st.session_state['_opp1_synced_partner'] = partner
        st.session_state['_opp1_synced_score'] = None
        st.session_state['_opp1_synced_miss'] = None
    if partner:
        partner_data = _load_partner_score(partner)
        p_score, p_miss = partner_data if partner_data is not None else (0, 0)
        if st.session_state.get('_opp1_synced_score') != p_score:
            st.session_state['opp_score_0'] = p_score
            st.session_state['_opp1_synced_score'] = p_score
        if st.session_state.get('_opp1_synced_miss') != p_miss:
            st.session_state['opp_miss_0'] = p_miss
            st.session_state['_opp1_synced_miss'] = p_miss

    st.write("**相手1**" + (f"（🤝 {partner} と自動連携中）" if partner else ""))
    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        st.session_state.opponents[0]["score"] = st.slider(
            "相手1の得点", 0, 50, opp["score"], key="opp_score_0")
        if st.session_state.experiment["recording"]:
            exp = st.session_state.experiment
            new_opp_score = st.session_state.opponents[0]["score"]
            if new_opp_score == 25 and exp["opp_score_prev"] > 25:
                exp["opp_bounce_count"] += 1
            if new_opp_score != exp["opp_score_prev"]:
                exp["opp_score_prev"] = new_opp_score
                # ここは@st.fragment(run_every=5)内（スライダー操作もフラグメント単体の
                # 再実行になる）なので、メインスクリプト冒頭の保存チェックを素通りする。
                # _reset_match_counters()と同じ理由でここでも明示的に保存しておく
                _save_experiment_state(st.session_state.current_player, exp)
                st.session_state._experiment_last_saved = dict(exp)
    with col2:
        st.session_state.opponents[0]["miss"] = st.radio(
            "相手1の連続ミス回数", [0, 1, 2], horizontal=True,
            index=opp["miss"], key="opp_miss_0")
    with col3:
        st.write("")
        st.write("")
        if len(st.session_state.opponents) > 1:
            if st.button("－", key="del_opp_0"):
                st.session_state.opponents.pop(0)
                st.rerun()

# --- 実験データ収集用の状態 ---
def _default_experiment_state():
    return {
        "recording": False,
        "match_number": 1,
        "condition": "アプリあり",
        "throw_count": 0,
        "my_bounce_count": 0,
        "opp_bounce_count": 0,
        "opp_score_prev": 0,
        "miss_loss": False,
    }

def _load_experiment_state(player_name):
    """評価実験の状態（記録中かどうか含む）をDBから読む。保存が無ければNone。
    session_stateだけに持たせていると、ブラウザをリロードしただけで
    セッションが作り直され「記録中」が勝手に終了してしまうため、プレイヤー名に
    紐づけてDBにも保存しておき、リロード後も同じプレイヤーなら復元する"""
    result = db_conn.query(
        '''SELECT recording, match_number, condition, throw_count, my_bounce_count,
                  opp_bounce_count, opp_score_prev, miss_loss
           FROM experiment_state WHERE player_name = :name''',
        params={"name": player_name}, ttl=0
    )
    if result.empty:
        return None
    row = result.iloc[0]
    return {
        "recording": bool(row["recording"]),
        "match_number": int(row["match_number"]),
        "condition": row["condition"],
        "throw_count": int(row["throw_count"]),
        "my_bounce_count": int(row["my_bounce_count"]),
        "opp_bounce_count": int(row["opp_bounce_count"]),
        "opp_score_prev": int(row["opp_score_prev"]),
        "miss_loss": bool(row["miss_loss"]),
    }

def _save_experiment_state(player_name, exp):
    with db_conn.session as s:
        s.execute(
            text('''INSERT INTO experiment_state
                        (player_name, recording, match_number, condition, throw_count,
                         my_bounce_count, opp_bounce_count, opp_score_prev, miss_loss, updated_at)
                    VALUES (:name, :recording, :match_number, :condition, :throw_count,
                            :my_bounce_count, :opp_bounce_count, :opp_score_prev, :miss_loss, now())
                    ON CONFLICT (player_name) DO UPDATE SET
                        recording = :recording, match_number = :match_number, condition = :condition,
                        throw_count = :throw_count, my_bounce_count = :my_bounce_count,
                        opp_bounce_count = :opp_bounce_count, opp_score_prev = :opp_score_prev,
                        miss_loss = :miss_loss, updated_at = now()'''),
            {
                "name": player_name,
                "recording": exp["recording"],
                "match_number": exp["match_number"],
                "condition": exp["condition"],
                "throw_count": exp["throw_count"],
                "my_bounce_count": exp["my_bounce_count"],
                "opp_bounce_count": exp["opp_bounce_count"],
                "opp_score_prev": exp["opp_score_prev"],
                "miss_loss": exp["miss_loss"],
            }
        )
        s.commit()

if "experiment" not in st.session_state:
    st.session_state.experiment = (
        _load_experiment_state(st.session_state.current_player) or _default_experiment_state()
    )
    # 直後の比較用に、読み込んだ（＝DBに保存済みの）時点のコピーを控えておく。
    # dict(...)で複製しないとexperimentそのものへの参照になり、以降の
    # ミューテーションがこちらにも伝播して比較が常に一致してしまう
    st.session_state._experiment_last_saved = dict(st.session_state.experiment)
if "pending_throw_snapshot" not in st.session_state:
    st.session_state.pending_throw_snapshot = {}

# experimentは色々な場所で書き換えられるため、書き換え箇所ごとに保存を
# 呼ぶのではなく、ここで毎回のスクリプト実行ごとに1回だけ確認する（st.rerun()の
# 直前に限らず、どこで変更されても取りこぼさないため）。ただし実際に前回の
# 保存内容と差分が無ければDBへは書きに行かない（無関係な操作でも毎回
# 書き込みが走ってしまい重くなっていたため）
if st.session_state.experiment != st.session_state._experiment_last_saved:
    _save_experiment_state(st.session_state.current_player, st.session_state.experiment)
    st.session_state._experiment_last_saved = dict(st.session_state.experiment)

def _reset_experiment_session():
    """ユーザー切り替え時に評価実験の状態（記録中かどうかを含む）を引き継がないようにする。
    ここでは次にログインするプレイヤー自身のDB上の状態を再度読み込ませたいので、
    固定のデフォルト値ではなくsession_stateのキー自体を消す（次の描画で
    上のif文が再度走り、その時点のcurrent_playerに応じて正しく復元される）"""
    st.session_state.pop('experiment', None)
    st.session_state.pending_throw_snapshot = {}

def _reset_match_counters():
    """試合番号・カウンターをリセットする。次の試合の条件（あり/なし）は
    自動で反転させる。ただしkotaだけは常に「アプリなし」に固定する"""
    exp = st.session_state.experiment
    exp["match_number"] += 1
    exp["throw_count"] = 0
    exp["my_bounce_count"] = 0
    exp["opp_bounce_count"] = 0
    exp["opp_score_prev"] = 0
    exp["miss_loss"] = False
    if st.session_state.current_player == "kota":
        exp["condition"] = "アプリなし"
    else:
        exp["condition"] = "アプリなし" if exp["condition"] == "アプリあり" else "アプリあり"
    st.session_state.pending_throw_snapshot = {}
    # ここは@st.fragment(run_every=5)の_poll_skittle_layout_from_camera()
    # （相手の試合終了通知を検知した場合）からも呼ばれる。フラグメント単体の
    # 再実行はメインスクリプト冒頭の保存チェック（experiment != _experiment_last_saved
    # の時だけDBに保存）を素通りするため、ここで保存しておかないとメモリ上だけの
    # リセットになり、次の通常の（フルスクリプトの）再実行が来る前にアプリが
    # 再起動・セッション切断した場合、リセット前の古い値がDBから復元されてしまう
    # （実際に match_logs の試合番号15の2行で、2試合分のカウンタが混ざって
    # 記録される事故として発覚した）
    _save_experiment_state(st.session_state.current_player, exp)
    st.session_state._experiment_last_saved = dict(exp)

def _log_match_end(result, notify_partner=False, opp_final_score=None, result_for_target="負け"):
    """試合の結果をmatch_logsに記録する。notify_partner=True（＝50点到達の
    自動勝利、または3連続ミスの自動敗北）の場合は、記録中の相手にも試合終了
    イベントを通知し、相手側のポーリングで相手自身の結果（result_for_target、
    デフォルトは「負け」＝自分が勝った場合。自分が3連続ミスで負けた場合は
    相手側は「勝ち」になるのでresult_for_target="勝ち"を渡す）も自動で記録
    されるようにする。opp_final_scoreは、相手からのイベントを受けて自分の
    結果を記録する側から呼ばれる時に使う：この時点で相手の得点をDBから
    読み直すと、相手はすでに自分の得点を0にリセットした後なので、イベント
    発生時に渡された確定値をそのまま使う必要がある"""
    exp = st.session_state.experiment
    # リセットする前（＝この試合が終わった瞬間）の得点を記録する。勝ちの場合は
    # 自分の最終得点は定義上ちょうど50になる
    ps = get_player_state()
    _partner = st.session_state.get('board_share_partner')
    if opp_final_score is not None:
        _opp_final_score = opp_final_score
    elif _partner:
        _partner_live = _load_partner_score(_partner)
        _opp_final_score = _partner_live[0] if _partner_live else 0
    else:
        _opp_final_score = st.session_state.opponents[0]['score']
    append_match_log({
        "ユーザーID": st.session_state.current_player,
        "試合番号": exp["match_number"],
        "条件": exp["condition"],
        "勝敗": result,
        "25点戻り回数（自分）": exp["my_bounce_count"],
        "25点戻り回数（相手）": exp["opp_bounce_count"],
        "3連続ミスによる敗北": "あり" if exp["miss_loss"] else "なし",
        "総投擲数": exp["throw_count"],
        "タイムスタンプ": _now_jst().strftime("%Y-%m-%d %H:%M:%S"),
        "自分の最終得点": ps['my_score_game'],
        "相手の最終得点": _opp_final_score,
    })
    if notify_partner and _partner:
        _notify_partner_of_match_end(_partner, st.session_state.current_player, ps['my_score_game'], result_for_target)
    _reset_match_counters()
    _reset_current_game()

# --- メニュー ---
if st.query_params.get("page") == "sim":
    st.session_state['_page'] = "🤖 AI戦術提示シミュレーター"

if "board_share_partner" not in st.session_state:
    # 共有相手の選択はプレイヤー名に紐づけてDBに保存（ブラウザのlocalStorage
    # ではなく）。再読み込みやブラウザ・端末が変わっても、同じ名前でログイン
    # すれば前回選んだ相手が復元される
    _share_row = db_conn.query(
        "SELECT share_partner FROM players WHERE name = :name",
        params={"name": st.session_state.current_player}, ttl=0
    )
    st.session_state.board_share_partner = (
        _share_row.iloc[0]["share_partner"]
        if not _share_row.empty and _share_row.iloc[0]["share_partner"] else None
    )

with st.container(key="menu_switch_row"):
    _page_options = ["🎯 投擲データ記録", "🤖 AI戦術提示シミュレーター", "📋 評価実験"]
    _current_page = st.session_state.get('_page', _page_options[0])
    page = st.radio(
        "メニューを切り替え",
        _page_options,
        horizontal=True,
        index=_page_options.index(_current_page) if _current_page in _page_options else 0,
        label_visibility="collapsed",
        key="nav_radio",
    )
st.session_state['_page'] = page
# ここはフラグメント単体の再実行では通らない（通常のフルスクリプト実行の
# 時だけ）ので、「前回フルで描画したページ」として使える。ページ切り替え
# 直後かどうかを_poll_skittle_layout_from_camera()から判定するのに使う
_just_navigated = page != st.session_state.get('_last_full_page')
st.session_state['_last_full_page'] = page

@st.dialog("試合結果を記録")
def _match_end_dialog():
    result = st.radio("勝敗", ["勝ち", "負け"], horizontal=True)
    if st.button("記録する", type="primary", use_container_width=True):
        _log_match_end(result)
        st.toast("試合結果を記録しました！", icon="✅")
        st.rerun()

# スマホでの横スクロールを防ぐ（両画面共通）
st.markdown("""
    <style>
    html, body {
        overflow-x: hidden !important;
        max-width: 100vw !important;
    }
    .block-container {
        max-width: 100vw !important;
        overflow-x: hidden !important;
        padding-top: 1rem !important;
        padding-bottom: 100px !important;
    }
    .st-key-menu_switch_row {
        position: fixed !important;
        left: 0;
        right: 0;
        bottom: 0;
        width: 100%;
        z-index: 9999;
        margin: 0 !important;
        background: #FFFFFF;
        border-top: 1px solid #FFD8A8;
        box-shadow: 0 -2px 10px rgba(0, 0, 0, 0.08);
        padding: 4px 4px calc(4px + env(safe-area-inset-bottom)) 4px !important;
        touch-action: manipulation;
    }
    .st-key-menu_switch_row * {
        touch-action: manipulation;
        -webkit-tap-highlight-color: transparent;
    }
    .st-key-menu_switch_row .stElementContainer {
        margin: 0 !important;
        width: 100% !important;
    }
    .st-key-menu_switch_row div[data-testid="stRadio"] {
        width: 100% !important;
    }
    .st-key-menu_switch_row div[data-testid="stRadioGroup"] {
        display: flex;
        width: 100%;
        gap: 0;
    }
    .st-key-menu_switch_row label[data-testid="stRadioOption"] {
        flex: 1 1 0;
        display: flex;
        justify-content: center;
        align-items: center;
        margin: 0 !important;
        padding: 8px 2px !important;
        border-radius: 10px;
    }
    .st-key-menu_switch_row label[data-testid="stRadioOption"] > div > div > div:not([data-testid="stMarkdownContainer"]) {
        display: none !important;
    }
    .st-key-menu_switch_row label[data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] p {
        font-size: 0 !important;
        line-height: 0 !important;
        margin: 0 !important;
        width: 54px;
        height: 54px;
        background-repeat: no-repeat;
        background-position: center;
        background-size: contain;
    }
    .st-key-menu_switch_row label[data-testid="stRadioOption"][data-selected="true"] {
        background: #FFE4B5;
    }
    div[data-testid="stMarkdownContainer"] hr {
        margin: 12px 0 !important;
    }
    </style>
    """, unsafe_allow_html=True)

st.markdown(f"""
    <style>
    .st-key-menu_switch_row label[data-testid="stRadioOption"]:nth-child(1) [data-testid="stMarkdownContainer"] p {{
        background-image: url({_nav_icon_data_uri("record.png")});
    }}
    .st-key-menu_switch_row label[data-testid="stRadioOption"]:nth-child(2) [data-testid="stMarkdownContainer"] p {{
        background-image: url({_nav_icon_data_uri("simulator.png")});
    }}
    .st-key-menu_switch_row label[data-testid="stRadioOption"]:nth-child(3) [data-testid="stMarkdownContainer"] p {{
        background-image: url({_nav_icon_data_uri("experiment.png")});
    }}
    </style>
    """, unsafe_allow_html=True)

@st.cache_data(ttl=60)
def load_data(player):
    return db_conn.query(
        "SELECT * FROM throw_logs WHERE player = :player", params={"player": player}, ttl=0
    )

def render_swipeable_history(subset_df, max_height=None, key=None):
    """投擲履歴を1行ずつ表示し、左にスワイプすると削除ボタンが出るコンポーネント"""
    if subset_df.empty:
        return

    rows = [
        {
            "id": int(row['id']),
            "timestamp": row['timestamp'],
            "target_label": row['狙った番号'],
            "dist_label": row['距離'],
            "result_label": row['結果'],
        }
        for _, row in subset_df.iterrows()
    ]

    nonce_key = f"_swipe_nonce_{key}"
    if nonce_key not in st.session_state:
        st.session_state[nonce_key] = 0

    deleted_id = _swipe_history_component(
        rows=rows,
        maxHeight=max_height,
        key=f"swipe_{key}_{st.session_state[nonce_key]}",
        default=None,
    )

    if deleted_id:
        with db_conn.session as s:
            s.execute(text("DELETE FROM throw_logs WHERE id = :id"), {"id": int(deleted_id)})
            s.commit()
        st.session_state[nonce_key] += 1
        st.cache_data.clear()
        st.rerun()

# --- 状態管理 ---
if 'obstacles' not in st.session_state:
    st.session_state.obstacles = {
        'nw': False, 'n': False, 'ne': False,
        'w': False,  'e': False,
        'sw': False, 's': False, 'se': False
    }

if 'fullscreen' not in st.session_state:
    st.session_state.fullscreen = False

if 'palette_open' not in st.session_state:
    st.session_state.palette_open = True

def _skittle_identity():
    """盤面の保存キーの元になる「実質的な持ち主」。共有相手を選んでいれば
    2人の名前をソートして組み合わせたペア識別子（相手も同じ人を選べば
    同じ識別子になり、盤面を共有できる）、選んでいなければ自分の名前単体"""
    partner = st.session_state.get('board_share_partner')
    if partner:
        return "pair:" + "_".join(sorted([st.session_state.current_player, partner]))
    return "solo:" + st.session_state.current_player

def _load_skittle_layout_from_db(identity):
    """DBに保存された盤面配置と更新日時を読み込む。保存が無ければ(None, None)"""
    result = db_conn.query(
        "SELECT coords, updated_at FROM skittle_layouts WHERE identity = :identity",
        params={"identity": identity}, ttl=0
    )
    if result.empty:
        return None, None
    return json.loads(result.iloc[0]["coords"]), result.iloc[0]["updated_at"]

def _save_skittle_layout_to_db(identity, coords_list):
    """盤面配置をDBに保存（無ければ作成、あれば上書き）。共有相手を選んだ
    2人は同じidentityになるので、別端末・別ブラウザでも次に自分が操作した
    タイミングで相手が保存した最新の盤面を読み込める"""
    with db_conn.session as s:
        s.execute(
            text('''INSERT INTO skittle_layouts (identity, coords, updated_at)
                    VALUES (:identity, :coords, now())
                    ON CONFLICT (identity) DO UPDATE SET coords = :coords, updated_at = now()'''),
            {"identity": identity, "coords": json.dumps(coords_list)}
        )
        s.commit()

def _force_sync_skittle_layout():
    """番の交代待ちのルールを無視して、カメラが今検知している最新の配置を
    自分の画面へ即座に反映する。試合開始直後（まだ番の交代が一度も
    起きておらず、保留の仕組みでは配置を拾えない、かつ誰もまだ投げていない
    ので保護すべき状態も無い）と、「🔄 マップ更新」ボタン（押した本人が
    明示的に最新状態を見たい、という操作なので保留を迂回してよいと
    判断している）から呼ばれる。なお、投げた後・記録を保存する前に
    このボタンを押すと、今まさに記録しようとしている投擲の障害物判定・
    距離自動入力が「投げた後」の配置に基づいて行われてしまうリスクが
    あるが、そのような操作はしない運用前提で許容している"""
    _coords, _updated_at = _load_skittle_layout_from_db(_skittle_identity())
    _new_coords = {num: None for num in range(1, 13)}
    for item in (_coords or []):
        _n = item.get("n")
        if _n and 1 <= _n <= 12:
            _new_coords[_n] = (item["x"], item["y"])
    st.session_state.skittle_m_coords = _new_coords
    st.session_state.pending_camera_coords = None
    st.session_state.last_target_no_for_autofill = None
    # canvas_versionを進めてcanvas_keyを変えないと、画面2のst_canvasは
    # initial_drawingをcanvas_version変化時にしか取り込まないため、
    # skittle_m_coordsをここで更新しても見た目には反映されない
    # （「マップ更新」ボタンを押しても表示が切り替わらない、という形で発覚）
    st.session_state['canvas_version'] = st.session_state.get('canvas_version', 0) + 1
    if _updated_at is not None:
        st.session_state.skittle_layout_last_seen = _updated_at
    if st.session_state.get('board_share_partner'):
        _, _turn_updated_at = _load_turn_with_timestamp(_turn_identity())
        if _turn_updated_at is not None:
            st.session_state.turn_last_seen = _turn_updated_at

if "skittle_m_coords" not in st.session_state:
    st.session_state.skittle_m_coords = {num: None for num in range(1, 13)}
    st.session_state.skittle_layout_restore_checked = False
    st.session_state.skittle_layout_identity = _skittle_identity()

if st.session_state.get('skittle_layout_identity') != _skittle_identity():
    # 盤面の実質的な持ち主（共有相手込み）が変わったら、前の盤面を
    # メモリ上にも残さない（共有相手が同じままなら変わらないので維持される）
    st.session_state.skittle_m_coords = {num: None for num in range(1, 13)}
    st.session_state.skittle_layout_restore_checked = False
    st.session_state.skittle_layout_identity = _skittle_identity()
    # 距離・障害物配置の自動入力も、前の盤面を基準にした値を引き継がせない
    st.session_state.last_target_no_for_autofill = None
    # 「今の番」の更新日時の見た目上の比較対象も、識別子（共有相手）が
    # 変わったらリセットする（別のpair_turn行と比較しても意味が無いため）
    st.session_state.pop('turn_last_seen', None)

if not st.session_state.get('skittle_layout_restore_checked', True):
    _restored_layout, _restored_updated_at = _load_skittle_layout_from_db(_skittle_identity())
    st.session_state.skittle_layout_restore_checked = True
    st.session_state.skittle_layout_last_seen = _restored_updated_at
    if _restored_layout:
        _new_coords = {num: None for num in range(1, 13)}
        for item in _restored_layout:
            _n = item.get("n")
            if _n and 1 <= _n <= 12:
                _new_coords[_n] = (item["x"], item["y"])
        st.session_state.skittle_m_coords = _new_coords
    # 配置の復元が完了したら、狙う番号の自動入力を復元後のマップで再評価させる
    st.session_state.last_target_no_for_autofill = None
    st.rerun()

def _mark_skittle_layout_dirty():
    """配置の保存を予約する。直後にst.rerun()する呼び出し元が多く、
    その場でコンポーネントを呼ぶとiframeの読み込み中に中断されてしまうため、
    次の（rerunに追われない）描画まで保存を遅延させる。"""
    st.session_state.skittle_layout_dirty = True

if st.session_state.get('skittle_layout_dirty'):
    coords_list = [
        {"n": n, "x": c[0], "y": c[1]}
        for n, c in st.session_state.skittle_m_coords.items() if c
    ]
    _save_skittle_layout_to_db(_skittle_identity(), coords_list)
    st.session_state.skittle_layout_dirty = False

def _apply_pending_camera_coords():
    """pending_camera_coordsをskittle_m_coordsへ反映する。保留が無ければ
    何もしない（falseを返す）"""
    if st.session_state.get('pending_camera_coords') is None:
        return False
    st.session_state.skittle_m_coords = st.session_state.pending_camera_coords
    st.session_state.pending_camera_coords = None
    st.session_state.last_target_no_for_autofill = None
    return True

@st.fragment(run_every=5)
def _poll_skittle_layout_from_camera():
    """カメラ側（live計測システム）が盤面を更新していないか5秒おきに確認する。
    更新日時が前回見た値と変わっていたら読み込み直すが、検知した配置は
    まず全員（自分の番でも相手の番でも）pending_camera_coordsに保留する
    だけで、アプリが実際に使うskittle_m_coordsにはまだ反映しない（ただし、
    今の盤面に何も配置されていない＝保護すべき「投げる前の状態」がまだ
    存在しない場合は、保留せずそのまま反映する。新しい試合の最初の1回
    だけ発生するケースで、これが無いと誰かが最初の投擲を記録するまで
    初期配置が誰の画面にも一切出ない、という問題があったため）。
    実際にskittle_m_coordsへ反映する（＝盤面が次の状態へ進む）タイミングは、
    今の番の人（これから記録する人）が「記録を保存する」ボタンを押した
    瞬間に限定し、記録待ちの相手も「番が交代した」ことをここで検知した
    瞬間に合わせて同時に反映する。これにより、二人が見ている盤面が
    ずれている時間帯（相手が先に見えてしまい、記録する側はまだ保留中、
    という状態）を無くしている。
    盤面共有相手がいない（ソロ）場合は、今まで通り自分の「記録を保存する」
    が唯一の反映タイミングになる（ここでは保留するだけで反映しない）。"""
    # このフラグメントは何も変化が無い時は見た目の要素を一切出さない
    # （ログだけの処理）が、要素を何も出さないフラグメントをStreamlitが
    # 「まだ描画中」とみなし、5秒おきの再実行のたびに一瞬だけ高さ十数pxの
    # スケルトン（読み込み中）プレースホルダーを挟んでしまい、その分だけ
    # ページ全体のスクロール位置がガタつく不具合があった。st.empty()で
    # 常に「空である」ことを明示しておくと、このスケルトン表示を出さなく
    # なり、ガタつきが解消される
    st.empty()

    # 共有相手の試合がちょうど50点到達・3連続ミスのいずれかで自動的に終了した
    # 場合、こちら側にもそれを伝えるイベントが無いか確認する。あれば（記録中
    # なら）自分のmatch_logsにも自動で結果（result_for_target。相手が50点
    # 到達で勝った場合は自分が「負け」、相手が3連続ミスで負けた場合は自分が
    # 「勝ち」）を記録し、次の試合へ進める。これが無いと、イベントを送った側
    # だけmatch_logsに記録が残り、受け取る側は手動で「試合終了」ダイアログを
    # 操作しない限り記録が残らなかった
    _win_event = _consume_win_event(st.session_state.current_player)
    if _win_event is not None:
        _opp_name, _opp_final_score, _result_for_me = _win_event
        _exp_for_loss = st.session_state.get('experiment')
        if _exp_for_loss and _exp_for_loss.get('recording'):
            _log_match_end(_result_for_me, opp_final_score=_opp_final_score)
        if page != "🎯 投擲データ記録":
            # 投擲データ記録画面では、他の操作中にst.rerun()が割り込むと
            # 二重記録等の実害があり得るため強制rerunしない（_apply_pending_camera_coords
            # 周りの既存の配慮と同じ理由）。match_logsへの記録自体はこの時点で
            # 既に完了しているので、見た目への反映が自分の次の操作まで
            # 遅れるだけで実害はない
            st.rerun()

    _coords, _updated_at = _load_skittle_layout_from_db(_skittle_identity())
    if _updated_at is not None and _updated_at != st.session_state.get('skittle_layout_last_seen'):
        st.session_state.skittle_layout_last_seen = _updated_at
        _new_coords = {num: None for num in range(1, 13)}
        for item in (_coords or []):
            _n = item.get("n")
            if _n and 1 <= _n <= 12:
                _new_coords[_n] = (item["x"], item["y"])
        st.session_state.pending_camera_coords = _new_coords
        if not any(st.session_state.skittle_m_coords.values()):
            _apply_pending_camera_coords()

        # 記録中（評価実験で試合をスタートしている間）だけ、カメラが送ってきた
        # この配置をスプレッドシートにも自動で残す（「📍 配置を記録する」ボタンを
        # 手動で押す代わり）。この関数は冒頭のupdated_atチェックで同じ更新を
        # 2回処理しないようになっているので、ここでの二重記録は起きない。
        # これはアプリの表示状態（skittle_m_coords）とは別枠の記録なので、
        # pending化の影響は受けず今まで通り検知のたびに記録する
        _exp = st.session_state.get('experiment')
        if _exp and _exp.get('recording'):
            append_skittle_snapshot({
                "ユーザーID": st.session_state.current_player,
                "タイムスタンプ": _now_jst().strftime("%Y-%m-%d %H:%M:%S"),
                "試合番号": _exp["match_number"],
                "条件": _exp["condition"],
                "スキットル配置": _coords_json(_new_coords),
            })

    _partner = st.session_state.get('board_share_partner')
    if not _partner:
        return

    _, _turn_updated_at = _load_turn_with_timestamp(_turn_identity())
    if _turn_updated_at is None or _turn_updated_at == st.session_state.get('turn_last_seen'):
        return
    st.session_state.turn_last_seen = _turn_updated_at

    # 番の交代（＝誰かが保存した瞬間）を検知したタイミングで保留分を反映する。
    # 今の番が誰になったかは関係ない（交代＝保存が起きた、という事実だけが重要）
    if not _apply_pending_camera_coords():
        return

    if page == "🎯 投擲データ記録":
        # 投擲データ記録画面では、他の操作中にst.rerun()が割り込むと二重記録等の
        # 実害があり得るため、この画面でだけは強制rerunしない（相手の番でも）。
        # session_stateの更新はここまでで済んでいるので、自分の次の操作による
        # 通常のrerunで自然に画面へ反映される
        return
    # canvas_versionを進めてcanvas_keyを変える。これをしないと画面2のst_canvasが
    # 古いキーのまま＝古い内部状態を表示し続けてしまう
    st.session_state['canvas_version'] = st.session_state.get('canvas_version', 0) + 1
    if _just_navigated:
        # 他の画面から今まさに画面2・3へ切り替わった直後のフルスクリプト
        # 実行の中でここに来た場合、st.rerun()で全体をもう一周させなくても、
        # この後に続くページ本体の描画がこのスクリプト実行内でそのまま
        # 新しいcanvas_versionを拾って描画される。ここで強制rerunすると
        # 無駄にもう1回フル実行が走り、画面1→2の遷移が体感で遅くなっていた
        return
    st.rerun()

_poll_skittle_layout_from_camera()

if st.session_state.get('score_dirty'):
    _ps_for_save = get_player_state()
    _score_storage_component(
        action="save",
        data={
            "my_score_game": _ps_for_save['my_score_game'],
            "my_miss_game": _ps_for_save['my_miss_game'],
            "my_total_score": _ps_for_save['my_total_score'],
        },
        storageKey=_score_storage_key(), key="score_save",
    )
    _save_own_score_to_db(_ps_for_save['my_score_game'], _ps_for_save['my_miss_game'])
    st.session_state.score_dirty = False

if "opponents" not in st.session_state:
    st.session_state.opponents = [{"score": 0, "miss": 0}]  # デフォルト1人

def render_theme_css():
    """全画面共通の配色テーマ（暖色背景＋オレンジのアクセント）"""
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=M+PLUS+Rounded+1c:wght@800&display=swap');
        .stApp {
            background: #FFE4B5;
        }
        /* Streamlit標準の「実行中」ステータス表示は、常に画面の固定位置に
           出す（レイアウトの通常の流れに影響しないようにする）。5秒おきの
           バックグラウンド更新や、時間のかかるAIシミュレーション実行中に、
           万一この表示が本文を押し下げる位置に出てしまう余地を無くすため */
        .stStatusWidget {
            position: fixed !important;
            top: 0.5rem !important;
            right: 0.5rem !important;
            z-index: 9999 !important;
        }
        div.stButton > button {
            border-radius: 14px !important;
            font-weight: 700 !important;
            border: none !important;
            color: #FF6B35 !important;
            background: #FFFFFF !important;
            transition: transform .08s ease, box-shadow .08s ease;
            box-shadow: 0 2px 0 rgba(255,107,53,0.25);
        }
        div.stButton > button:hover {
            background: #FFF1E6 !important;
        }
        div.stButton > button:active {
            transform: translateY(2px);
            box-shadow: none;
        }
        div.stButton > button[kind="primary"] {
            background: #FF6B35 !important;
            color: #FFFFFF !important;
            border: none !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background: #FF8156 !important;
        }
        div.stButton > button:disabled {
            background: #FFFFFF !important;
            border: 2px dashed #E8C99B !important;
            color: #E8C99B !important;
            box-shadow: none !important;
        }
        div[data-testid="stSelectbox"] div[role="group"] {
            background-color: #FFFFFF !important;
            border: 2px solid #8C6239 !important;
            border-radius: 12px !important;
        }
        div[data-testid="stSelectbox"] input {
            background-color: #FFFFFF !important;
            color: #1e293b !important;
        }
        div[data-testid="stSelectbox"] button svg {
            fill: #FF6B35 !important;
        }
        [role="listbox"] {
            background-color: #FFFFFF !important;
            border: 2px solid #8C6239 !important;
        }
        [role="option"] {
            background-color: #FFFFFF !important;
            color: #1e293b !important;
        }
        [role="option"][aria-selected="true"],
        [role="option"]:hover {
            background-color: #FFE4B5 !important;
        }
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 2px solid #FF6B35;
            border-radius: 14px;
            padding: 10px 14px;
        }
        div[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
            background-color: #FF6B35 !important;
        }
        div[data-testid="stSliderTrackFill"], div[data-testid="stSlider"] div[style*="background-color: rgb(255, 75, 75)"] {
            background-color: #FF6B35 !important;
        }
        </style>
        """, unsafe_allow_html=True)

def render_page_header(title_html):
    """ページタイトルを左、プレイヤー名をその右端に並べたヘッダーを描画する"""
    st.markdown(
        f'''
        <div style="display:flex; align-items:flex-start; gap:10px; margin-bottom:0.5rem;">
            <div style="flex:1; min-width:0; font-size:28px; font-weight:700; line-height:1.3;">{title_html}</div>
            <span style="flex-shrink:0; font-size:16px; color:#9A8C7A; white-space:nowrap; padding-top:6px;">
                👤：{st.session_state.current_player}
            </span>
        </div>
        ''',
        unsafe_allow_html=True,
    )

# ==========================================
# 全画面モード：declare_component で postMessage 経由のやりとり
# スライドアウトパレット（右エッジ）＋ ドラッグ&ドロップ
# ページに関わらず有効（AI戦術提示シミュレーター・評価実験どちらからでも開ける）
# ==========================================
if st.session_state.fullscreen:
    # 現在の座標をコンポーネントの初期値として渡す
    init_coords = []
    for num in range(1, 13):
        c = st.session_state.skittle_m_coords[num]
        if c:
            init_coords.append({"n": num, "x": c[0], "y": c[1]})

    st.markdown("""
    <style>
    header[data-testid="stHeader"],
    section[data-testid="stSidebar"],
    div[data-testid="stToolbar"],
    footer, #MainMenu { display:none !important; }
    .st-key-menu_switch_row { display:none !important; }
    .main .block-container { padding:0 !important; max-width:100% !important; }
    iframe:first-of-type {
        position:fixed !important; inset:0 !important;
        width:100vw !important; height:100dvh !important;
        border:none !important; z-index:100 !important;
    }
    iframe:not(:first-of-type) {
        position:fixed !important;
        width:0 !important; height:0 !important;
        top:-9999px !important; left:-9999px !important;
        pointer-events:none !important;
        border:none !important;
    }
    </style>
    """, unsafe_allow_html=True)

    if 'fullscreen_court_nonce' not in st.session_state:
        st.session_state.fullscreen_court_nonce = 0

    exit_result = _fullscreen_court_component(
        coords=init_coords,
        key=f"fullscreen_court_{st.session_state.fullscreen_court_nonce}",
    )

    if exit_result is not None:
        new_coords = {num: None for num in range(1, 13)}
        for item in exit_result:
            n = item["n"]
            if 1 <= n <= 12:
                new_coords[n] = (item["x"], item["y"])
        st.session_state.skittle_m_coords = new_coords
        st.session_state.fullscreen = False
        st.session_state['_page'] = st.session_state.get('fullscreen_return_page', "🤖 AI戦術提示シミュレーター")
        st.session_state['canvas_version'] = st.session_state.get('canvas_version', 0) + 1
        st.session_state.fullscreen_court_nonce += 1
        _mark_skittle_layout_dirty()
        st.rerun()

# ==========================================
# 画面1：🎯 投擲データ記録
# ==========================================
elif page == "🎯 投擲データ記録":
    render_theme_css()
    render_page_header("🎯 投擲データ入力")
    st.markdown("""
        <style>
        {
            max-width: 100% !important;
            box-sizing: border-box !important;
        }
        .block-container {
            padding-left: 8px !important;
            padding-right: 8px !important;
        }
        div.stButton > button {
            width: 100% !important;
            height: 55px !important;
            padding: 0px !important;
            font-size: 13px !important;
        }
        .st-key-obstacle_grid {
            /* ページ幅いっぱいに引き伸ばすと1マスが大きくなりすぎるため、
               盤面らしいコンパクトな正方形グリッドに収まる幅で固定し中央寄せする */
            max-width: 280px !important;
            margin: 0 auto !important;
            /* このコンテナ自体（3行を縦に並べるstVerticalBlock）にも
               Streamlit既定の行間ギャップ（16px）が付いており、横方向の
               隙間だけ消しても行と行の間にこれが隙間として残っていた */
            gap: 0px !important;
        }
        .st-key-obstacle_grid .stElementContainer {
            /* StreamlitがこのdivにインラインでW: fit-contentを当てているため、
               中のボタンがwidth:100%を指定しても、その親自体が38px程度の
               自然サイズに縮んでしまい反映されなかった。ここを明示的に
               広げないとマス目として隙間なく並ばない */
            width: 100% !important;
        }
        .st-key-obstacle_grid div.stButton > button {
            aspect-ratio: 1 / 1 !important;
            height: auto !important;
            width: 100% !important;
            font-size: 15px !important;
            font-weight: 800 !important;
            border-radius: 0px !important;
            margin: 0px !important;
            /* 隣のマスとの継ぎ目は、隙間なしに重ねて消すやり方（negative
               margin）だとSafariで継ぎ目が隙間として見えてしまったため、
               普通に枠線を引いて隣とくっつける方式に変更した */
            border: 1px solid rgba(49, 51, 63, 0.2) !important;
            /* ボタン全体にデフォルトで付いている下向きのbox-shadowが、
               行と行の間を隙間なく詰めたことで隣の行との境目にはみ出し、
               薄い線のように見えてしまっていたため、このグリッドだけ消す */
            box-shadow: none !important;
        }
        .st-key-reset_btn_row div.stButton > button {
            width: 100% !important;
            height: 34px !important;
            padding: 0 16px !important;
            font-size: 12px !important;
        }
        .st-key-reset_btn_row div[data-testid="stHorizontalBlock"] {
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            gap: 10px !important;
        }
        .st-key-reset_btn_row div[data-testid="stHorizontalBlock"] > div {
            flex: 1 1 50% !important;
            max-width: 50% !important;
            min-width: 0px !important;
        }
        .st-key-obstacle_grid div[data-testid="stHorizontalBlock"] {
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            gap: 0px !important;
            margin-bottom: 0px !important;
        }
        .st-key-obstacle_grid div[data-testid="stHorizontalBlock"] > div {
            flex: 1 1 33.33% !important;
            max-width: 33.33% !important;
            min-width: 0px !important;
        }
        /* st.columns(6)はスマホ幅だと1マスが狭すぎてStreamlit既定の
           レスポンシブ挙動で縦積みになってしまう（6列全部が1列ずつの
           段になる）ため、obstacle_gridと同じ要領で横並びを強制する */
        .st-key-fallen_grid div[data-testid="stHorizontalBlock"] {
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            gap: 4px !important;
        }
        .st-key-fallen_grid div[data-testid="stHorizontalBlock"] > div {
            flex: 1 1 16.666% !important;
            max-width: 16.666% !important;
            min-width: 0px !important;
        }
        .st-key-fallen_grid div.stButton > button {
            padding: 0px !important;
            width: 100% !important;
            height: auto !important;
            aspect-ratio: 1 / 1 !important;
            border-radius: 50% !important;
            font-size: 13px !important;
        }
        </style>
        """, unsafe_allow_html=True)

    ps = get_player_state()

    # 今どちらの番か（共有相手がいる時だけ表示）＋得点カード（自分／共有相手）
    _render_score_section(st.session_state.current_player, ps['my_score_game'], ps['my_miss_game'])

    if ps['game_message']:
        st.info(ps['game_message'])
        if st.button("OK"):
            ps['game_message'] = None
            st.rerun()

    # リセット・ひとつ戻るボタン
    with st.container(key="reset_btn_row"):
        col_reset, col_undo = st.columns(2)
        with col_reset:
            if st.button("🔄 得点をリセット"):
                ps['my_score_game'] = 0
                ps['my_miss_game'] = 0
                _mark_score_dirty()
                st.rerun()
        with col_undo:
            _undo = st.session_state.get('last_throw_undo')
            _undo_disabled = _undo is None or _undo.get('player') != st.session_state.current_player
            if st.button("↩️ ひとつ戻る", disabled=_undo_disabled):
                ps['my_score_game'] = _undo['my_score_game']
                ps['my_miss_game'] = _undo['my_miss_game']
                ps['my_total_score'] = _undo['my_total_score']
                ps['game_message'] = _undo['game_message']
                st.session_state.obstacles = _undo['obstacles']
                _exp = st.session_state.experiment
                _exp['throw_count'] = _undo['exp_throw_count']
                _exp['my_bounce_count'] = _undo['exp_my_bounce_count']
                _exp['miss_loss'] = _undo['exp_miss_loss']
                if _undo['throw_log_id'] is not None:
                    with db_conn.session as s:
                        s.execute(text("DELETE FROM throw_logs WHERE id = :id"), {"id": _undo['throw_log_id']})
                        s.commit()
                if _undo.get('prev_turn') is not None:
                    _set_current_turn(_turn_identity(), _undo['prev_turn'])
                st.session_state['last_throw_undo'] = None
                st.cache_data.clear()
                _mark_score_dirty()
                st.rerun()

    st.divider()

    # 文字入力のできないプルダウンで番号を選ぶ（ネイティブ<select>/<input>は
    # 使わない。iOS SafariでWebViewのネイティブフォーム部品がキーボード表示に
    # なってしまう既知の不具合があるため、自前のタップ式リストで実装している）
    if "target_no_value" not in st.session_state:
        st.session_state.target_no_value = 12
    st.caption("狙う番号")
    _target_options = [str(n) for n in range(1, 13)] + ["ガシャ"]
    _target_selected_str = _target_select_component(
        options=_target_options,
        value=str(st.session_state.target_no_value),
        key="target_select_component",
        default=str(st.session_state.target_no_value),
    )
    # コンポーネントに渡すvalueは今回のスクリプト実行開始時点のsession_stateなので、
    # 選択直後の1回だけ戻り値と食い違う。食い違っていたらここでsession_stateを
    # 更新してrerunし、次の描画でコンポーネント側の表示ラベルも最新値に揃える
    if _target_selected_str is not None and _target_selected_str != str(st.session_state.target_no_value):
        st.session_state.target_no_value = (
            "ガシャ" if _target_selected_str == "ガシャ" else int(_target_selected_str)
        )
        st.rerun()
    target_no = st.session_state.target_no_value
    is_opening_gasha = (target_no == "ガシャ")

    # 狙う番号を変更したら、マップ上の配置から距離・障害物配置を自動入力する
    # （「ガシャ」＝特定の1本を狙わない投擲のため、マップから自動入力はしない）。
    # 番号だけでなく、その番号の現在の座標も合わせて比較する。番号が前回と
    # 同じでも（2投連続で同じスキットルを狙う等）、間にマップが更新されて
    # 座標が変わっていれば改めて自動入力し直す必要があるため
    if "last_target_no_for_autofill" not in st.session_state:
        st.session_state.last_target_no_for_autofill = None
    target_coord_missing = False
    _current_coord = None if is_opening_gasha else st.session_state.skittle_m_coords.get(target_no)
    _autofill_key = (target_no, _current_coord)
    if _autofill_key != st.session_state.last_target_no_for_autofill:
        st.session_state.last_target_no_for_autofill = _autofill_key
        if not is_opening_gasha:
            if _current_coord is not None:
                st.session_state["dist_slider"] = min(10.0, max(3.0, round(_current_coord[1] / 0.5) * 0.5))
                flags = get_obstacle_flags(target_no, st.session_state.skittle_m_coords)
                for k in st.session_state.obstacles:
                    st.session_state.obstacles[k] = bool(flags.get(k, 0))
            else:
                target_coord_missing = True

        # 新しい投擲（狙う番号が変わった）ごとに「倒れたスキットル」の選択もリセットする。
        # カメラがこの投擲後の立て直し済み座標をすでに検知していれば
        # （pending_camera_coords。まだskittle_m_coordsには反映前）、実際に動いた
        # 番号そのものを初期選択に使う（これだけで狙った番号自体が動いていれば
        # 「成功」、他が混じっていれば「ガシャ」まで自動で言い当てられる）。
        # カメラがまだ検知していない場合は、狙った的からの距離だけの推定
        # （_collateral_candidates）は密集した盤面だと倒れていない番号まで
        # 広く選んでしまい手直しが手間なので、何も選ばない状態から始める
        _pending_coords = st.session_state.get('pending_camera_coords')
        if _pending_coords is not None:
            st.session_state.fallen_selection = _moved_candidates(st.session_state.skittle_m_coords, _pending_coords)
            st.session_state.fallen_selection_source = "camera" if st.session_state.fallen_selection else None
        else:
            st.session_state.fallen_selection = set()
            st.session_state.fallen_selection_source = None

    if not is_opening_gasha:
        dist = st.slider("距離 (m)", 3.0, 10.0, 3.5, 0.5, key="dist_slider")
        if target_coord_missing:
            st.caption("⚠️ このスキットルはマップに配置されていません。距離・障害物配置は手動で入力してください。")
    else:
        # ガシャ狙いには距離の概念が無い。以下のフラグメント関数（引数として
        # distを受け取る）の呼び出し時にNameErrorにならないよう明示的にNoneにする
        dist = None

    st.divider()

    if not is_opening_gasha:
        st.subheader("障害物配置")
        st.caption("ターゲット周囲の状況をタップ（前＝自分に近い側）")

        keys = [
            ['nw', 'n', 'ne'],
            ['w',  None, 'e'],
            ['sw', 's', 'se']
        ]
        labels = {
            'nw': '左奥', 'n': '奥', 'ne': '右奥',
            'w': '左', 'e': '右',
            'sw': '左前', 's': '手前', 'se': '右前'
        }

        def _toggle_obstacle(k):
            st.session_state.obstacles[k] = not st.session_state.obstacles[k]

        with st.container(key="obstacle_grid"):
            for row in keys:
                cols = st.columns(3, gap="small")
                for i, key in enumerate(row):
                    if key is None:
                        cols[i].button("🎯", disabled=True, key="center_target")
                    else:
                        is_active = st.session_state.obstacles[key]
                        label = f"🚩 {labels[key]}" if is_active else labels[key]
                        # on_clickはスクリプト本体が動き出す前（＝このlabel計算より前）
                        # に処理されるので、明示的なst.rerun()を呼ばなくても
                        # クリックした瞬間のこの1回の再実行だけでラベルが切り替わる。
                        # st.rerun()を足すと、クリックで自然に起きる再実行に加えて
                        # もう1回フルスクリプトが走ってしまい（ペア共有時は
                        # DB問い合わせも倍になる）、反映が遅く感じる原因になっていた
                        cols[i].button(label, key=f"btn_{key}", on_click=_toggle_obstacle, args=(key,))

    st.divider()

    # 「結果」を別のラジオボタンで選ばせるのはやめ、「倒れたスキットル番号」の
    # タップ選択だけから結果（成功/得点あり失敗/ガシャ/完全ミス）を自動判定する。
    # 0本選択＝完全ミス、狙った番号1本だけ＝成功、狙った番号以外の1本だけ＝
    # その番号がhit_noの得点あり失敗、2本以上＝ガシャ（本数が得点）。盤面データ
    # （skittle_m_coords）はここでは一切更新しない――モルックは毎投擲前に
    # 倒れたスキットルを立て直すため「もう狙えない」扱いにするのは誤りで、
    # 実際の立て直し後の位置はカメラがpending_camera_coords経由で反映するのに
    # 任せる（カメラ運用を前提とした設計）
    @st.fragment
    def _render_fallen_grid_and_save():
        """タップのたびにページ全体を再実行すると（特にクラウド環境で）
        反映が遅く感じられるため、グリッドと保存ボタンをst.fragmentで囲んで
        このブロックだけの再実行に限定する。保存ボタンを押した時だけ最後に
        明示的なst.rerun()（引数なし＝常にフルスクリプト再実行）が呼ばれ、
        得点カードや投擲履歴など画面全体を通常通り更新する"""
        if "fallen_selection" not in st.session_state:
            st.session_state.fallen_selection = set()

        def _toggle_fallen(n):
            sel = st.session_state.fallen_selection
            if n in sel:
                sel.discard(n)
            else:
                sel.add(n)

        st.caption("倒れたスキットル番号（倒れていなければ何も選ばない）")
        _sel_source = st.session_state.get("fallen_selection_source")
        if _sel_source == "camera":
            st.caption("📷 カメラの検知結果から自動選択済み。違っていればタップで直してください")
        elif _sel_source == "guess":
            st.caption("📍 カメラ未検知のため距離による推定を選択済み。必ず確認してください")
        with st.container(key="fallen_grid"):
            for row_start in (0, 6):
                cols = st.columns(6, gap="small")
                for i in range(6):
                    n = row_start + i + 1
                    is_sel = n in st.session_state.fallen_selection
                    cols[i].button(
                        f"✅{n}" if is_sel else f"{n}",
                        key=f"fallen_btn_{n}", on_click=_toggle_fallen, args=(n,),
                    )
        fallen_numbers = sorted(st.session_state.fallen_selection)

        # 選んだ番号の組み合わせから結果を自動判定する
        if not fallen_numbers:
            success_val = "完全ミス"
        elif not is_opening_gasha and fallen_numbers == [target_no]:
            success_val = "成功"
        elif len(fallen_numbers) == 1:
            success_val = "得点あり失敗"
        else:
            success_val = "ガシャ（複数本倒れた）"
        _is_multi_fallen = success_val == "ガシャ（複数本倒れた）"
        hit_no = fallen_numbers[0] if success_val == "得点あり失敗" else None
        gasha_count = len(fallen_numbers) if _is_multi_fallen else None

        # 「ガシャ」狙い（開幕ガシャ）は特定の1本を狙っていないため「成功」は
        # 無く、1本だけ倒れた場合の表示ラベルだけ「1本倒れた」に変える
        # （内部的な値は通常時と同じ「得点あり失敗」のまま）
        _status_text = {
            "成功": f"✅ 成功（{target_no}番）",
            "得点あり失敗": (f"☆ 1本倒れた（{hit_no}番）" if is_opening_gasha else f"△ 得点あり失敗（{hit_no}番）"),
            "ガシャ（複数本倒れた）": f"☆ ガシャ（{gasha_count}本倒れた）",
            "完全ミス": "× 完全ミス",
        }[success_val]
        st.caption(f"記録する結果: {_status_text}")

        if st.button("記録を保存する", type="primary", use_container_width=True):
            is_success_val = {
                "成功": 1, "得点あり失敗": 2, "ガシャ（複数本倒れた）": 3, "完全ミス": 0
            }[success_val]
            # 「ひとつ戻る」用に、変更を加える前の状態を控えておく
            _exp = st.session_state.experiment
            _partner = st.session_state.get('board_share_partner')
            st.session_state['last_throw_undo'] = {
                'player': st.session_state.current_player,
                'my_score_game': ps['my_score_game'],
                'my_miss_game': ps['my_miss_game'],
                'my_total_score': ps['my_total_score'],
                'game_message': ps['game_message'],
                'obstacles': dict(st.session_state.obstacles),
                'exp_throw_count': _exp['throw_count'],
                'exp_my_bounce_count': _exp['my_bounce_count'],
                'exp_miss_loss': _exp['miss_loss'],
                'throw_log_id': None,
                'prev_turn': _load_current_turn(_turn_identity()) if _partner else None,
            }
            if not is_opening_gasha:
                # 「ガシャ」（特定の1本を狙わない投擲）は、狙った番号・障害物配置という前提が
                # 成り立たないため、距離別成功率の統計には使わずDBに保存しない
                with db_conn.session as s:
                    _inserted_id = s.execute(text('''INSERT INTO throw_logs
                                 (dist, target_no, is_success, n, ne, e, se, s, sw, w, nw, player, timestamp, gasha_count)
                                 VALUES (:dist, :target_no, :is_success, :n, :ne, :e, :se, :s, :sw, :w, :nw, :player, :ts, :gasha_count)
                                 RETURNING id'''),
                              {
                                  "dist": dist,
                                  "target_no": target_no,
                                  "is_success": is_success_val,
                                  "n": int(st.session_state.obstacles['n']),
                                  "ne": int(st.session_state.obstacles['ne']),
                                  "e": int(st.session_state.obstacles['e']),
                                  "se": int(st.session_state.obstacles['se']),
                                  "s": int(st.session_state.obstacles['s']),
                                  "sw": int(st.session_state.obstacles['sw']),
                                  "w": int(st.session_state.obstacles['w']),
                                  "nw": int(st.session_state.obstacles['nw']),
                                  "player": st.session_state.current_player,
                                  "ts": _now_jst().strftime("%Y-%m-%d %H:%M:%S"),
                                  "gasha_count": gasha_count,
                              }).scalar()
                    s.commit()
                st.session_state['last_throw_undo']['throw_log_id'] = _inserted_id

            exp = st.session_state.experiment

            # 「記録を保存する」を押した段階＝投げる前（pending_camera_coordsをまだ
            # 確定反映する前）のスキットル配置だけを、記録中かどうかに関わらず毎回
            # skittle_save_snapshotsシートに残す（評価実験のthrow_logsは記録中だけに
            # しか書かれないため、それとは別枠。この投擲の障害物判定もここまで
            # ずっとこの「投げる前」の配置を前提に使ってきている）
            # カメラ投擲後配置・選択元は_COLLATERAL_RADIUS_M／_FALLEN_MOVE_THRESHOLD_Mの
            # 検証用データ（まだ確定反映前のpending_camera_coordsをここで控えておく。
            # 次のif文で確定反映されると消えてしまうため、ここで先に取っておく必要がある）
            _pre_throw_coords_json = _coords_json(st.session_state.skittle_m_coords)
            _pending_coords_for_log = st.session_state.get('pending_camera_coords')
            append_skittle_save_snapshot({
                "ユーザーID": st.session_state.current_player,
                "タイムスタンプ": _now_jst().strftime("%Y-%m-%d %H:%M:%S"),
                "試合番号": exp["match_number"],
                "条件": exp["condition"],
                "スキットル配置": _pre_throw_coords_json,
                "カメラ投擲後配置": _coords_json(_pending_coords_for_log) if _pending_coords_for_log else "",
                "選択元": st.session_state.get("fallen_selection_source") or "",
            })

            # この投擲の判定（障害物配置など）はここまで投げる前の盤面を前提に
            # 使ってきたので、カメラが検知した新しい配置（pending_camera_coords）は
            # ここで初めて確定反映する。これで盤面は「この投擲が終わった後」の
            # 状態に進み、以降の画面（AI戦術提示シミュレーター含む）はこの新しい
            # 配置を見ることになる
            if st.session_state.get('pending_camera_coords') is not None:
                # カメラの検知結果は「倒れた（＝チェックを入れた）番号」だけ反映する。
                # 倒れていない番号までカメラの言う位置で丸ごと上書きすると、誤検知
                # （番号の見間違い等）で全画面表示から手動で直した配置が、次にカメラが
                # 検知するたびに元の誤った状態へ戻ってしまう。倒れていない番号は
                # 動いていないはずなので、アプリが今持っている値（手動修正済みかも
                # しれない）を優先してそのまま残す
                _pending = st.session_state.pending_camera_coords
                _new_coords = dict(st.session_state.skittle_m_coords)
                for _n in fallen_numbers:
                    _new_coords[_n] = _pending.get(_n)
                st.session_state.skittle_m_coords = _new_coords
                st.session_state.pending_camera_coords = None
                st.session_state.last_target_no_for_autofill = None
                st.session_state['canvas_version'] = st.session_state.get('canvas_version', 0) + 1
                _mark_skittle_layout_dirty()
            elif fallen_numbers:
                # カメラが検知できていない時は、ここまでの「倒れたスキットル」の
                # 選択（タップ）で既にどれが倒れたかはわかっているので、わざわざ
                # もう一度全画面で配置をやり直させるのではなく、倒れた番号だけを
                # 「位置不明（None）」にする。立っていたままの他の番号はそのまま
                # 引き継がれるので、次に全画面で直す時はこの番号だけ置き直せばよい
                _new_coords = dict(st.session_state.skittle_m_coords)
                for _n in fallen_numbers:
                    _new_coords[_n] = None
                st.session_state.skittle_m_coords = _new_coords
                st.session_state.last_target_no_for_autofill = None
                st.session_state['canvas_version'] = st.session_state.get('canvas_version', 0) + 1
                _mark_skittle_layout_dirty()

            # 実験ログ：記録中（評価実験画面でスタートした状態）のみ、AIシミュレーター画面で
            # 記録した投擲前スナップショットと今回の結果を合体してSheetsに追記する
            if exp['recording']:
                exp['throw_count'] += 1
                snapshot = st.session_state.pending_throw_snapshot
                post_coords_json = _coords_json(st.session_state.skittle_m_coords)
                # アプリなし条件ではAIシミュレーター画面を使わないため、そちらで
                # 取っていたsnapshot（my_score/opp_score等）が空のままのことがある
                # （「📸 この状態を記録する」を押し忘れる、あるいはそもそも訪れない
                # 運用だと特に起きやすい）。得点・連続ミスはこの画面自身が
                # 持っている値（投げる前の状態そのもの）で確実に埋められるので、
                # snapshot側が空の時だけこちらを使う
                _snap_my_score = snapshot.get("my_score", "")
                if _snap_my_score == "":
                    _snap_my_score = ps['my_score_game']
                _snap_my_miss = snapshot.get("my_miss", "")
                if _snap_my_miss == "":
                    _snap_my_miss = ps['my_miss_game']
                _snap_opp_score = snapshot.get("opp_score", "")
                _snap_opp_miss = snapshot.get("opp_miss", "")
                if _snap_opp_score == "" and _partner:
                    _partner_live = _load_partner_score(_partner)
                    if _partner_live:
                        _snap_opp_score, _snap_opp_miss = _partner_live
                # スキットル配置も得点・連続ミスと同じ理由で空のことがある。
                # こちらも上のappend_skittle_save_snapshotで使ったのと同じ
                # 「投げる前」のライブな配置（_pre_throw_coords_json）があるので、
                # snapshot側が空の時だけそれで埋める（"{}"のような空オブジェクトの
                # JSON文字列もここでは「配置なし」と同じ扱いでよいので、素の文字列
                # の長さだけで空かどうかを判定する）
                _snap_coords_json = snapshot.get("skittle_coords_json", "")
                if not _snap_coords_json or _snap_coords_json == "{}":
                    _snap_coords_json = _pre_throw_coords_json
                append_throw_log({
                    "ユーザーID": st.session_state.current_player,
                    "試合番号": exp["match_number"],
                    "条件": exp["condition"],
                    "何投目か": exp["throw_count"],
                    "自分の得点（投擲前）": _snap_my_score,
                    "相手の得点（投擲前）": _snap_opp_score,
                    "自分の連続ミス回数（投擲前）": _snap_my_miss,
                    "相手の連続ミス回数（投擲前）": _snap_opp_miss,
                    "AI1位スキットル番号": snapshot.get("ai_top1_num", ""),
                    "AI1位勝率": snapshot.get("ai_top1_prob", ""),
                    "AI2位スキットル番号": snapshot.get("ai_top2_num", ""),
                    "AI2位勝率": snapshot.get("ai_top2_prob", ""),
                    "AI3位スキットル番号": snapshot.get("ai_top3_num", ""),
                    "AI3位勝率": snapshot.get("ai_top3_prob", ""),
                    "実際に選んだスキットル番号": target_no,
                    "投擲結果": success_val,
                    "倒れたスキットル番号": (
                        hit_no if success_val == "得点あり失敗" and hit_no
                        # 区切りは「・」。カンマや半角スペース・スラッシュ区切りだと
                        # Google Sheetsのvalue_input_option=USER_ENTEREDが数値
                        # （"3,5,7"→357）や日付として誤解釈してしまうため避けている
                        else "・".join(map(str, fallen_numbers)) if _is_multi_fallen and fallen_numbers
                        else ""
                    ),
                    "スキットル配置": _snap_coords_json,
                    "タイムスタンプ": _now_jst().strftime("%Y-%m-%d %H:%M:%S"),
                    "スキットル配置（投擲後）": post_coords_json,
                })

            # 得点計算
            if success_val == "成功":
                ps['my_score_game'] += target_no
                ps['my_miss_game'] = 0
                if ps['my_score_game'] == 50:
                    if exp['recording']:
                        # 得点をリセットする前（＝ちょうど50になった瞬間）に記録しないと
                        # match_logsの「自分の最終得点」が0になってしまう
                        _log_match_end("勝ち", notify_partner=True)
                    ps['my_total_score'] += 50
                    ps['my_score_game'] = 0
                    ps['my_miss_game'] = 0
                    ps['game_message'] = "🎉 50点ちょうど！このゲームクリア！次のゲームへ"
                elif ps['my_score_game'] > 50:
                    ps['my_score_game'] = 25
                    if exp['recording']:
                        exp['my_bounce_count'] += 1
            elif success_val == "得点あり失敗":
                if hit_no:
                    ps['my_score_game'] += hit_no
                    ps['my_miss_game'] = 0
                    if ps['my_score_game'] == 50:
                        if exp['recording']:
                            _log_match_end("勝ち", notify_partner=True)
                        ps['my_total_score'] += 50
                        ps['my_score_game'] = 0
                        ps['my_miss_game'] = 0
                        ps['game_message'] = "🎉 50点ちょうど！このゲームクリア！次のゲームへ"
                    elif ps['my_score_game'] > 50:
                        ps['my_score_game'] = 25
                        if exp['recording']:
                            exp['my_bounce_count'] += 1
            elif success_val == "ガシャ（複数本倒れた）":
                if gasha_count:
                    ps['my_score_game'] += gasha_count
                    ps['my_miss_game'] = 0
                    if ps['my_score_game'] == 50:
                        if exp['recording']:
                            _log_match_end("勝ち", notify_partner=True)
                        ps['my_total_score'] += 50
                        ps['my_score_game'] = 0
                        ps['my_miss_game'] = 0
                        ps['game_message'] = "🎉 50点ちょうど！このゲームクリア！次のゲームへ"
                    elif ps['my_score_game'] > 50:
                        ps['my_score_game'] = 25
                        if exp['recording']:
                            exp['my_bounce_count'] += 1
            else:
                ps['my_miss_game'] += 1
                if ps['my_miss_game'] >= 3:
                    _final_score_before_loss = ps['my_score_game']
                    if exp['recording']:
                        exp['miss_loss'] = True
                        # リセットする前（＝3連続ミスが確定した瞬間）に記録しないと
                        # match_logsの「自分の最終得点」が0になってしまう。相手にも
                        # 通知し、相手側のポーリングで相手自身の「勝ち」も自動で
                        # 記録されるようにする（自分が3連続ミスで負けた＝相手の勝ち）
                        _log_match_end("負け", notify_partner=True, result_for_target="勝ち")
                    ps['my_total_score'] += _final_score_before_loss
                    ps['my_score_game'] = 0
                    ps['my_miss_game'] = 0
                    ps['game_message'] = "😢 3回連続ミス！このゲーム終了...次のゲームへ"

            for k in st.session_state.obstacles:
                st.session_state.obstacles[k] = False
            st.session_state.fallen_selection = set()
            st.session_state.fallen_selection_source = None
            st.cache_data.clear()
            _mark_score_dirty()
            if _partner:
                # 自分が投げ終わったので、次は相手の番にする
                _set_current_turn(_turn_identity(), _partner)
            st.toast("データを保存しました！", icon="✅")
            st.rerun()

    _render_fallen_grid_and_save()

    st.subheader("📊 距離別の成功率実績")

    df = load_data(st.session_state.current_player)

    if not df.empty:
        stats_df = df.groupby('dist').apply(
            lambda x: pd.Series({
                'success': (x['is_success'] == 1).sum(),
                'count': len(x)
            })
        ).reset_index()
        stats_df['success_rate'] = (stats_df['success'] / stats_df['count']) * 100
        stats_df['counts_text'] = stats_df['success'].astype(str) + " / " + stats_df['count'].astype(str) + " 回"
        stats_df['dist_label'] = stats_df['dist'].astype(str) + "m"

        import altair as alt
        chart = alt.Chart(stats_df).mark_bar(color="#1f77b4").encode(
            y=alt.Y('dist_label:N', title='投擲距離 (m)', sort=None),
            x=alt.X(
                'success_rate:Q', title='成功率 (%)',
                scale=alt.Scale(domain=[0, 108]),
                axis=alt.Axis(values=list(range(0, 101, 10))),
            ),
            tooltip=[
                alt.Tooltip('dist_label:N', title='距離'),
                alt.Tooltip('success_rate:Q', title='成功率', format='.1f'),
                alt.Tooltip('counts_text:N', title='成功 / 試行回数')
            ]
        ).properties(height=400)
        st.altair_chart(chart, use_container_width=True)

        df_disp = df.copy()
        df_disp['結果'] = df_disp['is_success'].map(
            {1: "○ 成功", 2: "△ 得点あり失敗", 3: "☆ ガシャ", 0: "× 完全ミス"})
        if 'gasha_count' in df_disp.columns:
            is_gasha = df_disp['is_success'] == 3
            df_disp.loc[is_gasha, '結果'] = (
                "☆ ガシャ（" + df_disp.loc[is_gasha, 'gasha_count'].astype('Int64').astype(str) + "本）"
            )
        df_disp['距離'] = df_disp['dist'].astype(str) + "m"
        df_disp['狙った番号'] = df_disp['target_no'].astype(str) + "番"
        df_disp = df_disp.sort_values(by='timestamp', ascending=False)

        st.markdown("### 📜 最新の投擲履歴（5件）")
        st.caption("行を左にスワイプすると削除ボタンが表示されます（タップで即削除されます）")
        render_swipeable_history(df_disp.head(5), key="recent")

        st.write("")

        export_cols = ['timestamp', '狙った番号', '距離', '結果', 'n', 'ne', 'e', 'se', 's', 'sw', 'w', 'nw']
        actual_cols = [c for c in export_cols if c in df_disp.columns]
        df_csv = df_disp[actual_cols].copy()
        rename_dict = {
            'n': '奥', 'ne': '右奥', 'e': '右', 'se': '右前',
            's': '手前', 'sw': '左前', 'w': '左', 'nw': '左奥'
        }
        df_csv = df_csv.rename(columns=rename_dict)
        try:
            csv_data = df_csv.to_csv(index=False).encode('cp932', errors='ignore')
        except Exception:
            csv_data = df_csv.to_csv(index=False).encode('utf-8-sig')

        if len(df_disp) > 5:
            if st.checkbox("📁 6件目より過去のすべての履歴を表示する"):
                st.markdown("### 📚 過去の投擲履歴（全件）")
                st.caption("行を左にスワイプすると削除ボタンが表示されます（タップで即削除されます）")
                render_swipeable_history(df_disp, max_height=320, key="all")

    else:
        st.info("データを保存すると、ここに自動で成功率のグラフが生成されます。")
        csv_data = b""

    if 'csv_data' in dir():
        st.download_button(
            label="📥 これまでの全投擲データをCSVでダウンロード",
            data=csv_data,
            file_name=f"molkky_throw_logs_{_now_jst().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True
        )

# ==========================================
# 画面2：🤖 AI戦術提示シミュレーター
# ==========================================
elif page == "🤖 AI戦術提示シミュレーター":
        render_theme_css()
        render_page_header("🤖 AI戦術提示<br>シミュレーター")
        # 自分のスコア入力（投擲データ記録画面の得点・連続ミス回数を引き継ぐ）
        ps = get_player_state()
        st.write("**自分**")
        col1, col2 = st.columns(2)
        with col1:
            my_score = st.slider(
                "自分の現在の得点", 0, 50, ps['my_score_game'],
                key=f"my_score_{ps['my_score_game']}")
        with col2:
            my_miss = st.radio(
                "自分の連続ミス回数", [0, 1, 2], horizontal=True,
                index=ps['my_miss_game'], key=f"sim_my_miss_{ps['my_miss_game']}")

        st.write("---")

        # 相手のスコア入力（動的に増減）。相手1だけは共有相手の実際の記録と
        # 自動連携できるので、専用のフラグメント（_opponent1_inputs）に任せる
        for i, opp in enumerate(st.session_state.opponents):
            if i == 0:
                _opponent1_inputs(opp)
                continue
            st.write(f"**相手{i+1}**")
            col1, col2, col3 = st.columns([2, 2, 1])
            with col1:
                st.session_state.opponents[i]["score"] = st.slider(
                    f"相手{i+1}の得点", 0, 50, opp["score"], key=f"opp_score_{i}")
            with col2:
                st.session_state.opponents[i]["miss"] = st.radio(
                    f"相手{i+1}の連続ミス回数", [0, 1, 2], horizontal=True,
                    index=opp["miss"], key=f"opp_miss_{i}")
            with col3:
                st.write("")
                st.write("")
                if len(st.session_state.opponents) > 1:
                    if st.button("－", key=f"del_opp_{i}"):
                        st.session_state.opponents.pop(i)
                        st.rerun()

        col_add, _ = st.columns([1, 3])
        with col_add:
            if len(st.session_state.opponents) < 3:  # 最大3人（自分含め4チーム）
                if st.button("＋ 相手を追加"):
                    st.session_state.opponents.append({"score": 0, "miss": 0})
                    st.rerun()

        st.write("")
        st.subheader("🗺️ 全スキットル位置再現マップ")

        col_btn1, col_btn2, col_btn3 = st.columns(3)
        with col_btn1:
            if st.button("⛶ 全画面コートで配置", type="primary", use_container_width=True):
                st.session_state.fullscreen = True
                st.session_state.fullscreen_return_page = "🤖 AI戦術提示シミュレーター"
                st.rerun()
        with col_btn2:
            if st.button("🔄 ピンをリセット", use_container_width=True):
                st.session_state.skittle_m_coords = {num: None for num in range(1, 13)}
                _mark_skittle_layout_dirty()
                st.rerun()
        with col_btn3:
            # スマホの画面ロック等で5秒おきの自動チェックが止まっていた場合に、
            # ロック解除後すぐ手動で最新状態を取りに行けるようにするボタン。
            # 押した本人が明示的に最新状態を見たいという操作なので、番の交代
            # を待つ保留の仕組みは迂回し、今カメラが検知している配置へその場で
            # 同期する（投げた後・記録を保存する前にこのボタンを押すと、記録
            # しようとしている投擲の障害物判定・距離自動入力が「投げた後」の
            # 配置に基づいてしまうリスクがあるが、そのような操作はしない運用
            # 前提で許容している）
            if st.button("🔄 マップ更新", use_container_width=True):
                _force_sync_skittle_layout()
                st.toast("最新の状態を確認しました。", icon="🔄")
                st.rerun()

        # ========================
        # 通常モード：st_canvas（4m×10m）
        # ========================
        SCALE_UNIT = 24.0
        COURT_WIDTH  = int(4  * SCALE_UNIT)   # 96px
        COURT_HEIGHT = int(10 * SCALE_UNIT)   # 240px
        COURT_START_X = 130
        CENTER_X = COURT_START_X + COURT_WIDTH // 2
        CANVAS_WIDTH  = 320
        CANVAS_HEIGHT = COURT_HEIGHT + 20      # 下に余白20px追加

        emoji_pins = {
            1:"①",2:"②",3:"③",4:"④",5:"⑤",6:"⑥",
            7:"⑦",8:"⑧",9:"⑨",10:"⑩",11:"⑪",12:"⑫"
        }

        court_objects = [
            {"type":"rect","left":10,"top":10,"width":110,"height":COURT_HEIGHT-20,
             "fill":"rgba(0,0,0,0)","stroke":"#94a3b8","strokeWidth":1.5,
             "strokeDashArray":[4,4],"selectable":False,"evented":False,
             "lockMovementX":True,"lockMovementY":True},
            {"type":"rect","left":COURT_START_X,"top":0,
             "width":COURT_WIDTH,"height":COURT_HEIGHT,
             "fill":"rgba(0,0,0,0)","stroke":"#475569","strokeWidth":2,
             "selectable":False,"evented":False,"lockMovementX":True,"lockMovementY":True},
            {"type":"line","x1":CENTER_X,"y1":0,"x2":CENTER_X,"y2":COURT_HEIGHT,
             "stroke":"#cbd5e1","strokeWidth":1.5,"selectable":False,"evented":False,
             "lockMovementX":True,"lockMovementY":True},
            {"type":"line",
             "x1":COURT_START_X,"y1":COURT_HEIGHT-int(3.5*SCALE_UNIT),
             "x2":COURT_START_X+COURT_WIDTH,"y2":COURT_HEIGHT-int(3.5*SCALE_UNIT),
             "stroke":"#f59e0b","strokeWidth":1.5,"selectable":False,"evented":False,
             "lockMovementX":True,"lockMovementY":True},
        ]
        for m in range(1, 10):
            court_objects.append({
                "type":"text","text":f"{m}m",
                "left":COURT_START_X-18,"top":COURT_HEIGHT-int(m*SCALE_UNIT),
                "fontSize":9,"fill":"#94a3b8",
                "originX":"center","originY":"center",
                "selectable":False,"evented":False
            })
        for num in range(1, 13):
            coords = st.session_state.skittle_m_coords[num]
            if coords is not None:
                rx, ry = coords
                px = CENTER_X + rx * SCALE_UNIT
                py = COURT_HEIGHT - ry * SCALE_UNIT
            else:
                col_idx = 0 if num <= 6 else 1
                row_idx = (num - 1) % 6
                px = 30 if col_idx == 0 else 80
                py = 25 + row_idx * 38
            court_objects.append({
                "type":"text","text":emoji_pins[num],
                "left":px,"top":py,
                "fontSize":16,"fontWeight":"bold","fill":"#ef4444",
                "originX":"center","originY":"center",
                "hasControls":False,"hasBorders":False,
                "lockScalingX":True,"lockScalingY":True,"lockRotation":True
            })

         # キャンバス再描画時のちらつきを抑制
        st.markdown("""
        <style>
        canvas { transition: opacity 0.1s; }
        </style>
        """, unsafe_allow_html=True)

        # initial_drawingはcanvas_versionが変わったときだけ更新
        canvas_key = f"normal_court_{st.session_state.get('canvas_version', 0)}"

        canvas_result = st_canvas(
            stroke_width=1, background_color="#f8fafc",
            drawing_mode="transform",
            width=CANVAS_WIDTH, height=CANVAS_HEIGHT,
            initial_drawing={"objects": court_objects},
            key=canvas_key,
        )

        # カメラ（live計測システム）からデータを読み込んだことのある盤面では、
        # このキャンバスへの書き戻しを無効化する。再描画のたびにこのキャンバス
        # 自身が報告してくる位置がわずかにズレ、それを拾って保存し直すことを
        # 繰り返すうちに誤差が積み重なり、精密なカメラ座標を壊してしまうため
        # （手動で細かく調整したい場合は「全画面コートで配置」を使う）
        if canvas_result.json_data is not None and not st.session_state.get('skittle_layout_last_seen'):
            rev = {v: k for k, v in emoji_pins.items()}
            new_coords = dict(st.session_state.skittle_m_coords)
            changed = False
            for obj in canvas_result.json_data["objects"]:
                if obj.get("type") == "text" and obj.get("text","").strip() in rev:
                    pn = rev[obj["text"].strip()]
                    rx_raw, ry_raw = obj["left"], obj["top"]
                    # キャンバスは「ドラッグされたかどうか」を教えてくれず、毎回
                    # 全ピンの現在位置をそのまま返してくる。しかもこの解像度は
                    # 1mあたり24pxしかなく、近接したピン（カメラ由来の精密な
                    # 座標同士など）が同じピクセルに丸められて区別できなくなる
                    # ことがある。0.2mグリッド単位で厳密比較すると、この丸め
                    # 誤差だけで「変更あり」と誤判定してしまうため、ある程度の
                    # 許容誤差（MOVE_TOLERANCE_M）を超えて動いた時だけ、実際に
                    # ユーザーがドラッグしたとみなす
                    MOVE_TOLERANCE_M = 0.1
                    stored = new_coords[pn]
                    if rx_raw < 130:
                        if stored is not None:
                            new_coords[pn] = None
                            changed = True
                    else:
                        rx_m = (rx_raw - CENTER_X) / SCALE_UNIT
                        ry_m = (COURT_HEIGHT - ry_raw) / SCALE_UNIT
                        moved = (
                            stored is None
                            or abs(stored[0] - rx_m) > MOVE_TOLERANCE_M
                            or abs(stored[1] - ry_m) > MOVE_TOLERANCE_M
                        )
                        if ry_m > 0 and moved:
                            rx = round(rx_m / 0.2) * 0.2
                            ry = round(ry_m / 0.2) * 0.2
                            new_val = (rx, ry)
                            if new_coords[pn] != new_val:
                                new_coords[pn] = new_val
                                changed = True
            # changedフラグが立った時だけ更新。canvas_versionはここでは進めない
            # （キャンバス自身の操作結果を反映するだけなので、キー変更＝再マウントは
            # 不要。むしろ進めてしまうと再マウント直後の一時的な描画結果を
            # まだ動いていないのに「また変更された」と誤検出し、不安定になる）
            if changed:
                st.session_state.skittle_m_coords = new_coords
                _mark_skittle_layout_dirty()
                st.rerun()

        placed = [(n, c) for n, c in st.session_state.skittle_m_coords.items() if c]
        if placed:
            # 最大12行の一覧なので、展開したままだと精度選択・計算ボタンへ
            # たどり着くまでのスクロール量が増える。デフォルトは畳んでおく
            with st.expander(f"📍 配置済み（{len(placed)}本）"):
                for pn, (gx, gy) in sorted(placed):
                    d = f"左{abs(gx):.2f}m" if gx < 0 else (f"右{gx:.2f}m" if gx > 0 else "中央")
                    st.caption(f"📌 {pn}番: 奥{gy:.2f}m・{d}")
        else:
            st.caption("ピンをドラッグして配置してください。")

        st.write("")
        exp_recording = st.session_state.experiment["recording"]
        exp_condition = st.session_state.experiment["condition"]
        _no_app_mode = exp_recording and exp_condition != "アプリあり"

        _SIM_SPEED_OPTIONS = {
            "速い": 300,
            "標準": 800,
            "精密": 2000,
        }
        if not _no_app_mode:
            _sim_speed_label = st.radio(
                "シミュレーションの精度",
                list(_SIM_SPEED_OPTIONS.keys()),
                index=1,
                horizontal=True,
                key="sim_speed_choice",
            )
            _n_sim_selected = _SIM_SPEED_OPTIONS[_sim_speed_label]

        btn_label = "📸 この状態を記録する" if _no_app_mode else "🚀 勝利確率を計算する"
        if st.button(btn_label, type="primary", use_container_width=True):
            if _no_app_mode:
                # アプリなし条件：AI提案は計算・表示せず、投擲前の状態だけを記録しておく
                st.session_state.pending_throw_snapshot = {
                    "my_score": my_score, "opp_score": st.session_state.opponents[0]["score"],
                    "my_miss": my_miss, "opp_miss": st.session_state.opponents[0]["miss"],
                    "skittle_coords_json": _coords_json(st.session_state.skittle_m_coords),
                    "ai_top1_num": "", "ai_top1_prob": "",
                    "ai_top2_num": "", "ai_top2_prob": "",
                    "ai_top3_num": "", "ai_top3_prob": "",
                }
                st.toast("この時点の状態を記録しました。", icon="📸")
            else:
                df = load_data(st.session_state.current_player)
                if df.empty:
                    st.warning("投擲データがありません。先にデータを記録してください。")
                elif not any(v for v in st.session_state.skittle_m_coords.values()):
                    st.warning("スキットルが配置されていません。マップにピンを置いてください。")
                else:
                    with st.spinner("シミュレーション計算中..."):
                        results = run_simulation(
                            my_score=my_score,
                            my_miss=my_miss,
                            opponents=st.session_state.opponents,
                            skittle_coords=st.session_state.skittle_m_coords,
                            df=df,
                            n_sim=_n_sim_selected
                        )

                    top3 = sorted(results.items(), key=lambda x: x[1], reverse=True)[:3] if results else []

                    if exp_recording:
                        snapshot = {
                            "my_score": my_score, "opp_score": st.session_state.opponents[0]["score"],
                            "my_miss": my_miss, "opp_miss": st.session_state.opponents[0]["miss"],
                            "skittle_coords_json": _coords_json(st.session_state.skittle_m_coords),
                        }
                        for rank in range(3):
                            if rank < len(top3):
                                snapshot[f"ai_top{rank+1}_num"] = top3[rank][0]
                                snapshot[f"ai_top{rank+1}_prob"] = round(top3[rank][1] * 100, 1)
                            else:
                                snapshot[f"ai_top{rank+1}_num"] = ""
                                snapshot[f"ai_top{rank+1}_prob"] = ""
                        st.session_state.pending_throw_snapshot = snapshot

                    if results:
                        # ボタン押下時にしかこのブロックは実行されないので、
                        # 結果をsession_stateに控えておく。そうしないと
                        # 画面1・3へ移ってまた画面2に戻ってきた時、ボタンを
                        # 押していないこのスクリプト実行ではTOP3が消えてしまう
                        st.session_state.sim_top3_result = top3

        if st.session_state.get('sim_top3_result') and not _no_app_mode:
            st.subheader("🏆 推奨スキットル TOP3")
            for rank, (num, prob) in enumerate(st.session_state.sim_top3_result, 1):
                st.metric(
                    label=f"{rank}位：{num}番スキットル",
                    value=f"{prob*100:.1f}%",
                    help=f"このスキットルを狙った場合の勝利確率"
                )

# ==========================================
# 画面3：📋 評価実験
# ==========================================
else:
    render_theme_css()
    render_page_header("📋 評価実験")

    with st.expander("🔗 盤面を共有する相手（任意）", expanded=False):
        st.caption("相手も自分を選ぶと、ログインし直しても盤面が共有されます（例：被験者同士の対戦）")
        _other_players = [
            p for p in db_conn.query("SELECT name FROM players ORDER BY name", ttl=0)['name'].tolist()
            if p != st.session_state.current_player
        ]
        _share_options = ["（共有しない）"] + _other_players
        _current_partner = st.session_state.board_share_partner
        _share_index = _share_options.index(_current_partner) if _current_partner in _share_options else 0
        _selected_partner = st.selectbox(
            "盤面を共有する相手", _share_options, index=_share_index,
            label_visibility="collapsed", key="board_share_partner_select",
        )
        _new_partner = None if _selected_partner == "（共有しない）" else _selected_partner
        if _new_partner != st.session_state.board_share_partner:
            st.session_state.board_share_partner = _new_partner
            with db_conn.session as s:
                s.execute(
                    text("UPDATE players SET share_partner = :partner WHERE name = :name"),
                    {"partner": _new_partner, "name": st.session_state.current_player}
                )
                s.commit()

    exp = st.session_state.experiment
    _is_kota = st.session_state.current_player == "kota"
    if _is_kota:
        exp["condition"] = "アプリなし"

    exp["condition"] = st.radio(
        "条件", ["アプリあり", "アプリなし"], horizontal=True,
        index=0 if exp["condition"] == "アプリあり" else 1,
        key=f"exp_condition_radio_{exp['match_number']}",
        disabled=_is_kota,
    )
    st.caption(f"🏐 試合 {exp['match_number']} ／ 投擲 {exp['throw_count']}回目")

    _partner_for_start = st.session_state.get('board_share_partner')
    _first_player = None
    if not exp["recording"] and _partner_for_start:
        # 先手を明示的に選んでもらい、その場で「今の番」を確定させる。
        # 未確定のまま始めると、1投目を評価する手段（シミュレーター画面での
        # 計算）を使わない運用の場合、1投目だけ保留が効かず障害物判定に
        # 投げた後の配置が混ざってしまう問題があったため。
        # 相手の名前と自分の名前を見比べて選ぶより、自分が先手か後手かを
        # 直接選ぶ方が分かりやすいので、ラベルは「先手／後手」にする
        _turn_order = st.radio(
            "順番",
            ["先手", "後手"],
            horizontal=True,
            key=f"exp_first_player_radio_{exp['match_number']}",
        )
        _first_player = st.session_state.current_player if _turn_order == "先手" else _partner_for_start

    if not exp["recording"]:
        if st.button("▶️ スタート", type="primary", use_container_width=True):
            exp["recording"] = True
            _reset_current_game()
            if _partner_for_start:
                _set_current_turn(_turn_identity(), _first_player)
            # 試合開始直後はまだ番の交代が一度も起きておらず、保留の仕組み
            # だけでは投げる前の公式配置を拾えないため、ここで一度だけ
            # 強制的に最新の検知状態へ同期しておく
            _force_sync_skittle_layout()
            st.rerun()
    else:
        st.markdown("🔴 **記録中**")
        col_match_end, col_stop = st.columns(2)
        with col_match_end:
            if st.button("🏁 試合終了", use_container_width=True):
                _match_end_dialog()
        with col_stop:
            if st.button("⏹ 記録終了", use_container_width=True):
                exp["recording"] = False
                # 「🏁 試合終了」を経ずにここで記録を止めた場合（_log_match_end内の
                # _reset_match_counters()が呼ばれていない）、投擲数・25点戻り回数
                # などがその試合の値のまま残ってしまうため、ここでも0に戻す
                exp["throw_count"] = 0
                exp["my_bounce_count"] = 0
                exp["opp_bounce_count"] = 0
                exp["opp_score_prev"] = 0
                exp["miss_loss"] = False
                st.rerun()

    st.divider()
    st.subheader("🗺️ スキットル配置")
    col_fs, col_reset = st.columns(2)
    with col_fs:
        if st.button("⛶ 全画面コートで配置", type="primary", use_container_width=True, key="exp_fullscreen_btn"):
            st.session_state.fullscreen = True
            st.session_state.fullscreen_return_page = "📋 評価実験"
            st.rerun()
    with col_reset:
        if st.button("🔄 ピンをリセット", use_container_width=True, key="exp_reset_pins_btn"):
            st.session_state.skittle_m_coords = {num: None for num in range(1, 13)}
            _mark_skittle_layout_dirty()
            st.rerun()

    placed = [(n, c) for n, c in st.session_state.skittle_m_coords.items() if c]
    st.caption(f"📍 配置済み（{len(placed)}本）" if placed else "スキットルが配置されていません。")

    st.caption("実験者がスキットル配置だけを記録する（記録中かどうかに関わらず使えます）")
    if st.button("📍 配置を記録する", use_container_width=True):
        coords_json = _coords_json(st.session_state.skittle_m_coords)
        ok = append_skittle_snapshot({
            "ユーザーID": st.session_state.current_player,
            "タイムスタンプ": _now_jst().strftime("%Y-%m-%d %H:%M:%S"),
            "試合番号": exp["match_number"],
            "条件": exp["condition"],
            "スキットル配置": coords_json,
        })
        if ok:
            st.toast("配置を記録しました！", icon="📍")
        else:
            st.error("記録に失敗しました。Secretsの設定を確認してください。")

st.divider()
if st.button("ログアウト", use_container_width=True):
    st.session_state.current_player = None
    st.session_state.player_saved_to_storage = False
    st.session_state.score_restore_checked = False
    # board_share_partnerを消して、次にログインするプレイヤーの分をDBから
    # 読み直させる（消さないと前のプレイヤーの共有相手設定を引きずってしまう）
    st.session_state.pop('board_share_partner', None)
    st.session_state.pop('last_throw_undo', None)
    _reset_experiment_session()
    st.rerun()
