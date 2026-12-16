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
from sim_engine import run_simulation, get_obstacle_flags, _moved_candidates, get_candidate_rates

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

def _scroll_to_top():
    """画面の一番上までスクロールする。components.htmlは中身をiframeとして
    描画するため、このiframe内でwindow.scrollTo()してもiframe自身しか
    動かない。実際に表示されているStreamlitのページ（親ウィンドウ）を
    動かすにはwindow.parentを使う必要がある"""
    components.html(
        """<script>
        try { window.parent.scrollTo(0, 0); } catch (e) {}
        try {
            var doc = window.parent.document;
            // 実際にスクロールする要素はStreamlitのバージョンによって変わるので、
            // 候補を全部試す（実機確認では stMainBlockContainer だった）
            var selectors = [
                '[data-testid="stMainBlockContainer"]',
                '.block-container',
                'section.main',
                '[data-testid="stAppViewContainer"]',
            ];
            selectors.forEach(function (sel) {
                doc.querySelectorAll(sel).forEach(function (el) { el.scrollTop = 0; });
            });
        } catch (e) {}
        </script>""",
        height=0,
    )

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
        s.execute(text("ALTER TABLE player_scores ADD COLUMN IF NOT EXISTS total_score INTEGER DEFAULT 0"))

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

# 公式の初期配置（検出側のfield_map.pyのformation_positions()と同じ幾何：手前から
# 1・2 / 3・10・4 / 5・11・12・6 / 7・9・8 の4列、隣どうしがくっついた並び）。
# こちらのx座標はフィールド中央=0の基準（検出側は0〜FIELD_WIDTH_Mの絶対座標で、
# カメラ側のpush_layout_to_appが送信時にx - FIELD_WIDTH_M/2で変換している）
INITIAL_SKITTLE_FORMATION = {
    1: (-0.0275, 3.5), 2: (0.0275, 3.5),
    3: (-0.055, 3.5476), 10: (0.0, 3.5476), 4: (0.055, 3.5476),
    5: (-0.0825, 3.5953), 11: (-0.0275, 3.5953), 12: (0.0275, 3.5953), 6: (0.0825, 3.5953),
    7: (-0.055, 3.6429), 9: (0.0, 3.6429), 8: (0.055, 3.6429),
}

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

def _load_own_score_from_db(player_name):
    """自分の得点・連続ミスをDBから読む（別ブラウザ・別端末でログインした時に
    前回の続きから表示するため）。記録がまだ無ければNone。
    累計得点(total_score)はここでは信用しない：後から追加した列なので、
    追加前から記録のあったプレイヤーの行は列追加時点でDB側が一律0扱いになって
    しまっており、それをそのまま復元に使うとlocalStorageにある本当の累計が
    上書きで消えてしまう。累計は従来通りlocalStorage側を正とする"""
    result = db_conn.query(
        "SELECT score, miss FROM player_scores WHERE player_name = :name",
        params={"name": player_name}, ttl=0
    )
    if result.empty:
        return None
    row = result.iloc[0]
    return int(row["score"]), int(row["miss"])

# アプリ切り替え等でセッションが切れた場合、得点はセッション内にしか
# 保持していないため0に戻ってしまう。得点・連続ミスはDB（player_scores）に
# 保存済みならそれを使う（別ブラウザ・別端末でログインしても続きから見られる
# ようにするため）。累計得点は_load_own_score_from_dbのコメントの通りDB側を
# 信用せず、従来通りブラウザのlocalStorageから読み戻す。コンポーネントは
# 初回呼び出し時はNoneを返す（フロントエンドとの往復がまだ終わっていない）
# ため、その結果が届くまでは確定させない
if not st.session_state.score_restore_checked:
    _db_score = _load_own_score_from_db(st.session_state.current_player)
    _restored_score = _score_storage_component(
        action="load", storageKey=_score_storage_key(), key="score_restore",
    )
    if _restored_score is not None:
        st.session_state.score_restore_checked = True
        _local = _restored_score if isinstance(_restored_score, dict) else {}
        if _db_score is not None:
            _db_my_score, _db_my_miss = _db_score
            st.session_state.player_game_state[st.session_state.current_player] = {
                'my_score_game': _db_my_score,
                'my_miss_game': _db_my_miss,
                'my_total_score': _local.get('my_total_score', 0),
                'game_message': None,
            }
        elif _local:
            st.session_state.player_game_state[st.session_state.current_player] = {
                'my_score_game': _local.get('my_score_game', 0),
                'my_miss_game': _local.get('my_miss_game', 0),
                'my_total_score': _local.get('my_total_score', 0),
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
    # スキットル配置も次の試合の公式の初期配置に戻す。カメラ運用中でも、次に
    # カメラが新しい配置を検知するまでの間は仮の表示として初期配置を見せておく
    st.session_state.skittle_m_coords = dict(INITIAL_SKITTLE_FORMATION)
    st.session_state.last_target_no_for_autofill = None
    st.session_state['canvas_version'] = st.session_state.get('canvas_version', 0) + 1
    _mark_skittle_layout_dirty()

def _save_own_score_to_db(score, miss, total_score):
    """自分の得点・連続ミス・累計得点をDBに保存する。board_share_partnerで組んだ
    相手がいれば、相手側の画面がこれを読みに行くことで自分の得点が相手にも映る。
    別ブラウザ・別端末で同じ名前でログインした時にも、ここに保存した値を
    _load_own_score_from_dbで読み戻せば0点に戻らずに続けられる"""
    with db_conn.session as s:
        s.execute(
            text('''INSERT INTO player_scores (player_name, score, miss, total_score, updated_at)
                    VALUES (:name, :score, :miss, :total_score, now())
                    ON CONFLICT (player_name) DO UPDATE SET
                        score = :score, miss = :miss, total_score = :total_score, updated_at = now()'''),
            {"name": st.session_state.current_player, "score": score, "miss": miss, "total_score": total_score}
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

def _refresh_pending_camera_coords_from_db():
    """DBを直接問い合わせてpending_camera_coordsを更新する。_poll_skittle_layout_from_camera
    （5秒おきの定期ポーリング）から呼ばれるほか、「記録を保存する」ボタンでも押した
    瞬間に直接呼ぶ。カメラの検知音が鳴った直後は、DBへの書き込みはもう終わっている
    のに次のポーリングまで最大5秒のズレが残るため、ボタン側でも直接このタイミングで
    問い合わせて、音が鳴った後ならいつ押しても確実に最新の配置を拾えるようにする。
    新しい配置を取り込んだときはその配置の辞書を、更新が無ければNoneを返す"""
    _coords, _updated_at = _load_skittle_layout_from_db(_skittle_identity())
    if _updated_at is None or _updated_at == st.session_state.get('skittle_layout_last_seen'):
        return None
    st.session_state.skittle_layout_last_seen = _updated_at
    _new_coords = {num: None for num in range(1, 13)}
    for item in (_coords or []):
        _n = item.get("n")
        if _n and 1 <= _n <= 12:
            _new_coords[_n] = (item["x"], item["y"])
    st.session_state.pending_camera_coords = _new_coords
    if not any(st.session_state.skittle_m_coords.values()):
        _apply_pending_camera_coords()
    return _new_coords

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

    _new_coords = _refresh_pending_camera_coords_from_db()
    if _new_coords is not None:
        # 記録中（評価実験で試合をスタートしている間）だけ、カメラが送ってきた
        # この配置をスプレッドシートにも自動で残す（「📍 配置を記録する」ボタンを
        # 手動で押す代わり）。_refresh_pending_camera_coords_from_dbは冒頭の
        # updated_atチェックで同じ更新を2回処理しないようになっているので、
        # ここでの二重記録は起きない。これはアプリの表示状態（skittle_m_coords）
        # とは別枠の記録なので、pending化の影響は受けず今まで通り検知のたびに記録する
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
    _save_own_score_to_db(
        _ps_for_save['my_score_game'], _ps_for_save['my_miss_game'], _ps_for_save['my_total_score']
    )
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
    # 他の画面からこの画面に切り替わった直後、または「記録を保存する」で
    # 次の投擲に移った直後は、画面の一番上（狙う番号の選択）から始められる
    # ようスクロールし直す。それ以外の通常の操作（タップ等）での再実行では
    # 動かさない
    if _just_navigated or st.session_state.pop('_scroll_to_top_requested', False):
        _scroll_to_top()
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
                # 「ひとつ戻る」で元に戻せるよう、リセット前の状態を控えておく
                # （投擲の「ひとつ戻る」と同じ枠を使い回す。kindで種類を区別する）
                st.session_state['last_throw_undo'] = {
                    'kind': 'reset',
                    'player': st.session_state.current_player,
                    'my_score_game': ps['my_score_game'],
                    'my_miss_game': ps['my_miss_game'],
                    'my_total_score': ps['my_total_score'],
                    'game_message': ps['game_message'],
                    'skittle_m_coords': dict(st.session_state.skittle_m_coords),
                    'obstacles': dict(st.session_state.obstacles),
                }
                _reset_current_game()
                st.rerun()
        with col_undo:
            _undo = st.session_state.get('last_throw_undo')
            _undo_disabled = _undo is None or _undo.get('player') != st.session_state.current_player
            if st.button("↩️ ひとつ戻る", disabled=_undo_disabled):
                ps['my_score_game'] = _undo['my_score_game']
                ps['my_miss_game'] = _undo['my_miss_game']
                ps['my_total_score'] = _undo['my_total_score']
                ps['game_message'] = _undo['game_message']
                if _undo.get('kind') == 'reset':
                    # 「🔄 得点をリセット」の取り消し：マップ・障害物フラグもリセット前の状態に戻す
                    st.session_state.skittle_m_coords = _undo['skittle_m_coords']
                    st.session_state.obstacles = _undo['obstacles']
                    st.session_state.last_target_no_for_autofill = None
                    st.session_state['canvas_version'] = st.session_state.get('canvas_version', 0) + 1
                    _mark_skittle_layout_dirty()
                else:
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

    @st.fragment
    def _render_target_and_obstacle_section():
        """「狙う番号」の切替（番号⇔ガシャ）は、カスタムコンポーネントの値変化で
        自動的に1回、さらに表示ラベルをsession_stateに揃えるための明示的な
        st.rerun()でもう1回、計2回スクリプトが走る。ここを@st.fragmentにして
        おくことで、この2回の再実行がこのフラグメントの範囲だけに収まり、
        カメラ配置ポーリングや得点カード・対戦相手入力など画面全体のフル再実行
        （その都度のDB問い合わせを含む）を毎回巻き込まずに済む。狙った番号・
        距離・障害物フラグはsession_state経由で_render_fallen_grid_and_save側
        （そちらは別フラグメントなので、使う直前にsession_stateから読み直している）
        に渡る"""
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
        # （@st.fragmentの中なので、このrerunはこのフラグメントの再実行だけで済む）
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

            # カメラがこの投擲後の立て直し済み座標をすでに検知していれば
            # （pending_camera_coords。まだskittle_m_coordsには反映前）、実際に動いた
            # 番号そのものを初期選択に使う（これだけで狙った番号自体が動いていれば
            # 「成功」、他が混じっていれば「ガシャ」まで自動で言い当てられる）。
            # カメラがまだ検知していない場合は「倒れたスキットル」の選択はそのまま
            # 残す。以前はここで毎回空に戻していたが、「倒れたスキットルをタップで
            # 選んでから狙う番号を選び直す」という順番で使うと、その場で選んだ
            # ものが消えてしまう不具合になっていたため。保存ボタンを押した時点で
            # 改めて空に戻しているので、ここで強制的にリセットしなくても次の
            # 投擲には影響しない
            _pending_coords = st.session_state.get('pending_camera_coords')
            if _pending_coords is not None:
                st.session_state.fallen_selection = _moved_candidates(st.session_state.skittle_m_coords, _pending_coords)
                st.session_state.fallen_selection_source = "camera" if st.session_state.fallen_selection else None

        if not is_opening_gasha:
            st.slider("距離 (m)", 3.0, 10.0, 3.5, 0.5, key="dist_slider")
            if target_coord_missing:
                st.caption("⚠️ このスキットルはマップに配置されていません。距離・障害物配置は手動で入力してください。")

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
                            cols[i].button(label, key=f"btn_{key}", on_click=_toggle_obstacle, args=(key,))

    _render_target_and_obstacle_section()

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
        # 狙う番号・距離は別フラグメント（_render_target_and_obstacle_section）が
        # 管理しているので、Pythonのクロージャ変数（このフラグメント単体が
        # 再実行された前後で古いままになりうる）には頼らず、session_stateから
        # 都度読み直す
        target_no = st.session_state.target_no_value
        is_opening_gasha = (target_no == "ガシャ")
        dist = None if is_opening_gasha else st.session_state.get("dist_slider")

        if "fallen_selection" not in st.session_state:
            st.session_state.fallen_selection = set()

        def _toggle_fallen(n):
            sel = st.session_state.fallen_selection
            if n in sel:
                sel.discard(n)
            else:
                sel.add(n)

        def _toggle_select_all_fallen():
            if len(st.session_state.fallen_selection) == 12:
                st.session_state.fallen_selection = set()
            else:
                st.session_state.fallen_selection = set(range(1, 13))

        st.caption("倒れたスキットル番号（倒れていなければ何も選ばない）")
        _sel_source = st.session_state.get("fallen_selection_source")
        if _sel_source == "camera":
            st.caption("📷 カメラの検知結果から自動選択済み。違っていればタップで直してください")
        elif _sel_source == "guess":
            st.caption("📍 カメラ未検知のため距離による推定を選択済み。必ず確認してください")
        # 全部倒れた（ガシャで12本すべてなど）時に1本ずつタップしなくて済むように。
        # 全選択済みの時はボタン自体が「全解除」に切り替わり、もう一度押すと
        # まとめて外せる
        _all_selected = len(st.session_state.fallen_selection) == 12
        st.button("🔲 全解除" if _all_selected else "✅ 全選択", key="fallen_select_all",
                  on_click=_toggle_select_all_fallen, use_container_width=True)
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
            # 5秒おきの定期ポーリングを待たず、押した瞬間にDBを直接確認する。これにより、
            # カメラの検知音（DBへの書き込み完了の合図）が鳴った後ならいつ押しても、
            # ポーリングの遅れでフォールバック（位置不明扱い）になることがなくなる
            _refresh_pending_camera_coords_from_db()
            is_success_val = {
                "成功": 1, "得点あり失敗": 2, "ガシャ（複数本倒れた）": 3, "完全ミス": 0
            }[success_val]
            # 「ひとつ戻る」用に、変更を加える前の状態を控えておく
            _exp = st.session_state.experiment
            _partner = st.session_state.get('board_share_partner')
            st.session_state['last_throw_undo'] = {
                'kind': 'throw',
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
                # 一旦カメラの検知結果を盤面全体に丸ごと適用する（倒れていない番号も
                # 含めて上書き）。本来は「倒れた番号だけ反映」で手動修正を守っていたが、
                # カメラの検知状況を直接確認したいので優先度を切り替えている
                st.session_state.skittle_m_coords = dict(st.session_state.pending_camera_coords)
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
                    _reset_current_game()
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
                        _reset_current_game()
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
                        _reset_current_game()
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
                    _reset_current_game()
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
            st.session_state['_scroll_to_top_requested'] = True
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
                    top3_rates = {
                        num: get_candidate_rates(num, st.session_state.skittle_m_coords, df)
                        for num, _ in top3
                    }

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
                        st.session_state.sim_top3_result = [
                            (num, prob, *top3_rates[num]) for num, prob in top3
                        ]

        if st.session_state.get('sim_top3_result') and not _no_app_mode:
            st.subheader("🏆 推奨スキットル TOP3")
            for rank, (num, prob, hit_rate, score_rate) in enumerate(st.session_state.sim_top3_result, 1):
                st.markdown(
                    f'''
                    <div title="このスキットルを狙った場合の勝利確率"
                         style="background:#FFFFFF;border:2px solid #FF6B35;
                                border-radius:14px;padding:10px 14px;margin-bottom:1rem;">
                        <div style="font-size:0.875rem;color:rgba(49,51,63,0.6);">{rank}位：{num}番スキットル</div>
                        <div style="font-size:2.25rem;font-weight:600;line-height:1.2;color:#31333F;">{prob*100:.1f}%</div>
                        <div style="font-size:0.8rem;color:rgba(49,51,63,0.6);margin-top:2px;">的中率 {hit_rate*100:.1f}%　・　得点が入る確率 {score_rate*100:.1f}%</div>
                    </div>
                    ''',
                    unsafe_allow_html=True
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
