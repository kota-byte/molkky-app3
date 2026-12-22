# -*- coding: utf-8 -*-
"""
movie/main_with_map_number_notrack.py のリアルタイム（カメラ）版。

使い方（live フォルダで実行する）:
    python calibrate_5m.py                       # 最初に1回。カメラの位置・向き・ズームを変えたらやり直す
    python main_with_map_number_notrack.py       # カメラ0番
    python main_with_map_number_notrack.py 1     # カメラ1番
    python main_with_map_number_notrack.py a.mp4 # 動画ファイルをライブと同じ速さで流す（動作確認用）
    python main_with_map_number_notrack.py --game 3     # 試合番号を指定する（試合の途中で起動し直したとき）
    試合番号は、指定しなければ自動で数える（同じ日に、評価用の記録を1件以上保存した起動の数 + 1）。
    評価用の記録の写真の名前は <日付>_g<試合番号>_<連番>_f<フレーム番号>.png（例: 20261215_g03_0001_f000455.png）

movie 版との違い:
  - 映像の取り込み・表示と、検出・番号付けを別のスレッドで動かす。
      表示（メインのスレッド）: カメラから届いたフレームを毎回そのまま表示する（30fps のまま止まらない）。
                                枠と番号は、検出のスレッドが最後に出した結果を重ねて描く。
      検出（別のスレッド）    : PROCESS_INTERVAL_SEC ごとに、その時点の最新のフレームで検出・番号付けを行う。
                                処理が間隔より遅いときは、終わったらすぐ次の最新のフレームを処理する（溜まったフレームは捨てる）。
    CPU（GPU 無しの PyTorch）だと検出1回に 100ms 以上かかるので、同じスレッドで処理すると
    検出のたびに表示が止まる。別のスレッドにすると表示は止まらず、番号の表示が少し遅れるだけになる。
  - 処理の間隔をフレーム数（PROCESS_EVERY）ではなく秒（PROCESS_INTERVAL_SEC）で決める。
    カメラのフレームの間隔は一定とは限らないため。
  - 時刻の表示は、起動してからの秒数。
  - 動画の保存は SAVE_VIDEO で切り替える（今は保存しない設定）。保存するのはカメラの元の映像（枠などを描かないもの）で、
    あとで movie 版で処理し直せる。
  - 評価実験用の記録は SAVE_EVAL で切り替える（静止モードの結果と元のフレームを保存。採点は evaluate_snapshots.py）。
    最初の静止モード（初期配置）は記録しない。2回目の静止モードから記録する。
  - 真上マップの位置は、枠の上端の中央から求める（MAP_POINT。足元が隠れていても使えるように）。
  番号の付け方・モードの自動切り替え・真上マップの作り方は movie 版と同じ。
  真後ろに隠れたスキットル（height_prior.py。2本がまとまった枠を分ける・奥の枠は消去法で番号）も movie 版と同じ。
    高さの予想の材料は live/<H の名前>_height_prior.json に保存する（H を作り直すと集め直す）。

使うファイル:
  モデル以外は live フォルダの中のものを使う
    モデル: molkky_2stage(1).pt（スキットル検出）/ classifier(1).pt（番号分類）は 卒業研究/推論モデル から読む
    field_map.py / height_prior.py（movie のものをコピーしたもの。movie 側を直したらコピーし直すこと）
    det_backend.py（検出を PyTorch / OpenVINO のどちらで動かすか。movie/det_backend.py と同じもの）
    camera.py（カメラの開き方）/ homography_5m.npy（live/calibrate_5m.py でカメラの映像から作る）
"""
import glob
import json
import os
import platform
import queue
import re
import sys
import threading
import time
import traceback
import urllib.request
from collections import Counter, deque

try:
    import winsound
except ImportError:
    winsound = None

LIVE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIVE_DIR)   # 別のフォルダから起動しても、live の field_map.py・camera.py を読むように

import cv2
import numpy as np
import psycopg2
import torch
import torch.nn as nn
import torchvision
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

import det_backend
import field_map as fm
import height_prior  # 真後ろに隠れたスキットルで2本が1つにまとまった枠を、高さの予想で見つけて分ける
from camera import CAM_FPS, LatestFrameReader, open_source

# ==========================================
# 設定
# ==========================================
_args = sys.argv[1:]
GAME_ARG = None   # --game で指定した試合番号（指定しなければ None = 自動で数える）
if "--game" in _args:
    _i = _args.index("--game")
    try:
        GAME_ARG = int(_args[_i + 1])
    except (IndexError, ValueError):
        sys.exit("エラー: --game の後ろに試合番号（1〜99）を書いてください（例: --game 3）")
    if not 1 <= GAME_ARG <= 99:
        sys.exit(f"エラー: 試合番号は 1〜99 にしてください（今: {GAME_ARG}）")
    del _args[_i:_i + 2]
SOURCE = _args[0] if _args else "0"   # カメラ番号、または動画ファイルのパス

MODEL_DIR = os.path.join(LIVE_DIR, "..", "推論モデル")         # モデルはすべてここに置く
DET_MODEL = os.path.join(MODEL_DIR, "molkky_2stage_real_v15_synth_v6_1920_1920.pt")   # スキットル本体の検出
# 番号分類（ResNet18）。晴れ対策の拡張（ABC）で学習したもの。下の DIGIT_ENHANCE = "auto" と組み合わせて使う
# v4 = v3 に 12/8〜12/12 の15試合の写真を足したもの（v3 は classifier_real_fixed_v3_from_synth_fixed_v1_ts_augABC.pt）
CLS_MODEL = os.path.join(MODEL_DIR, "classifier_real_fixed_v4_from_synth_fixed_v1_ts_augABC.pt")
# 検出（YOLO）をどれで動かすか（det_backend.py）
#   "openvino_gpu" … Intel の内蔵 GPU（ノート PC の Iris Xe など）。ノート PC では PyTorch(CPU) の約2倍速い
#   "openvino_cpu" … OpenVINO で CPU
#   "pytorch"      … 今までどおり（NVIDIA の GPU があればそれ、無ければ CPU）
# OpenVINO は起動時に検出の大きさ（det_imgsz）に合わせて自動で変換する（初回だけ数秒）。
# 使えない PC（openvino が無い、Intel の GPU が無い）では PyTorch で動かす。数字の分類はいつも PyTorch
DET_BACKEND = "openvino_gpu"
H_FILE = os.path.join(LIVE_DIR, "homography_5m.npy")    # live/calibrate_5m.py でカメラの映像から作る

# アプリ（Streamlit）への盤面送信。環境変数 MOLKKY_DB_URL が無ければ送信しない
APP_PLAYER_NAME = os.environ.get("MOLKKY_PLAYER_NAME", "kota")
print(f"👤 送信先プレイヤー: {APP_PLAYER_NAME}"
      + ("（環境変数 MOLKKY_PLAYER_NAME 未設定のため既定値）" if "MOLKKY_PLAYER_NAME" not in os.environ else ""))
APP_DB_URL = os.environ.get("MOLKKY_DB_URL")
if APP_DB_URL is None:
    print("⚠️ 環境変数 MOLKKY_DB_URL が未設定のため、アプリへの座標送信は無効です。")
NTFY_TOPIC = os.environ.get("MOLKKY_NTFY_TOPIC", "molkky-kota-layout-detect-7f3a91")
APP_MATCH_TOLERANCE_M = 0.1   # アプリ側の盤面で位置を対応付けるときの許容距離（これより近ければ同じスキットルとみなす）

DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

# 検出・番号付けをする間隔（秒）。0.5 秒（1秒に2回）。以前は 0.25 秒（1秒に4回）。
# 下の「〜_CHECKS」（回数で決めているもの）は、この間隔を掛けた秒数になる（間隔を変えたら秒数も変わる）。
# GPU 版の PyTorch なら 0.2 秒（movie 版の 6 フレームおき）に戻してよい。
PROCESS_INTERVAL_SEC = 0.5
LOG_INTERVAL_SEC = None     # コンソールに状況（モード・本数・fps）を出す間隔（秒）。None なら出さない（movie 版と同じログ）

# True にすると、カメラの元の映像（枠や番号・マップを描いていないもの）を live_<日時>_raw.mp4 として保存する。
# 保存先は、SAVE_EVAL が True なら評価用のフォルダ OUTPUT_DIR/eval_<日時>_g<試合番号>/ の中、False なら OUTPUT_DIR。
# 届いたフレームを1枚も捨てずに保存するので、誤検知で静止モードに切り替わらず評価用の記録が残らなかったときも、
# あとで movie 版（INPUT_VIDEO_PATH にこの動画を指定）で処理し直せる。動画ファイルを流して動かしたときは保存しない。
# CPU を使うので、本番で不要なら False
SAVE_VIDEO = False
# 画面での真上マップの出し方（保存する動画には影響しない）
#   "inset"    : 枠と番号を描いた映像の左側（検出をしない範囲）に真上マップを重ねる。ウィンドウは1つ
#   "separate" : 重ねない。マップだけのウィンドウを別に出す
VIDEO_LAYOUT = "inset"
OUTPUT_DIR = r"C:\MolkkyCameraOutput"   # 動画・評価データの保存先。評価データの写真（1枚約5MB）や生動画が数GB〜数十GB溜まるため、
                                         # OneDriveで同期されるプロジェクト内（live の中）には置かない。
                                         # テザリング時にアップロード分がモバイルデータを圧迫するのを防ぐ
OLD_OUTPUT_DIR = os.path.join(LIVE_DIR, "output")   # 以前の保存先。試合番号を数えるときだけ見る（同じ日の番号が重ならないように）
VIDEO_CRF = 18              # 保存する動画の画質（小さいほどきれい・大きいファイル）。処理し直しに使うので、少しきれいめにしている

# 評価実験用の記録。True にすると OUTPUT_DIR/eval_<日時>_g<試合番号>/ に次のものを保存する（evaluate_snapshots.py で採点する）
#   run_info.json     … 実行したときの設定・モデル・PC・変換行列
#   homography.npy    … そのとき使った変換行列のコピー
#   snapshots.jsonl   … 1つの盤面（静止モード）につき1行。そのときのシステムの結果（枠・番号・確率・実寸の座標・彩度と前処理の強さ）
#   frames/*.png      … そのとき処理したフレーム（枠を描いていない元の映像）。これに手動で正解を付ける
#                       名前は <日付>_g<試合番号>_<連番>_f<フレーム番号>.png（試合番号は上の使い方を参照）
#   フォルダの名前は eval_<日時>_g<試合番号>
#   live_<日時>_raw.mp4 … カメラの元の映像（SAVE_VIDEO が True でカメラのとき）
# 保存するのは、投擲モードに切り替わる直前（盤面の最後の状態）の1枚だけ。自動で切り替わったときは、
# 真上マップと同じく ROLLBACK_SEC 秒前（モルックが当たる前）のもの。番号が決まる前に終わった静止モードは保存しない。
#   event: "before_throw"（自動で投擲へ）/ "manual_throw"（[t] で投擲へ）/ "manual_static"（静止中に [s]）/ "end"（静止のまま終了）
SAVE_EVAL = True

VERBOSE = False             # 1本ずつの検出・番号を処理のたびに表示するか

# 真上マップの位置をどこから求めるか
#   "top"  … 枠の上端の中央（スキットルの頭）。手前のスキットルに足元が隠れていても、見えている点から求められる
#   "foot" … 枠の下端の中央（足元）。以前の方式
# "top" のときは、地面の変換行列から計算した向き（方式 A）で、高さ TOP_HEIGHT の面の変換行列を作る。
# 高さは、静止モードで真上マップを作るたびに、足元の見えるスキットルで上端と足元の位置が一致するように合わせ直す
# （起動してからのすべての値の中央値。三脚の位置が日によって変わるので、前の日の値は持ち越さない）。
MAP_POINT = "top"
TOP_HEIGHT_INIT = 0.13      # 合わせる前の高さ（seg1 の映像で合わせた値が 0.128。H から計算した長さなので実寸の m とは一致しない）

# 枠の高さの予想（height_prior.py。movie 版と同じ）。H が無ければ使わない
SPLIT_MERGED = True          # 2本が1つにまとまった枠を分ける（静止モードのときだけ）
MAP_USE_HEIGHT_PRIOR = True  # マップの位置を「上端の y＋高さの予想 → 足元の y → H」で求める
                             # （IMG_7417 で平均 0.4cm。H_top の方式は奥へ 5〜12cm ずれた）。予想ができるまでは H_top を使う

# フィールド外の検出を除く方式: "auto"=実寸座標(H)で判定 / "roi"=field_roi.npy / "off"
FILTER_MODE = "auto"
FILTER_MARGIN_M = 0.0

# 検出する範囲（movie 版と同じ）
DET_CONF = 0.50             # 検出の確信度のしきい値（これ未満の枠は使わない）
DET_IOU = 0.65              # NMS の iou（0.50 だと 10番の真後ろの11番が消されるため 0.65。理由は movie 版のコメント）
DET_IMGSZ = (1088, 1920)    # 映像全体を検出するときの大きさ（高さ, 幅）。32 の倍数
DET_CROP = True             # False にすると映像全体を検出する
DET_PAD_TOP = 0.10          # 奥の縄ぎわのスキットルの頭が切れないよう、上に足す余白（映像の高さに対する割合）
DET_PAD = 0.02              # 左右・下に足す余白（同上）

# 数字の切り出し・分類（movie 版と同じ値）
CLS_SIZE = 48
CLS_PAD = 0.35
DIGIT_DX_RATIO = -0.015
DIGIT_DY_RATIO = 0.603
DIGIT_SIZE_RATIO = 0.577

# 晴れ対策の前処理（movie 版・picture 版と同じ。学習ノートブック train_2stage_number_sunny.ipynb とも同じ値）
#   "auto" … 映像全体の彩度で晴れ・曇りを判断し、晴れほど強く「center（中央を基準に明暗を広げる）」をかける。
#            晴れのときは「center」と「center→彩度下げ」の2枚を読んで確率を平均する。曇りでは何もしない
#   None   … 何もしない（以前と同じ）
DIGIT_ENHANCE = "auto"
AUTO_SAT_LO = 50.0          # 彩度がこれ以下なら何もしない（曇り）
AUTO_SAT_HI = 90.0          # これ以上なら center を最大の強さでかける（晴れ）。間は直線的に強くする
AUTO_SAT_TARGET = 35.0      # 彩度下げで、この彩度（曇りくらい）にする
CENTER_FRAC = 0.5           # center: 切り抜きの中央のこの割合の範囲から基準を取る
STRETCH_PERCENTILE = (2, 98)

# モードの切り替え・番号付け（movie 版と同じ。「回」は処理した回数）
STATIC_MODE_MIN_ASPECT_RATIO = 1.3
N_SKITTLES = 12
# モードの切り替えは「横長の枠（倒れたスキットル）があるか」を主に見る。
# 本数は、1本の見逃しや1個の誤検出で切り替わらなくならないよう、12本 ± COUNT_TOLERANCE 本まで許す。
COUNT_TOLERANCE = 1         # 立っている枠の本数のずれをこの本数まで許す（1 なら 11〜13 本）
TO_THROW_CHECKS = 2         # 静止→投擲：「横長の枠がある」「本数が許す範囲の外」「追跡が途切れた」のどれかがこの回数続いたら（0.5 秒間隔で約1秒）
TO_STATIC_SEC = 2.0         # 投擲→静止：「横長の枠なし・本数が範囲内・止まっている」がこの秒数続いたら（0.5 秒間隔で4回。以前の 0.25 秒間隔・1.0 秒と同じ回数）
STILL_IOU = 0.5             # 「止まっている」：最初のフレームの枠とこの IoU 以上で重なれば同じ位置。
                            # 対応の取れない枠（見逃し・誤検出・動いた枠）は、どちら側も COUNT_TOLERANCE 本まで許す
# [s] で手動で静止モードにした後、この秒数は自動で投擲モードに戻さない（[t] では戻せる）。
# 誤検知（横長の枠・本数のずれ）で投擲モードのままだったときに、[s] で静止にしてもすぐ戻されないように。
# この間に数字を読んで番号を決め、盤面を記録できる。0 なら待たない（以前と同じ）
MANUAL_STATIC_HOLD_SEC = 10.0
ROLLBACK_SEC = 2.0         # 静止→投擲の自動切り替え時に、番号付きの枠とマップをこの秒数前に戻す（0.5 秒間隔で4回分。以前と同じ回数）
DIGIT_READ_CHECKS = 4       # 2回目以降の静止モードに入った直後、この回数だけ数字を読む（0.5 秒間隔で約2秒。以前は 8 回）
REREAD_SEC = 1.0            # 番号を決めた後、静止中にこの秒数ごとに読み直す
DIGIT_WINDOW = None         # 平均する回数。None なら今の静止モードで読んだ全部
# 遅れて検出されたスキットル（遠くへ飛んで小さく写るものなど）にも番号を付ける
SLOT_MIN_READS = 2          # 数字を読む間に加わった枠も含め、この回数以上読めた枠だけを番号を決める対象にする（一瞬の誤検出を除く）
LATE_READ_CHECKS = 4        # 番号が決まった後に現れた番号なしの枠は、この回数読んでから番号を付ける（0.5 秒間隔で約2秒）
LATE_MIN_PROB = 0.5         # そのときの平均確率がこれ未満なら、まだ付けない（読み続ける）
LATE_MAX_MISS = 2           # 候補の枠がこの回数を超えて続けて見つからなければ、候補から外す
MATCH_MAX_DIST_RATIO = 1.0  # 位置での対応付け：枠の上端の中央どうしの距離が、枠の幅 × この値以内なら同じスキットル

TO_STATIC_CHECKS = max(1, round(TO_STATIC_SEC / PROCESS_INTERVAL_SEC))
ROLLBACK_CHECKS = max(1, round(ROLLBACK_SEC / PROCESS_INTERVAL_SEC))
REREAD_CHECKS = max(1, round(REREAD_SEC / PROCESS_INTERVAL_SEC))
MANUAL_HOLD_CHECKS = max(0, round(MANUAL_STATIC_HOLD_SEC / PROCESS_INTERVAL_SEC))

# ==========================================
# 1. モデル
# ==========================================
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"🖥  device: {device}" + ("（GPU 版の PyTorch が入っていないため CPU で動かします）" if device == "cpu" else ""))

if not os.path.exists(DET_MODEL):
    sys.exit(f"エラー: 検出モデルが見つかりません → {DET_MODEL}")
# 検出モデルは、検出の大きさ（det_imgsz）が決まってから用意する（下の「4. 検出範囲」の後）

NORM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
NORM_STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)


def load_classifier(path, device):
    ck = torch.load(path, map_location=device)
    idx_to_number = ck["idx_to_number"]
    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, len(idx_to_number))
    m.load_state_dict(ck["model"])
    m.eval().to(device)
    return m, idx_to_number


classifier, idx_to_number = None, None
if os.path.exists(CLS_MODEL):
    classifier, idx_to_number = load_classifier(CLS_MODEL, device)
    print(f"🔢 数字分類モデル: {CLS_MODEL}")
    print(f"🌗 晴れ対策の前処理: {DIGIT_ENHANCE or 'なし'}")
else:
    print(f"⚠️ {CLS_MODEL} が見つからないため、数字認識は無効にします（初期配置の並びだけで番号を付けます）。")

# ==========================================
# 2. 校正データ
# ==========================================
field_roi = None
if FILTER_MODE == "roi":
    roi_path = os.path.join(LIVE_DIR, "field_roi.npy")
    if os.path.exists(roi_path):
        field_roi = np.load(roi_path)
    else:
        print("⚠️ FILTER_MODE='roi' ですが field_roi.npy がありません。")

H = None
if os.path.exists(H_FILE):
    H = np.load(H_FILE)
    print(f"🗺  変換行列を読み込みました（{H_FILE}）。")
else:
    print(f"⚠️ {H_FILE} がありません。先に python calibrate_5m.py を実行してください"
          "（それまでは、マップ・フィールド外の除外・検出範囲の絞り込みは無効）。")

# ==========================================
# 3. 映像入力（別スレッドで読み続け、常に最新の1枚を持つ）
# ==========================================
if not SOURCE.isdigit() and not os.path.exists(SOURCE):
    sys.exit(f"エラー: 動画ファイルが見つかりません → {SOURCE}")
cap, is_camera = open_source(SOURCE)
if not cap.isOpened():
    sys.exit(f"エラー: 映像を開けませんでした → {SOURCE}")
SOURCE_FPS = cap.get(cv2.CAP_PROP_FPS) or CAM_FPS
stamp = time.strftime("%Y%m%d_%H%M%S")   # 保存するファイルの名前に付ける日時


def _saved_eval_dirs(day):
    """その日の評価用フォルダのうち、記録を1件以上保存したもの（動作確認で何も保存しなかった起動は数えない）"""
    out = []
    found = glob.glob(os.path.join(OUTPUT_DIR, f"eval_{day}_*")) + glob.glob(os.path.join(OLD_OUTPUT_DIR, f"eval_{day}_*"))
    for d in sorted(found, key=os.path.basename):
        p = os.path.join(d, "snapshots.jsonl")
        if os.path.isdir(d) and os.path.exists(p) and os.path.getsize(p) > 0:
            out.append(d)
    return out


def _game_of(d):
    m = re.search(r"_g(\d{2})$", os.path.basename(d))
    return int(m.group(1)) if m else None


def decide_game(day):
    """
    試合番号を決める。戻り値: (試合番号, 連番をいくつから続けるか)
    自動: その日に記録を保存した起動の数 + 1。番号付きのフォルダを消した・移したときに重ならないよう、
          使われている番号の一番大きいもの + 1 のほうが大きければそちらにする。
    --game で指定したとき: その番号。同じ番号で前に保存した写真があれば、連番をその続きからにする
          （試合の途中で起動し直したときに、前の写真と名前が重ならないように）。
    """
    saved = _saved_eval_dirs(day)
    if GAME_ARG is None:
        used = [g for g in map(_game_of, saved) if g is not None]
        return max([len(saved)] + used) + 1, 0
    last = 0
    for d in saved:
        if _game_of(d) != GAME_ARG:
            continue
        for p in glob.glob(os.path.join(d, "frames", f"{day}_g{GAME_ARG:02d}_*.png")):
            m = re.match(rf"{day}_g{GAME_ARG:02d}_(\d{{4}})_f", os.path.basename(p))
            if m:
                last = max(last, int(m.group(1)))
    return GAME_ARG, last


GAME_NO, EVAL_COUNT_START = decide_game(stamp[:8])
GAME_TAG = f"{stamp[:8]}_g{GAME_NO:02d}"   # 写真の名前の頭に付ける「日付_g試合番号」（例: 20261215_g03）
EVAL_DIR = os.path.join(OUTPUT_DIR, f"eval_{stamp}_g{GAME_NO:02d}")   # 評価実験用の記録のフォルダ（SAVE_EVAL）
# 元の映像の保存（カメラのときだけ）。読み込みのスレッドで、届いたフレームをすべてそのまま書き出す。
# 評価用の記録を取るときは、その実行の記録とまとめておけるよう、評価用のフォルダの中に保存する
RAW_VIDEO_DIR = EVAL_DIR if SAVE_EVAL else OUTPUT_DIR
RAW_VIDEO_PATH = os.path.join(RAW_VIDEO_DIR, f"live_{stamp}_raw.mp4") if SAVE_VIDEO and is_camera else None
if RAW_VIDEO_PATH:
    os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
reader = LatestFrameReader(cap, is_camera, record_path=RAW_VIDEO_PATH, record_fps=SOURCE_FPS, crf=VIDEO_CRF)

# 最初の1枚で、実際の解像度を確かめる（カメラは指定どおりの解像度にならないことがある）
first_frame, first_count = reader.read(0)
if first_frame is None:
    reader.stop()
    sys.exit("エラー: 映像から1枚も読み込めませんでした。")
SOURCE_HEIGHT, SOURCE_WIDTH = first_frame.shape[:2]

print(f"✨ リアルタイム マッピングシステム（数字認識付き・追跡なし）が起動しました。")
print(f"   入力  : {'カメラ ' + SOURCE if is_camera else SOURCE}（{SOURCE_WIDTH}x{SOURCE_HEIGHT}, 申告 {SOURCE_FPS:.0f}fps）")
print(f"   処理  : {PROCESS_INTERVAL_SEC:.2f} 秒ごと（表示はカメラの速さのまま、検出は別のスレッド）")
print(f"   操作  : モードは自動で切り替わります。手動: [s] 静止モード / [t] 投擲モード / [q] 終了")

field_outline = fm.field_outline_image(H, FILTER_MARGIN_M) if (FILTER_MODE == "auto" and H is not None) else []

# 上端から位置を求めるための変換行列（MAP_POINT = "top" のとき）
TOP_U = None                # 高さのある点が画像のどちらへずれて写るか（方式 A。H だけから計算）
top_h = TOP_HEIGHT_INIT     # 今使っている高さ
top_h_samples = []          # これまでに足元の見えるスキットルで求めた高さ
H_top = None                # 高さ top_h の面の変換行列（None なら足元から求める）
if H is not None and MAP_POINT == "top":
    TOP_U = fm.top_direction(H, (SOURCE_WIDTH, SOURCE_HEIGHT))
    H_top = fm.top_homography(H, TOP_U, top_h)
    print(f"📏 真上マップの位置は枠の上端から求めます（高さ {top_h:.3f} から始め、足元の見えるスキットルで合わせ直します）")

# 枠の高さの予想（height_prior.py。movie 版と同じ。設定 SPLIT_MERGED / MAP_USE_HEIGHT_PRIOR は先頭）。H が無ければ使わない
h_prior = height_prior.HeightPrior(H_FILE, H) if (H is not None and (SPLIT_MERGED or MAP_USE_HEIGHT_PRIOR)) else None
map_prior = h_prior if MAP_USE_HEIGHT_PRIOR else None   # 位置を求める関数に渡す
if map_prior is not None:
    print("📏 枠の高さの予想ができていれば、そちらで上端から足元を求めます"
          + ("（予想あり）" if map_prior.ready else "（予想ができるまでは上の方法）"))


def field_point(box):
    """真上マップと同じ方法で求めた、スキットルの実寸の位置 (x_m, y_m)"""
    return fm.skittle_field_point(box, H, H_top, map_prior)


def update_top_height(boxes):
    """足元の見える枠で高さを合わせ直し、上端用の変換行列を作り直す"""
    global top_h, H_top
    if TOP_U is None:
        return
    new = fm.fit_top_heights(H, TOP_U, boxes)
    if not new:
        return
    top_h_samples.extend(new)
    old = top_h
    top_h = float(np.median(top_h_samples))
    H_top = fm.top_homography(H, TOP_U, top_h)
    print(f"📏 {now_str()} 上端の高さを合わせ直しました: {old:.3f} → {top_h:.3f}"
          f"（足元の見える {len(new)} 本を追加。これまでの計 {len(top_h_samples)} 本の中央値）")


# ==========================================
# 4. 検出範囲（movie 版と同じ）
# ==========================================
def compute_det_rect():
    """検出に使う長方形 (x1, y1, x2, y2)。使わないときは None"""
    if not DET_CROP:
        return None
    W, Hh = SOURCE_WIDTH, SOURCE_HEIGHT
    if FILTER_MODE == "roi" and field_roi is not None:
        pts = np.clip(np.asarray(field_roi, np.float64).reshape(-1, 2), [0, 0], [W, Hh])
    elif FILTER_MODE == "auto" and H is not None:
        # 映像の画素を 4px おきに実寸へ変換し、フィールド（＋余白）の中に入る画素だけを集める
        step = 4
        gx, gy = np.meshgrid(np.arange(step / 2, W, step), np.arange(step / 2, Hh, step))
        P = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)])
        Q = H @ P
        far = np.linalg.inv(H) @ np.array([fm.FIELD_WIDTH_M / 2, fm.FIELD_LENGTH_M, 1.0])
        w_sign = np.sign((H @ (far / far[2]))[2])   # 地平線より上の画素を除くための符号の基準
        fx, fy = Q[0] / Q[2], Q[1] / Q[2]
        m = FILTER_MARGIN_M
        inside = (np.sign(Q[2]) == w_sign) & (fx >= -m) & (fx <= fm.FIELD_WIDTH_M + m) \
            & (fy >= -m) & (fy <= fm.FIELD_LENGTH_M + m)
        if not inside.any():
            print("⚠️ フィールドが映像に入っていないので、映像全体を検出します（校正をやり直してください）")
            return None
        pts = np.stack([P[0][inside], P[1][inside]], axis=1)
        pts = np.clip(np.vstack([pts - step / 2, pts + step / 2]), [0, 0], [W, Hh])
    else:
        return None
    x1 = int(max(0, pts[:, 0].min() - DET_PAD * Hh))
    x2 = int(min(W, pts[:, 0].max() + DET_PAD * Hh))
    y1 = int(max(0, pts[:, 1].min() - DET_PAD_TOP * Hh))
    y2 = int(min(Hh, pts[:, 1].max() + DET_PAD * Hh))
    if x2 - x1 < 32 or y2 - y1 < 32:
        return None
    return x1, y1, x2, y2


# 映像全体を DET_IMGSZ で検出するときと同じ letterbox を自分で作り、32 の倍数の位置・大きさで切り出す
_lb_r = min(DET_IMGSZ[0] / SOURCE_HEIGHT, DET_IMGSZ[1] / SOURCE_WIDTH)
_lb_w, _lb_h = int(round(SOURCE_WIDTH * _lb_r)), int(round(SOURCE_HEIGHT * _lb_r))
_lb_left = int(round((DET_IMGSZ[1] - _lb_w) / 2 - 0.1))
_lb_top = int(round((DET_IMGSZ[0] - _lb_h) / 2 - 0.1))

det_rect = compute_det_rect()
if det_rect is not None:
    _x1, _y1, _x2, _y2 = det_rect
    det_crop = (int(np.floor((_x1 * _lb_r + _lb_left) / 32) * 32),
                int(np.floor((_y1 * _lb_r + _lb_top) / 32) * 32),
                min(DET_IMGSZ[1], int(np.ceil((_x2 * _lb_r + _lb_left) / 32) * 32)),
                min(DET_IMGSZ[0], int(np.ceil((_y2 * _lb_r + _lb_top) / 32) * 32)))
    det_imgsz = (det_crop[3] - det_crop[1], det_crop[2] - det_crop[0])
    area = det_imgsz[0] * det_imgsz[1] / (DET_IMGSZ[0] * DET_IMGSZ[1])
    print(f"🔲 検出範囲: x {_x1}〜{_x2}, y {_y1}〜{_y2}（計算量は映像全体の {area * 100:.0f}%）→ imgsz {det_imgsz}")
else:
    det_crop, det_imgsz = None, DET_IMGSZ

# 検出モデル（OpenVINO なら det_imgsz の大きさに固定して変換したもの）
model, det_kw, det_backend_desc = det_backend.load_detector(DET_MODEL, det_imgsz, DET_BACKEND)
print(f"🎯 検出モデル: {det_backend_desc}")


def detect(frame):
    """フィールドのまわりだけを検出し、枠を元の映像の座標で返す（x1, y1, x2, y2, conf, cls）"""
    if det_crop is None:
        r = model.predict(frame, conf=DET_CONF, iou=DET_IOU, imgsz=DET_IMGSZ, augment=False, verbose=False, **det_kw)[0]
        return None if r.boxes is None else r.boxes.data.cpu().numpy()
    canvas = np.full((DET_IMGSZ[0], DET_IMGSZ[1], 3), 114, np.uint8)
    small = frame if _lb_r == 1 else cv2.resize(frame, (_lb_w, _lb_h), interpolation=cv2.INTER_LINEAR)
    canvas[_lb_top:_lb_top + _lb_h, _lb_left:_lb_left + _lb_w] = small
    X1, Y1, X2, Y2 = det_crop
    r = model.predict(canvas[Y1:Y2, X1:X2], conf=DET_CONF, iou=DET_IOU, imgsz=det_imgsz, augment=False, verbose=False,
                      **det_kw)[0]
    if r.boxes is None:
        return None
    d = r.boxes.data.cpu().numpy().copy()
    d[:, [0, 2]] = (d[:, [0, 2]] + X1 - _lb_left) / _lb_r
    d[:, [1, 3]] = (d[:, [1, 3]] + Y1 - _lb_top) / _lb_r
    return d


# ==========================================
# 5. 数字の分類・対応付け（movie 版と同じ）
# ==========================================
def crop_patch_like_training(img, box, pad_ratio, size):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + pad_ratio * 2)
    h, w = img.shape[:2]
    sx1, sy1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    sx2, sy2 = int(round(cx + side / 2)), int(round(cy + side / 2))
    pl, pt = max(0, -sx1), max(0, -sy1)
    pr, pb = max(0, sx2 - w), max(0, sy2 - h)
    sx1, sy1 = max(0, sx1), max(0, sy1)
    sx2, sy2 = min(w, sx2), min(h, sy2)
    if sx2 <= sx1 or sy2 <= sy1:
        return None
    p = img[sy1:sy2, sx1:sx2]
    if pl or pt or pr or pb:
        p = cv2.copyMakeBorder(p, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    return cv2.resize(p, (size, size), interpolation=cv2.INTER_CUBIC)


def digit_patch(img, track):
    """枠の上端と幅から上面の数字の部分を切り出す（切り出せなければ None）"""
    x1, y1, x2, y2 = track[0], track[1], track[2], track[3]
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return None
    cx = (x1 + x2) / 2 + DIGIT_DX_RATIO * w
    cy = y1 + DIGIT_DY_RATIO * w
    s = DIGIT_SIZE_RATIO * w
    return crop_patch_like_training(img, (cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2), CLS_PAD, CLS_SIZE)


def enhance_center(p):
    """中央の部分の明るさの範囲を基準に、明暗の差を広げる（色はそのまま、LAB の L だけ。picture 版と同じ）"""
    lab = cv2.cvtColor(p, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    n = L.shape[0]
    a, b = int(n * (1 - CENTER_FRAC) / 2), int(n * (1 + CENTER_FRAC) / 2)
    lo, hi = np.percentile(L[a:b, a:b], STRETCH_PERCENTILE)
    if hi - lo > 10:   # もともと真っ平らな画像は広げない（ノイズが強調されるだけなので）
        L = np.clip((L.astype(np.float32) - lo) * 255 / (hi - lo), 0, 255).astype(np.uint8)
    lab[:, :, 0] = L
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def scale_saturation(p, k):
    """彩度（HSV の S）を k 倍にする。k < 1 で色が薄くなる"""
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * k, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def auto_params(img):
    """映像全体の彩度から auto の強さを決める。戻り値: (彩度, center の強さ 0〜1, 彩度下げの倍率)
    彩度は 8 画素おきに間引いた映像で測る（平均なので値はほぼ同じで、映像全体で測るより十数 ms 速い）"""
    sat = float(cv2.cvtColor(np.ascontiguousarray(img[::8, ::8]), cv2.COLOR_BGR2HSV)[..., 1].mean())
    w = float(np.clip((sat - AUTO_SAT_LO) / (AUTO_SAT_HI - AUTO_SAT_LO), 0, 1))
    k = min(1.0, AUTO_SAT_TARGET / max(sat, 1e-6))
    return sat, w, k


def enhance_views(p, auto):
    """分類器に読ませる画像のリスト（2枚なら確率を平均する）"""
    if auto is None or auto[1] <= 0:
        return [p]   # 前処理なし・曇り
    _, w, k = auto
    c = cv2.addWeighted(p, 1 - w, enhance_center(p), w, 0)   # 強さ w の分だけ center をかける
    return [c, scale_saturation(c, k)]                       # center / center→彩度下げ


def read_digits(img, tracks):
    """
    複数の枠の数字を、まとめて1回の分類で読む（1本ずつ分類するより速い。結果は1本ずつと同じ）。
    DIGIT_ENHANCE = "auto" なら、晴れのときは1本につき2枚読んで確率を平均する。
    戻り値: tracks と同じ順の [(番号, 確信度, {番号: 確率}) または None, ...]
    """
    results = [None] * len(tracks)
    auto = auto_params(img) if DIGIT_ENHANCE == "auto" else None
    patches, owner = [], []   # owner: 各画像がどの枠のものか
    for k, t in enumerate(tracks):
        if height_prior.is_hidden(t):   # 真後ろに隠れている枠は数字が見えない（読むと手前の数字を読んでしまう）
            continue
        p = digit_patch(img, t)
        if p is not None:
            for v in enhance_views(p, auto):
                patches.append(cv2.cvtColor(v, cv2.COLOR_BGR2RGB))
                owner.append(k)
    if not patches:
        return results
    x = torch.from_numpy(np.stack(patches)).permute(0, 3, 1, 2).float().div(255.0).to(device)
    x = (x - NORM_MEAN) / NORM_STD
    with torch.no_grad():
        all_probs = torch.softmax(classifier(x), 1).cpu().numpy()
    owner = np.array(owner)
    idx = list(dict.fromkeys(owner.tolist()))   # 枠の順（重複なし）
    probs = [all_probs[owner == k].mean(0) for k in idx]
    for k, prob in zip(idx, probs):
        c = int(prob.argmax())
        results[k] = (idx_to_number[c], float(prob[c]), {idx_to_number[i]: float(prob[i]) for i in range(len(prob))})
    return results


def assign_numbers_from_probs(prob_sum, prob_count, exclude_numbers=None):
    tids = list(prob_sum)
    if not tids:
        return {}
    numbers = sorted({n for tid in tids for n in prob_sum[tid]} - (exclude_numbers or set()))
    if not numbers:
        return {}
    avg = np.array([[prob_sum[tid].get(n, 0.0) / prob_count[tid] for n in numbers] for tid in tids])
    rows, cols = linear_sum_assignment(-avg)
    return {tids[i]: (numbers[j], float(avg[i, j])) for i, j in zip(rows, cols)}


def box_iou_matrix(a, b):
    a, b = np.asarray(a, dtype=float)[:, :4], np.asarray(b, dtype=float)[:, :4]
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(1e-6, area_a[:, None] + area_b[None, :] - inter)


def match_boxes(dets, ref):
    """枠の上端の中央どうしの距離で1対1に対応付ける。戻り値: [(dets の添字, ref の添字), ...]"""
    if len(dets) == 0 or len(ref) == 0:
        return []
    d, r = np.asarray(dets, dtype=float), np.asarray(ref, dtype=float)
    dx = (d[:, None, 0] + d[:, None, 2]) / 2 - (r[None, :, 0] + r[None, :, 2]) / 2
    dy = d[:, None, 1] - r[None, :, 1]
    dist = np.hypot(dx, dy)
    max_dist = MATCH_MAX_DIST_RATIO * (r[:, 2] - r[:, 0])
    if d.shape[1] > 5 and r.shape[1] > 5:
        # 「隠れている」印が食い違う組は、幅の半分だけ遠いとみなす。
        # 2本がまとまった枠を分けると、奥の枠の上端はまとまった枠の上端と同じなので、
        # まとまった枠で覚えた手前のスキットルの番号が奥の枠に付いてしまうのを防ぐ
        hd = np.isin(d[:, 5], height_prior.HIDDEN_MARKS)
        hr = np.isin(r[:, 5], height_prior.HIDDEN_MARKS)
        dist = dist + (hd[:, None] != hr[None, :]) * 0.5 * (r[None, :, 2] - r[None, :, 0])
    rows, cols = linear_sum_assignment(dist)
    return [(i, j) for i, j in zip(rows, cols) if dist[i, j] <= max_dist[j]]


def formation_numbers(boxes):
    """初期配置の12本に、奥行き→左右の並び順で公式番号を付ける"""
    if H is not None:
        field_xy = [field_point(b) for b in boxes]
        depth = [ym for _, ym in field_xy]
        side = [xm for xm, _ in field_xy]
    else:
        depth = [-b[3] for b in boxes]
        side = [b[0] for b in boxes]
    by_depth = sorted(range(len(boxes)), key=lambda i: depth[i])
    order = []
    for a, b in ((0, 2), (2, 5), (5, 9), (9, 12)):
        order += sorted(by_depth[a:b], key=lambda i: side[i])
    official_numbers = [1, 2] + [3, 10, 4] + [5, 11, 12, 6] + [7, 9, 8]
    numbers = [0] * len(boxes)
    for i, n in zip(order, official_numbers):
        numbers[i] = n
    return numbers


def pos_text(box):
    if H is not None:
        xm, ym = field_point(box)
        return f"横 {xm:4.2f}m, 奥行 {ym:5.2f}m"
    gx, gy = fm.skittle_ground_point(box)
    return f"足元 ({gx:.0f}, {gy:.0f})px"


def split_upright_flat(dets):
    """フィールド内の検出を、立っている枠と横長の枠に分ける"""
    rows = list(dets)
    if FILTER_MODE == "roi" and field_roi is not None:
        rows, _ = fm.filter_tracks_in_polygon(rows, field_roi)
    elif FILTER_MODE == "auto" and H is not None:
        rows, _ = fm.filter_tracks_in_field(rows, H, margin_m=FILTER_MARGIN_M, H_top=H_top,
                                            height_prior=map_prior)   # 真上マップと同じ点で判定
    d = np.array(rows).reshape(-1, dets.shape[1])
    w, h = d[:, 2] - d[:, 0], d[:, 3] - d[:, 1]
    ratio = np.divide(h, w, out=np.zeros_like(h), where=w != 0)
    return d[ratio >= STATIC_MODE_MIN_ASPECT_RATIO], d[ratio < STATIC_MODE_MIN_ASPECT_RATIO]


# ==========================================
# 6. 状態（検出のスレッドだけが書き換える。表示のスレッドは overlay_* と last_field_canvas を読むだけ）
# ==========================================
run_start = time.perf_counter()

mode = "static"
formation_fill_enabled = True
ref_boxes = []
to_throw_run = 0
to_static_run = 0
hold_left = 0            # [s] の後、自動で投擲モードに戻さない残りの回数（MANUAL_HOLD_CHECKS）
still_ref_boxes = None
history = deque(maxlen=ROLLBACK_CHECKS + 1)
# 評価用の記録の候補（SAVE_EVAL）。history と同じ並びで、静止中の処理ごとに (フレーム, 記録) か None（番号が決まる前）を積む。
# 投擲モードに切り替わる直前に、マップを戻した時点のものを1つだけ保存する（1つの盤面で1枚）
eval_hist = deque(maxlen=ROLLBACK_CHECKS + 1)
digit_read_left = 0
digit_slots = None
digit_windows = {}
slot_confs = {}
checks_since_decided = 0
late_cands = []             # 番号が決まった後に現れた番号なしの枠の候補 [{"box", "probs", "miss", "i", "seen"}, ...]
hidden_refs = set()         # 真後ろに隠れている枠として消去法で番号を付けた ref_boxes の添字。この静止モードの間は読み直さない
                            #   （検出器が2本を別々に出したフレームでも、そこで読むと手前のスキットルの数字を読んでしまうため）
carried_numbers = {}        # {digit_slots の添字: 番号}。アプリ側で番号を入れ替えたスキットルが動いていないので、その番号をそのまま引き継いだもの
last_pushed_layout = None   # このプログラムが最後にアプリへ送った盤面 [{"n", "x", "y"}, ...]（アプリ側で番号を入れ替えたかを見分ける比較元）
manual_corrections = []     # アプリ側で番号を入れ替えたスキットル [{"n", "x", "y"}, ...]。動くまで（その位置にいる間）毎回引き継ぐ
carried_refs = set()        # carried_numbers から ref_boxes に引き継いだ添字。読み直し・重複チェックの対象から外す
ref_system_decided = {}     # {ref_boxes の添字: (番号, 平均確率)}。引き継ぎを一切無視した、システム単独の数字認識・割り当ての結果
                            #   （評価実験用の記録はこちらを使う。アプリ側で直した番号の影響を、引き継いでいない枠も含めて受けないため）
split_logged = False        # この静止モードで、2本がまとまった枠を分けたことをもうログに出したか
map_items = None
map_dirty = False
map_builds = 0              # 今の静止モードで真上マップを作った回数（評価用の記録で、最初の1回かどうかを見分ける）

# 表示のスレッドに渡すもの（毎回新しいオブジェクトに置き換えるので、読む側はロックなしで使える）
overlay_items = []          # [(x1, y1, x2, y2, 色, 文字), ...]
overlay_labels = []         # [(文字, 色), ...]
# 最新の真上マップ。ゲーム開始時は配置が決まっているので、公式の初期配置の固定のマップを表示する（12本見えていなくても）。
# 初期配置の静止モードの間と、続く投擲モードの間はこのまま。次に静止モードに入って番号が決まったら置き換わる
last_field_canvas = fm.formation_map()
last_counts = (0, 0)        # ログ用: (立っている本数, 横長の本数)

# 処理時間の計測
proc_times = deque(maxlen=30)
all_proc_times = []
proc_count = 0


def now_str():
    return f"[{time.perf_counter() - run_start:7.1f}秒]"


def notify_layout_detected(n_skittles):
    """盤面の送信が成功した直後に、スマホへntfy経由でプッシュ通知し、同時にPC
    自体のスピーカーからも検知音を鳴らす（投げる位置がPCから数十m離れていて
    通知が頼りだが、PCのそばに人がいる場合や動作確認のために音も出しておく）。
    どちらも別スレッドで行うので、通知サーバーが遅い・鳴らせなくても検知・
    表示は止まらない。失敗は無視してよい（どちらもあくまで補助）"""
    def _send():
        try:
            req = urllib.request.Request(
                f"https://ntfy.sh/{NTFY_TOPIC}",
                data=f"📷 配置を検知しました（{n_skittles}本）".encode("utf-8"),
                method="POST",
            )
            urllib.request.urlopen(req, timeout=5)
        except Exception as e:
            print(f"⚠️ 通知の送信に失敗しました: {e}")

    def _beep():
        if winsound is None:
            return
        try:
            winsound.MessageBeep(winsound.MB_ICONASTERISK)
        except Exception as e:
            print(f"⚠️ 検知音の再生に失敗しました: {e}")

    threading.Thread(target=_send, daemon=True).start()
    threading.Thread(target=_beep, daemon=True).start()


def push_layout_to_app(map_items, H):
    """静止モードで番号が決まった(map_items=[(公式番号, box), ...])瞬間の各スキットルの
    実寸座標を、アプリのDB（skittle_layoutsテーブル）に書き込む。アプリ側のx座標は
    フィールド中央=0なので、field_map(0〜FIELD_WIDTH_M)から中央寄せして変換する。
    位置はfield_point()（真上マップと同じ、高さの予想を使った方法）で求める――この方法は
    奥行きのずれをすでに補正しているので、旧live版にあった _DEPTH_CORRECTION_M の
    一律+0.1m補正はここでは行わない（実機で改めて検証が必要）。
    番号が12本そろうまでは送信しない――数字の読み取りには数秒かかり（最初の
    読み取りで約4秒、漏れた分の追加読み取りでさらに数秒）、その途中で投げられる・
    スクリプトが終了するとアプリ側に未完成の盤面（一部のスキットルが「配置されて
    いない」ことになった状態）がそのまま残ってしまうため"""
    global last_pushed_layout
    if APP_DB_URL is None or H is None:
        return None
    if len(map_items) < N_SKITTLES:
        print(f"⏳ {now_str()} 番号が{len(map_items)}/{N_SKITTLES}本しかそろっていないため、アプリへの送信を見送りました")
        return None
    coords_list = []
    for label, b in map_items:
        xm, ym = field_point(b)
        x = xm - fm.FIELD_WIDTH_M / 2.0
        y = ym
        coords_list.append({"n": int(label), "x": round(x / 0.1) * 0.1, "y": round(y / 0.1) * 0.1})
    try:
        conn = psycopg2.connect(APP_DB_URL)
        conn.autocommit = True
        cur = conn.cursor()
        cur.execute("SELECT share_partner FROM players WHERE name = %s", (APP_PLAYER_NAME,))
        row = cur.fetchone()
        partner = row[0] if row and row[0] else None
        identity = ("pair:" + "_".join(sorted([APP_PLAYER_NAME, partner]))) if partner else ("solo:" + APP_PLAYER_NAME)
        cur.execute(
            """INSERT INTO skittle_layouts (identity, coords, updated_at)
               VALUES (%s, %s, now())
               ON CONFLICT (identity) DO UPDATE SET coords = %s, updated_at = now()""",
            (identity, json.dumps(coords_list), json.dumps(coords_list))
        )
        cur.close()
        conn.close()
        last_pushed_layout = coords_list
        print(f"📡 {now_str()} 盤面をアプリへ送信しました（{identity}, {len(coords_list)}本）")
        notify_layout_detected(len(coords_list))
    except Exception as e:
        print(f"⚠️ アプリへの送信に失敗しました: {e}")


def fetch_app_layout():
    """アプリのDB（skittle_layoutsテーブル）に今保存されている盤面を読む。
    番号は認識できていても、実は本人（アプリ側で全画面編集した人）が後から
    番号の間違いに気付いて直しているかもしれない。カメラが内部で覚えている
    番号（ref_boxes）は一度決めたら動かない限り変わらないので、ここで毎回
    （静止モードに入った時）アプリ側の最新の状態を読み直し、修正があれば
    それを優先する。読み込みに失敗したらNone（呼び出し側はref_boxesで
    従来通り引き継ぐ）"""
    if APP_DB_URL is None:
        return None
    try:
        conn = psycopg2.connect(APP_DB_URL)
        cur = conn.cursor()
        cur.execute("SELECT share_partner FROM players WHERE name = %s", (APP_PLAYER_NAME,))
        row = cur.fetchone()
        partner = row[0] if row and row[0] else None
        identity = ("pair:" + "_".join(sorted([APP_PLAYER_NAME, partner]))) if partner else ("solo:" + APP_PLAYER_NAME)
        cur.execute("SELECT coords FROM skittle_layouts WHERE identity = %s", (identity,))
        row = cur.fetchone()
        cur.close()
        conn.close()
        if row:
            return json.loads(row[0])
        return None
    except Exception as e:
        print(f"⚠️ アプリの盤面の読み込みに失敗しました: {e}")


def _match_layouts(a, b, tol):
    """2つの盤面 [{"n", "x", "y"}, ...] の間で同じスキットル同士を対応付ける（距離の合計が最小、tol 以内だけ）。
    同じ位置（0.1m 刻みに丸めた座標が同じになる密集など）に2本あるときは、同じ番号同士を優先する。
    [(a の添字, b の添字), ...] を返す"""
    if not a or not b:
        return []
    pa = np.array([(c["x"], c["y"]) for c in a], dtype=float)
    pb = np.array([(c["x"], c["y"]) for c in b], dtype=float)
    dist = np.hypot(pa[:, None, 0] - pb[None, :, 0], pa[:, None, 1] - pb[None, :, 1])
    same = np.array([[int(ca["n"]) == int(cb["n"]) for cb in b] for ca in a])
    rows, cols = linear_sum_assignment(dist + np.where(same, 0.0, 1e-3))
    return [(i, j) for i, j in zip(rows, cols) if dist[i, j] <= tol]


def update_manual_corrections(app_layout):
    """アプリ側の盤面と、このプログラムが最後に送った盤面を比べて、アプリ側で番号を入れ替えた
    スキットル（同じ位置なのに番号が違う）を manual_corrections に加える。
    引き継ぐのはこの「入れ替えた」スキットルだけ。アプリの盤面をそのまま全部引き継ぐと、
    前の試合・前の実行で残った古い盤面や、倒れて立て直す前の位置の番号が、密集した所で
    すぐ隣の別のスキットルに渡ってしまう（数字は正しく読めているのに入れ替わる）ため。
    一度入れ替えたスキットルは、動くまで毎回引き継ぐ（送った盤面にはもう入れ替え後の
    番号が入るので、比べるだけだと次の投擲でカメラの読みに戻ってしまうため）。
    新しく見つけた入れ替え [{"n", "x", "y"}, ...] を返す"""
    global manual_corrections
    if app_layout is None:   # 読み込めなかった（DB 未設定・失敗）。覚えている入れ替えはそのまま
        return []
    found = []
    if last_pushed_layout:
        for i, j in _match_layouts(app_layout, last_pushed_layout, APP_MATCH_TOLERANCE_M):
            if int(app_layout[i]["n"]) != int(last_pushed_layout[j]["n"]):
                found.append({"n": int(app_layout[i]["n"]), "x": app_layout[i]["x"], "y": app_layout[i]["y"]})
    for f in found:
        # 同じ番号・同じ位置の古い入れ替えは、新しい方で置き換える
        manual_corrections = [c for c in manual_corrections
                              if c["n"] != f["n"] and np.hypot(c["x"] - f["x"], c["y"] - f["y"]) > APP_MATCH_TOLERANCE_M]
        manual_corrections.append(f)
    # アプリ側の盤面にもう無い入れ替え（ピンのリセット・新しい試合・倒れた番号の削除など）は捨てる
    kept = {j for j, a in _match_layouts(manual_corrections, app_layout, APP_MATCH_TOLERANCE_M)
            if int(manual_corrections[j]["n"]) == int(app_layout[a]["n"])}
    manual_corrections = [c for j, c in enumerate(manual_corrections) if j in kept]
    return found


# ==========================================
# 6.5 評価実験用の記録（SAVE_EVAL）
# ==========================================
eval_snap_count = EVAL_COUNT_START   # 普通は 0。--game で前と同じ試合番号にしたときは、前の写真の連番の続きから
# EVAL_DIR・GAME_TAG は元の映像の保存先にも使うので、上（映像を開くところ）で決めている


def _file_info(path):
    if not os.path.exists(path):
        return None
    st = os.stat(path)
    return {"path": os.path.basename(path), "bytes": st.st_size,
            "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))}


def write_run_info():
    """実行したときの条件を保存する（あとで「この結果はどの条件のものか」が分かるように）"""
    os.makedirs(os.path.join(EVAL_DIR, "frames"), exist_ok=True)
    # 正解（Roboflow から書き出した YOLO 形式）を置くフォルダ。中身は手で入れる（evaluate_snapshots.py が既定でここを読む）
    os.makedirs(os.path.join(EVAL_DIR, "gt"), exist_ok=True)
    settings = {k: v for k, v in globals().items()
                if k.isupper() and isinstance(v, (int, float, str, bool, tuple, type(None)))
                and k not in ("APP_DB_URL", "NTFY_TOPIC")}   # DBの接続文字列（パスワード込み）とntfyのトピック名は保存しない
    info = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": os.path.basename(__file__),
        # 試合番号（写真の名前の頭の「日付_g試合番号」）。"auto" は自動で数えたもの、"arg" は --game で指定したもの
        "game": GAME_NO, "game_tag": GAME_TAG, "game_from": "auto" if GAME_ARG is None else "arg",
        "source": SOURCE, "is_camera": is_camera,
        "resolution": [SOURCE_WIDTH, SOURCE_HEIGHT], "source_fps": SOURCE_FPS,
        "det_rect": det_rect, "det_crop": det_crop, "det_imgsz": det_imgsz,
        "models": {"detector": _file_info(DET_MODEL), "classifier": _file_info(CLS_MODEL)},
        "det_backend": det_backend_desc,
        "homography_file": _file_info(H_FILE),
        "homography": None if H is None else H.tolist(),
        "map_point": MAP_POINT, "top_direction": None if TOP_U is None else TOP_U.tolist(),
        "pc": {"platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
               "python": platform.python_version(), "torch": torch.__version__, "device": device},
        "settings": settings,
    }
    with open(os.path.join(EVAL_DIR, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2, default=str)
    if H is not None:
        np.save(os.path.join(EVAL_DIR, "homography.npy"), H)
    print(f"🧪 評価用の記録: {EVAL_DIR}")
    print(f"🧪 試合番号: {GAME_NO}（{'自動で数えた' if GAME_ARG is None else '--game で指定'}）"
          f" → 写真の名前は {GAME_TAG}_{eval_snap_count + 1:04d}_f......png から"
          + ("。試合の途中で起動し直したときは --game で前と同じ番号を指定してください" if GAME_ARG is None else ""))


def _field_xy(box):
    if H is None:
        return None
    xm, ym = field_point(box)
    return [round(xm, 4), round(ym, 4)]


def _box_dict(b, number=None, prob=None):
    return {"box": [round(float(v), 1) for v in b[:4]], "det_conf": round(float(b[4]), 4),
            "number": None if number is None else int(number),
            "number_prob": None if prob is None else round(float(prob), 4),
            "hidden": bool(height_prior.is_hidden(b)),   # 真後ろに隠れている枠（2本がまとまった枠を分けた奥の枠など）
            "field_m": _field_xy(b)}


def make_eval_record(frame, frame_count, boxes, labels_for_eval, flat):
    """
    今の処理の、システムの結果を記録の形にする（まだ保存はしない。保存は save_eval_record）。
      detections : このフレームで検出した立っている枠すべて（番号なしの枠＝誤検出の候補も含む）と、付けた番号
      flat       : 横長の枠（静止モードでは普通は無い）
      map        : 真上マップに描いた番号と位置（番号が決まった時点の枠から求めたもの）
    番号は ref_system_decided（引き継ぎを一切無視した、システム単独の割り当て）から取る。
    盤面・アプリへの送信はアプリ側の修正（入れ替え）を優先するが、評価実験で測りたいのはカメラ自身の精度のため、
    引き継いだ枠だけでなく、引き継ぎで空き番号が変わる他の枠も含めて、盤面とは独立に割り当てている
    """
    # 番号ごとの平均確率（数字で番号を決めたときだけ。公式配置の並びで付けたときは None）
    prob_of = {}
    if not formation_fill_enabled:
        for num, p in ref_system_decided.values():
            if p is not None:   # 消去法で決めた番号（hidden_refs）はNone（確率そのものが無い）
                prob_of[num] = float(p)
    # 晴れ対策の前処理（auto）の判定。このフレームの彩度と、そこから決まる強さ（数字を読むときと同じ計算）
    auto = None
    if DIGIT_ENHANCE == "auto":
        sat, w_c, k = auto_params(frame)
        auto = {"sat": round(sat, 2), "w": round(w_c, 4), "k": round(k, 4)}
    return {
        "frame": int(frame_count),
        "time_sec": round(time.perf_counter() - run_start, 3),
        "numbering": "formation" if formation_fill_enabled else "digits",
        "image_size": [int(frame.shape[1]), int(frame.shape[0])],
        # 彩度 sat（50 以下は曇り、90 以上は晴れ）、center の強さ w（0 なら前処理なし）、彩度を下げる倍率 k
        # DIGIT_ENHANCE が "auto" でないときは None
        "auto": auto,
        # 位置（field_m）を求めた方法。"top_prior" なら枠の上端の y と高さの予想（height_prior の a, b, c）から足元の y を求めて H で、
        # "top" なら枠の上端の中央を H_top で、"foot" なら足元を H で実寸に直したもの
        "map_point": ("top_prior" if (map_prior is not None and map_prior.ready)
                      else "top" if H_top is not None else "foot"),
        "height_prior": (None if map_prior is None or not map_prior.ready
                         else [float(v) for v in map_prior.coef]),
        "top_height": round(top_h, 5) if H_top is not None else None,
        "H_top": None if H_top is None else H_top.tolist(),
        "detections": [_box_dict(b, n, prob_of.get(n)) for b, n in zip(boxes, labels_for_eval)],
        "flat": [_box_dict(b) for b in flat],
        "map": [_box_dict(b, *ref_system_decided.get(k, (None, None))) for k, (_, b) in enumerate(map_items or [])],
    }


def save_eval_record(frame, rec, event):
    """make_eval_record で作った記録と、そのときのフレームを保存する"""
    global eval_snap_count
    eval_snap_count += 1
    sid = f"{eval_snap_count:04d}_f{rec['frame']:06d}"   # 記録の id（evaluate_snapshots.py が正解と対応づけるのに使う）
    name = f"{GAME_TAG}_{sid}"   # 写真の名前。頭に「日付_g試合番号」を付ける（Roboflow で別の日・別の試合と見分けられるように）
    ok, buf = cv2.imencode(".png", frame)
    if ok:
        buf.tofile(os.path.join(EVAL_DIR, "frames", name + ".png"))   # 日本語のパスでも保存できるように
    rec = {"id": sid, "game_tag": GAME_TAG, "image": f"frames/{name}.png", "event": event, **rec}
    with open(os.path.join(EVAL_DIR, "snapshots.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"🧪 {now_str()} 評価用に保存しました: {name}（{event}、検出 {len(rec['detections'])} 本・番号付き "
          f"{sum(d['number'] is not None for d in rec['detections'])} 本）")


def flush_eval(event, at_rollback):
    """
    今の静止モード（盤面）の記録を1つだけ保存する。番号が決まる前に終わった静止モードは保存しない。
    at_rollback: True なら、番号が決まった後の記録のうち一番古いもの（マップを戻す時点と同じ）。
                 False なら最新の記録（手動の切り替え・終了のとき）。
                 ただし、マップを作ってから ROLLBACK_SEC 以内に自動で切り替わったときは保存しない
                 （立て直した直後に腕やモルックを検出して切り替わった場合など。盤面を十分に見られていないため）。
    """
    if not SAVE_EVAL:
        return
    cands = [e for e in eval_hist if e is not None]
    if at_rollback and cands:
        # 控えの一番古いもの（ROLLBACK_SEC 前）が、すでにマップを作った後かどうか
        settled = len(history) == history.maxlen and history[0][2]
        if not settled:
            print(f"📝 {now_str()} マップを作ってから {ROLLBACK_SEC:.1f} 秒以内に投擲モードに切り替わったので、"
                  "この盤面は評価用に保存しません")
            cands = []
    if cands:
        frame, rec = cands[0] if at_rollback else cands[-1]
        save_eval_record(frame, rec, event)
    eval_hist.clear()


if SAVE_EVAL:
    write_run_info()


def enter_static(reason, manual=False):
    global mode, digit_read_left, digit_slots, digit_windows, checks_since_decided, to_throw_run, slot_confs
    global map_items, map_dirty, late_cands, map_builds, split_logged, hold_left
    if mode == "static":
        flush_eval("manual_static", at_rollback=False)   # 静止中に [s] で静止モードをやり直すときは、今の盤面を保存してから
    eval_hist.clear()
    mode = "static"
    split_logged = False
    hidden_refs.clear()
    carried_numbers.clear()
    carried_refs.clear()
    ref_system_decided.clear()
    map_builds = 0
    to_throw_run = 0
    hold_left = MANUAL_HOLD_CHECKS if manual else 0
    if hold_left:
        print(f"⏸️ {now_str()} 手動で静止モードにしたので、{MANUAL_STATIC_HOLD_SEC:.0f} 秒間は自動で投擲モードに戻しません")
    history.clear()
    digit_slots, digit_windows, checks_since_decided = None, {}, 0
    late_cands = []
    slot_confs = {}
    map_items, map_dirty = None, False
    if formation_fill_enabled:
        digit_read_left = 0
        print(f"🟢 {now_str()} [静止モード]（{reason}）公式配置の並びで番号を付けます")
    elif classifier is not None:
        digit_read_left = DIGIT_READ_CHECKS
        print(f"🟢 {now_str()} [静止モード]（{reason}）{DIGIT_READ_CHECKS} 回だけ数字を読んで番号を決めます")
    else:
        digit_read_left = 0
        print(f"🟢 {now_str()} [静止モード]（{reason}）分類器が無いため、前回の番号付きの枠に位置で対応付けます")


def enter_throwing(reason, rollback):
    global mode, ref_boxes, last_field_canvas, formation_fill_enabled, digit_read_left, to_static_run, still_ref_boxes
    if mode == "static":
        # この盤面の評価用の記録を1つだけ保存する。自動のときは、モルックが当たる前（マップを戻した時点）のもの
        flush_eval("before_throw" if rollback else "manual_throw", at_rollback=rollback)
    back_sec = None
    if rollback and history:
        # この静止モードで番号が決まった（マップを作った）後の控えのうち、一番古いものに戻す。
        # 立て直してマップが出た直後（ROLLBACK_SEC 以内）に腕などで切り替わっても、
        # マップを作る前の古い盤面には戻さない（表示したマップが前の状態に戻って見えるのを防ぐ）
        k = next((i for i, h in enumerate(history) if h[2]), 0)
        ref_boxes, canvas, _ = history[k]
        if canvas is not None:
            last_field_canvas = canvas
        back_sec = (len(history) - 1 - k) * PROCESS_INTERVAL_SEC
    mode = "throwing"
    formation_fill_enabled = False
    digit_read_left = 0
    to_static_run, still_ref_boxes = 0, None
    print(f"🔴 {now_str()} [投擲モード]（{reason}）真上マップを止めます"
          + (f"（{back_sec:.1f} 秒前の状態に戻しました）" if back_sec is not None else ""))


def count_ok(n_upright):
    """立っている枠の本数が、許す範囲（12本 ± COUNT_TOLERANCE）に入っているか"""
    return abs(n_upright - N_SKITTLES) <= COUNT_TOLERANCE


def is_still(boxes, ref):
    """続き始めたフレームの枠 ref と比べて「止まっている」か。
    1本の見逃しや誤検出で止まっていない扱いにならないよう、対応の取れない枠は両側とも COUNT_TOLERANCE 本まで許す"""
    if ref is None or len(boxes) == 0 or len(ref) == 0:
        return False
    m = box_iou_matrix(boxes, ref)
    new_unmatched = int((m.max(axis=1) < STILL_IOU).sum())   # 今のフレームにだけある枠（誤検出・動いた枠）
    ref_unmatched = int((m.max(axis=0) < STILL_IOU).sum())   # 最初のフレームにだけある枠（見逃し・動いた枠）
    return new_unmatched <= COUNT_TOLERANCE and ref_unmatched <= COUNT_TOLERANCE


def tracking_lost(upright):
    """
    静止中、番号付きの枠（ref_boxes）の位置での追跡が途切れたかを調べる。戻り値: 途切れた番号のリスト（なければ空）
      追跡が途切れた = 番号付きの枠のうち、今の検出と対応が取れない（枠の幅以上ずれた）ものがある。
      ただし、1本の見逃しや人で一瞬隠れただけで投擲にならないよう、次のどちらかのときだけ「途切れた」とする。
        ・対応の取れない番号付きの枠があり、同時にどこにも対応しない新しい枠もある（＝別の場所へ動いた）
        ・対応の取れない番号付きの枠が COUNT_TOLERANCE 本より多い
    番号が決まる前（この静止モードでマップを作る前）は、ref_boxes が前の静止モードの位置なので調べない。
    """
    if map_items is None or not ref_boxes:
        return []
    ref = np.array([b for _, b in ref_boxes])
    pairs = match_boxes(upright, ref)
    lost = sorted(set(range(len(ref))) - {j for _, j in pairs})
    n_new = len(upright) - len(pairs)
    if (lost and n_new > 0) or len(lost) > COUNT_TOLERANCE:
        return [ref_boxes[j][0] for j in lost]
    return []


def read_into_windows(img, items):
    """[(枠, 添字 j), ...] の数字をまとめて読み、それぞれ digit_windows[j] に加える"""
    for (_, j), res in zip(items, read_digits(img, [b for b, _ in items])):
        if res is not None:
            digit_windows.setdefault(j, deque(maxlen=DIGIT_WINDOW)).append(res[2])


def assign_late_numbers(img, boxes, pairs):
    """
    番号が決まった後に現れた番号なしの枠に、まだ使われていない番号を付ける（movie 版と同じ）。
      ・同じ場所に続けて出ている枠を候補にし、処理のたびに数字を読む
      ・LATE_READ_CHECKS 回読めた候補に、使われていない番号をハンガリアン法で1対1に付ける
        （1〜12 の分類器の番号からしか選ばないので 1〜12 以外は付かず、使われている番号は選ばないので重複しない。
         12個とも使われていれば何もしない）
      ・読めた候補と空いている番号の数が同じなら消去法で全部に付け（確率は問わない）、
        数が合わないときは平均確率が LATE_MIN_PROB 以上のものだけ付ける
      ・付けた枠は番号付きの枠（ref_boxes）とマップ（map_items）に加え、以後の読み直しにも含める
    戻り値: 新しく番号を付けた [(boxes の添字, ref_boxes の添字), ...]
    """
    global late_cands, map_dirty
    used = {n for n, _ in ref_boxes}
    free_nums = [n for n in sorted(idx_to_number.values()) if n not in used]
    if not free_nums:
        late_cands = []
        return []
    matched = {i for i, _ in pairs}
    free_idx = [i for i in range(len(boxes)) if i not in matched]

    # 前の処理までの候補と位置で対応付けて、数字を読み足す
    cand_boxes = np.array([c["box"] for c in late_cands]).reshape(-1, boxes.shape[1])
    cp = match_boxes(boxes[free_idx], cand_boxes) if free_idx else []
    seen, matched_free = set(), set()
    to_read = []   # この処理で数字を読む候補（あとでまとめて1回で読む）
    for a, c in cp:
        i = free_idx[a]
        cand = late_cands[c]
        cand.update(box=boxes[i].copy(), miss=0, i=i, seen=cand["seen"] + 1)
        to_read.append(cand)
        seen.add(c)
        matched_free.add(i)
    for c, cand in enumerate(late_cands):
        if c not in seen:
            cand["miss"] += 1
            cand["i"] = None
    late_cands = [c for c in late_cands if c["miss"] <= LATE_MAX_MISS]

    # 候補と対応しない番号なしの枠は、新しい候補にする
    for i in free_idx:
        if i not in matched_free:
            cand = {"box": boxes[i].copy(), "probs": deque(maxlen=16), "miss": 0, "i": i, "seen": 1}
            to_read.append(cand)
            late_cands.append(cand)
    for cand, res in zip(to_read, read_digits(img, [c["box"] for c in to_read])):
        if res is not None:
            cand["probs"].append(res[2])

    # 十分読めた候補に、空いている番号を付ける
    ready = [c for c in late_cands if c["i"] is not None and len(c["probs"]) >= LATE_READ_CHECKS
             and not height_prior.is_hidden(c["box"])]
    # 真後ろに隠れている枠（数字が見えない）は、LATE_READ_CHECKS 回続けて見つかり、
    # 空いている番号がちょうど1つ・隠れている候補もちょうど1つのときだけ、消去法でその番号を付ける
    hidden = [c for c in late_cands if c["i"] is not None and height_prior.is_hidden(c["box"])
              and c["seen"] >= LATE_READ_CHECKS]

    choices = []
    if ready:
        avg = np.array([[np.mean([p.get(n, 0.0) for p in c["probs"]]) for n in free_nums] for c in ready])
        rows, cols = linear_sum_assignment(-avg)
        if len(ready) == len(free_nums):
            # 消去法: 読めた候補と空いている番号の数が同じなら、確率が低くても（遠くて数字が読めなくても）全部に付ける
            choices = [(ready[r], free_nums[c], float(avg[r, c])) for r, c in zip(rows, cols)]
        else:
            # 数が合わない（誤検出が混じっているかもしれない）ときは、確率が LATE_MIN_PROB 以上のものだけ付ける
            choices = [(ready[r], free_nums[c], float(avg[r, c])) for r, c in zip(rows, cols)
                       if avg[r, c] >= LATE_MIN_PROB]
    left = [n for n in free_nums if n not in {num for _, num, _ in choices}]
    if len(hidden) == 1 and len(left) == 1:
        choices.append((hidden[0], left[0], float("nan")))
    # 評価データ用の番号: 盤面の空き番号ではなく、評価データ側（引き継ぎを無視した割り当て）の空き番号から選ぶ。
    # 番号を付ける枠そのものは盤面と同じ。空き番号が盤面と同じ（引き継ぎで食い違っていない）なら盤面と同じ番号
    eval_used = {n for n, _ in ref_system_decided.values()}
    eval_free = [n for n in sorted(idx_to_number.values()) if n not in eval_used]
    eval_of = {}   # id(候補) → (番号, 確率)
    if eval_free == free_nums:
        eval_of = {id(c): (num, None if np.isnan(p) else p) for c, num, p in choices}
    elif choices and eval_free:
        read_choices = [c for c, _, p in choices if not np.isnan(p)]
        if read_choices:
            avg_e = np.array([[np.mean([pr.get(n, 0.0) for pr in c["probs"]]) for n in eval_free] for c in read_choices])
            for r, c in zip(*linear_sum_assignment(-avg_e)):
                eval_of[id(read_choices[r])] = (eval_free[c], float(avg_e[r, c]))
        left_e = [n for n in eval_free if n not in {v[0] for v in eval_of.values()}]
        hidden_choices = [c for c, _, p in choices if np.isnan(p)]
        if len(hidden_choices) == 1 and len(left_e) == 1:
            eval_of[id(hidden_choices[0])] = (left_e[0], None)
    added = []
    for cand, num, p in choices:
        j = len(ref_boxes)
        ref_boxes.append((num, cand["box"].copy()))
        if id(cand) in eval_of:
            ref_system_decided[j] = eval_of[id(cand)]
        if np.isnan(p):     # 隠れている枠: 読み直しの確率の平均に入れず、以後も読まない
            hidden_refs.add(j)
        else:
            digit_windows[j] = deque(cand["probs"], maxlen=DIGIT_WINDOW)
        if map_items is not None:   # マップにも加える（ほかの位置は動かさない）
            map_items.append((num, cand["box"].copy()))
            map_dirty = True
        late_cands = [c for c in late_cands if c is not cand]   # 中に配列があるので remove（== で比べる）は使えない
        added.append((cand["i"], j))
        how = ("真後ろに隠れている枠なので消去法" if np.isnan(p) else
               f"{'消去法, ' if len(ready) == len(free_nums) else ''}平均確率 {p:.2f}, {len(cand['probs'])} 回")
        print(f"➕ {now_str()} 後から検出された枠に {num}番を付けました"
              f"（{how}, {pos_text(cand['box'])}, 検出確信度 {float(cand['box'][4]):.2f}）")
    return added


def carry_corrections_to_slots(slot_idx):
    """digit_slots のうち slot_idx の枠を、まだ引き継いでいない「アプリ側で入れ替えた」スキットル
    （manual_corrections）と位置で対応付け、APP_MATCH_TOLERANCE_M 以内なら carried_numbers に入れる。
    読み始めのフレームで見逃していて後から加わった枠も引き継げるよう、枠が加わるたびに呼ぶ。
    1つの番号は1つの枠にしか付けない（ハンガリアン法・引き継ぎ済みの番号は除く）ので重複しない"""
    slot_idx = [j for j in slot_idx if j not in carried_numbers]
    used = set(carried_numbers.values())
    cands = [c for c in manual_corrections if int(c["n"]) not in used]
    if not slot_idx or not cands or H is None:
        return
    pts = np.array([field_point(digit_slots[j]) for j in slot_idx])
    pts[:, 0] -= fm.FIELD_WIDTH_M / 2.0
    app_pts = np.array([(c["x"], c["y"]) for c in cands])
    dist = np.hypot(pts[:, None, 0] - app_pts[None, :, 0], pts[:, None, 1] - app_pts[None, :, 1])
    for r, c in zip(*linear_sum_assignment(dist)):
        if dist[r, c] <= APP_MATCH_TOLERANCE_M:
            carried_numbers[slot_idx[r]] = int(cands[c]["n"])


def decide_from_windows(exclude_numbers=None, windows=None):
    if windows is None:
        windows = digit_windows
    prob_sum, prob_count = {}, {}
    for j, window in windows.items():
        acc = prob_sum.setdefault(j, {})
        for probs in window:
            for n, p in probs.items():
                acc[n] = acc.get(n, 0.0) + p
        prob_count[j] = len(window)
    return assign_numbers_from_probs(prob_sum, prob_count, exclude_numbers)


def process(frame, frame_count=0):
    """1枚の検出・モード切り替え・番号付け・マップ作り（movie 版のメインループの中身と同じ）
    frame_count: 起動してから何枚目に届いたフレームか（評価用の記録に使う）"""
    global mode, ref_boxes, to_throw_run, to_static_run, still_ref_boxes, digit_read_left, digit_slots
    global digit_windows, checks_since_decided, map_items, map_dirty, last_field_canvas
    global overlay_items, overlay_labels, last_counts, map_builds, split_logged, hold_left
    global ref_system_decided

    items = []
    flat = np.zeros((0, 6))
    upright_raw = None
    dets = detect(frame)
    if dets is not None:
        upright, flat = split_upright_flat(dets)
        last_counts = (len(upright), len(flat))
        upright_raw = upright   # 分ける前（高さの予想の材料にする）
        if mode == "static" and SPLIT_MERGED and h_prior is not None:
            # 本数が足りないとき、予想より縦に長い枠（真後ろにもう1本隠れている）を2つに分ける
            # （横長の枠があるフレームは投擲が始まっているので分けない）
            upright, split_info = h_prior.split_merged(upright, N_SKITTLES, n_flat=len(flat))
            if split_info and not split_logged:   # ログは静止モード1回につき最初の1回だけ
                print(f"✂️ {now_str()} 2本がまとまった枠を分けました: "
                      + ", ".join(f"({pos_text(b)}, 予想より +{e:.1f}px)" for b, e in split_info))
                split_logged = True
            # 検出器が2本を別々に出せたときも、奥の枠は数字が手前に隠れているので読まない
            upright = h_prior.mark_stacked(upright)
        if mode == "static":
            lost_nums = tracking_lost(upright)
            trigger = len(flat) > 0 or not count_ok(len(upright)) or bool(lost_nums)
            if hold_left > 0:
                # [s] の後の待ち時間の間は、切り替えの条件を数えない（待ち時間が終わってから改めて数える）
                hold_left -= 1
                to_throw_run = 0
                if hold_left == 0:
                    print(f"▶️ {now_str()} 手動の静止モードの待ち時間が終わりました。ここから自動の切り替えに戻します")
            else:
                to_throw_run = to_throw_run + 1 if trigger else 0
            if to_throw_run >= TO_THROW_CHECKS:
                enter_throwing(f"自動: 立っている枠 {len(upright)} 本・横長の枠 {len(flat)} 個"
                               + (f"・追跡が途切れた {', '.join(f'{n}番' for n in lost_nums)}" if lost_nums else ""),
                               rollback=True)
                for kind, bs in (("立", upright), ("横", flat)):
                    for b in sorted(bs, key=lambda b: (round(float(b[3]) / 20), float(b[0]))):
                        print(f"   {kind} ({pos_text(b)}, 検出確信度 {float(b[4]):.2f})")
        else:
            if len(flat) == 0 and count_ok(len(upright)):
                # 続き始めたフレームの枠とほぼ同じ位置にあれば「止まっている」とみなす
                if is_still(upright, still_ref_boxes):
                    to_static_run += 1
                else:
                    still_ref_boxes, to_static_run = upright, 1
            else:
                still_ref_boxes, to_static_run = None, 0
            if to_static_run >= TO_STATIC_CHECKS:
                enter_static(f"自動: 横長の枠なし・立っている枠 {len(upright)} 本が {TO_STATIC_SEC:.1f} 秒止まっている")

        boxes = upright if mode == "static" else np.vstack([upright, flat])

        labels = [None] * len(boxes)
        labels_for_eval = [None] * len(boxes)   # 評価実験用。引き継いだ番号ではなく、システム自身が読んだ番号（無ければ None）
        if mode == "static":
            if formation_fill_enabled:
                if len(boxes) == N_SKITTLES:
                    first = not ref_boxes
                    ref_boxes = [(n, b.copy()) for n, b in zip(formation_numbers(boxes), boxes)]
                    if first:
                        print(f"🔢 {now_str()} 公式配置の並びで番号を付けました:")
                        for n, b in sorted(ref_boxes, key=lambda t: t[0]):
                            print(f"   {n:2d}番 ({pos_text(b)}, 検出確信度 {float(b[4]):.2f})")
            elif digit_read_left > 0:
                if digit_slots is None:
                    digit_slots = boxes.copy()
                    carried_numbers.clear()
                    app_layout = fetch_app_layout() if H is not None else None
                    # 引き継ぐのは、アプリ側で番号を入れ替えたスキットルだけ（それ以外は毎回カメラの読みで決める）
                    new_swaps = update_manual_corrections(app_layout)
                    if new_swaps:
                        print(f"✏️ {now_str()} アプリ側で番号が入れ替えられていました: "
                              + ", ".join(str(c["n"]) for c in sorted(new_swaps, key=lambda c: c["n"])))
                    carry_corrections_to_slots(range(len(digit_slots)))
                slot_pairs = match_boxes(boxes, digit_slots)
                to_read = []   # この処理で読む [(枠, スロットの添字), ...]（あとでまとめて1回で読む）
                for i, j in slot_pairs:
                    digit_slots[j] = boxes[i]
                    # 引き継いだ枠も実際に読む（盤面には使わないが、評価実験用の記録にはシステム自身の読み取り結果を残すため）
                    to_read.append((boxes[i], j))
                    slot_confs.setdefault(j, []).append(float(boxes[i][4]))
                # 読み始めのフレームで見逃していた枠（遠くて小さいスキットルなど）も、現れた時点から読む対象に加える
                matched_now = {i for i, _ in slot_pairs}
                new_slots = []
                for i in range(len(boxes)):
                    if i not in matched_now:
                        j = len(digit_slots)
                        digit_slots = np.vstack([digit_slots, boxes[i:i + 1]])
                        to_read.append((boxes[i], j))
                        slot_confs.setdefault(j, []).append(float(boxes[i][4]))
                        new_slots.append(j)
                # 後から加わった枠も、アプリ側で入れ替えたスキットルの位置にあれば引き継ぐ
                carry_corrections_to_slots(new_slots)
                read_into_windows(frame, to_read)
                digit_read_left -= 1
                if digit_read_left == 0:
                    # 読み取りの間にどの枠の位置にも見つからなかった入れ替え＝そのスキットルは動いた（倒れた）ので、もう引き継がない
                    still = set(carried_numbers.values())
                    manual_corrections[:] = [c for c in manual_corrections if int(c["n"]) in still]
                    # 読めた回数が少なすぎる枠（一瞬だけの誤検出など）は番号を決める対象から外す
                    digit_windows = {j: w for j, w in digit_windows.items() if len(w) >= SLOT_MIN_READS}
                    # 評価実験用: 引き継ぎを一切考慮しない、システム単独での割り当て（引き継いだ枠も含めた
                    # 全部の枠で1回だけハンガリアン法をするので、評価データの中で番号は重複しない）
                    system_decided = decide_from_windows()
                    # 盤面用: 引き継いだ番号を除いた残りを、引き継いでいない枠に割り当てる
                    board_windows = {j: w for j, w in digit_windows.items() if j not in carried_numbers}
                    decided = decide_from_windows(exclude_numbers=set(carried_numbers.values()), windows=board_windows)
                    order = sorted(decided)
                    ref_boxes = [(decided[j][0], digit_slots[j].copy()) for j in order]
                    carried_refs.clear()
                    ref_order = list(order)   # ref_boxes の添字 k → digit_slots の添字 j
                    for j, num in carried_numbers.items():
                        carried_refs.add(len(ref_boxes))
                        ref_boxes.append((num, digit_slots[j].copy()))
                        ref_order.append(j)
                    # 評価データは盤面（引き継ぎ）とは独立に、システム単独の割り当てをそのまま使う
                    ref_system_decided = {k: system_decided[j] for k, j in enumerate(ref_order) if j in system_decided}
                    # 引き継いだ枠の読み取りも残す（盤面には使わないが、評価データの読み直しに使う）
                    digit_windows = {k: digit_windows[j] for k, j in enumerate(ref_order) if j in digit_windows}
                    checks_since_decided = 0
                    print(f"🔢 {now_str()} 数字認識（{DIGIT_READ_CHECKS} 回の平均）で番号を決めました:")
                    for j in sorted(order, key=lambda j: decided[j][0]):
                        num, p = decided[j]
                        cs = slot_confs.get(j, [float(digit_slots[j][4])])
                        print(f"   {num:2d}番 (平均確率 {p:.2f}, {len(digit_windows[order.index(j)])} 回, "
                              f"{pos_text(digit_slots[j])}, 検出確信度 平均 {np.mean(cs):.2f} / 最小 {min(cs):.2f})")
                    if carried_numbers:
                        print(f"↪️ {now_str()} 動いていないピンは前回の番号を引き継ぎました: "
                              + ", ".join(str(n) for n in sorted(carried_numbers.values())))

            if digit_read_left == 0 and ref_boxes:
                pairs = match_boxes(boxes, np.array([b for _, b in ref_boxes]))
                for i, j in pairs:
                    ref_boxes[j] = (ref_boxes[j][0], boxes[i].copy())
                # 番号が決まって最初の処理で、この時点の位置をマップ用に固定する（以後、位置は更新しない）
                if map_items is None:
                    map_items = [(n, b.copy()) for n, b in ref_boxes]
                    map_dirty = True
                if not formation_fill_enabled and classifier is not None and digit_windows:
                    checks_since_decided += 1
                    if checks_since_decided % REREAD_CHECKS == 0:
                        # 引き継いだ枠も読む（盤面には使わず、評価データの割り当てにだけ使う）
                        read_into_windows(frame, [(boxes[i], j) for i, j in pairs if j not in hidden_refs])
                        decided = decide_from_windows(
                            exclude_numbers={ref_boxes[j][0] for j in (carried_refs | hidden_refs)},
                            windows={j: w for j, w in digit_windows.items() if j not in carried_refs})
                        changed = [(j, ref_boxes[j][0], num) for j, (num, _) in decided.items()
                                   if num != ref_boxes[j][0]]
                        if changed:
                            for j, _, num in changed:
                                ref_boxes[j] = (num, ref_boxes[j][1])
                                if map_items is not None:
                                    map_items[j] = (num, map_items[j][1])
                            map_dirty = True
                            print(f"🔁 {now_str()} 読み直しで番号が変わりました: "
                                  + ", ".join(f"{old}番→{new}番" for _, old, new in changed))
                        # 評価データも読み直す。引き継ぎを無視して全部の枠で割り当て直す（盤面とは独立）。
                        # 除くのは、隠れている枠に消去法で付けた評価データ側の番号だけ
                        eval_decided = decide_from_windows(
                            exclude_numbers={ref_system_decided[j][0] for j in hidden_refs if j in ref_system_decided})
                        for j in digit_windows:
                            if j in eval_decided:
                                ref_system_decided[j] = eval_decided[j]
                            else:
                                ref_system_decided.pop(j, None)
                # 番号が決まった後に現れた番号なしの枠に、空いている番号を付ける（数字で番号を決めた静止モードのとき）
                if not formation_fill_enabled and classifier is not None and map_items is not None:
                    pairs = pairs + assign_late_numbers(frame, boxes, pairs)
                for i, j in pairs:
                    labels[i] = ref_boxes[j][0]
                    labels_for_eval[i] = ref_system_decided[j][0] if j in ref_system_decided else None

        for b, num in zip(boxes, labels):
            x1, y1, x2, y2 = (int(v) for v in b[:4])
            if num is not None:
                color, text = (0, 255, 0), f"{num}"
            else:
                color, text = (0, 165, 255), ("?" if mode == "static" else "")
            if height_prior.is_split_back(b):   # 分けてできた奥の枠（推定の枠）は紫で、番号の後ろに h
                color, text = (255, 0, 255), text + "h"
            elif height_prior.is_hidden(b):     # 重なりで判定した奥の枠（検出器が出した枠）は色を変えず、番号の後ろに h
                text = text + "h"
            if VERBOSE:
                print(f"{'📌' if num is not None else '🔍'} {text or '-':>2} {pos_text(b)} 確信度: {float(b[4]):.2f}")
            items.append((x1, y1, x2, y2, color, text))
    else:
        last_counts = (0, 0)

    # 真上マップ: 番号が決まった時点の位置で1回だけ作り、以後は番号が変わったときだけ描き直す
    if mode == "static" and H is not None and map_dirty and map_items:
        map_dirty = False
        if map_builds == 0 and dets is not None:
            update_top_height(boxes)   # この静止モードで最初に作るとき、足元の見える枠で高さを合わせ直す
            # 同じく静止モード1回につき1回だけ（番号が決まった瞬間）、単独で立っている枠を高さの予想の材料に足す
            if h_prior is not None and upright_raw is not None:
                was_ready = h_prior.ready
                n_add = h_prior.add_samples(upright_raw, flat)
                if n_add:
                    print(f"📐 {now_str()} 枠の高さの材料を {n_add} 個足しました（計 {len(h_prior.samples)} 個"
                          + (f", ばらつき {h_prior.res_std:.2f}px）" if h_prior.ready
                             else f"。外れたものを除いて {height_prior.MIN_SAMPLES} 個そろうまで分けません）"))
                    if h_prior.ready and not was_ready:
                        print(f"📐 枠の高さの予想ができたので、ここから2本がまとまった枠を分けます")
        field_canvas, _, outside = fm.build_map(map_items, H, H_top, map_prior)
        if outside:
            print(f"  ⚠️ フィールド外と判定: {len(outside)} 本（校正を確認してください）")
        push_layout_to_app(map_items, H)
        # 初期配置の静止モードの間は、公式の初期配置の固定のマップのまま（次に静止モードに入るまで置き換えない）
        if not formation_fill_enabled:
            last_field_canvas = field_canvas
        map_builds += 1

    if mode == "static":
        # 3つ目は「この静止モードで番号が決まり、マップを作った後か」
        history.append(([(n, b.copy()) for n, b in ref_boxes], last_field_canvas, map_items is not None))
        if SAVE_EVAL:
            # 番号が決まった後なら、この時点の記録の候補を積む（保存は投擲モードに切り替わる直前に1つだけ）
            # 最初の静止モード（初期配置。公式配置の並びで番号を付ける）は評価の対象にしないので記録しない
            decided_now = map_items is not None and dets is not None and not formation_fill_enabled
            eval_hist.append((frame, make_eval_record(frame, frame_count, boxes, labels_for_eval, flat)) if decided_now else None)

    if mode == "static":
        if formation_fill_enabled:
            label1 = "Mode: STATIC (formation)"
        elif digit_read_left > 0:
            label1 = f"Mode: STATIC (reading digits {DIGIT_READ_CHECKS - digit_read_left}/{DIGIT_READ_CHECKS})"
        else:
            label1 = "Mode: STATIC (IDs fixed)"
        if hold_left > 0:
            label2 = f"Manual hold  auto switch off ({hold_left * PROCESS_INTERVAL_SEC:.0f} s)  [T] THROWING"
        else:
            label2 = f"Auto switch  [T] THROWING  (trigger {to_throw_run}/{TO_THROW_CHECKS})"
        color = (0, 200, 0)
    else:
        label1 = "Mode: THROWING (map frozen)"
        label2 = f"Auto switch  [S] STATIC  (still {to_static_run}/{TO_STATIC_CHECKS})"
        color = (0, 0, 220)
    proc_ms = 1000 * sum(proc_times) / len(proc_times) if proc_times else 0.0
    overlay_labels = [(label1, color), (label2, color),
                      (f"Proc: {proc_ms:.0f} ms / interval {PROCESS_INTERVAL_SEC * 1000:.0f} ms", (255, 255, 255))]
    overlay_items = items   # 最後にまとめて置き換える（表示のスレッドが途中の状態を読まないように）


# ==========================================
# 7. 検出のスレッド
# ==========================================
latest = {"frame": first_frame, "count": first_count}   # 表示のスレッドが置く最新のフレーム
latest_lock = threading.Lock()
key_queue = queue.Queue()     # 表示のスレッドで押されたキー（s / t）を検出のスレッドに渡す
stop_event = threading.Event()


def worker_loop():
    global proc_count
    last_done = 0
    next_time = time.perf_counter()
    try:
        while not stop_event.is_set():
            wait = next_time - time.perf_counter()
            if wait > 0:
                stop_event.wait(wait)
                continue
            with latest_lock:
                frame, count = latest["frame"], latest["count"]
            if count == last_done:            # まだ新しいフレームが来ていない
                stop_event.wait(0.005)
                continue
            next_time = time.perf_counter() + PROCESS_INTERVAL_SEC
            # キー操作は、次の処理の前に反映する
            while not key_queue.empty():
                k = key_queue.get_nowait()
                if k == "s":
                    enter_static("手動", manual=True)
                elif k == "t":
                    enter_throwing("手動", rollback=False)
            t0 = time.perf_counter()
            process(frame, count)
            dt = time.perf_counter() - t0
            proc_times.append(dt)
            all_proc_times.append(dt)
            proc_count += 1
            last_done = count
    except Exception:
        traceback.print_exc()
        print("⚠️ 検出のスレッドでエラーが起きたので終了します。")
        stop_event.set()


worker = threading.Thread(target=worker_loop, daemon=True)
worker.start()


# ==========================================
# 8. 表示・保存（メインのスレッド）
# ==========================================
def draw_overlay(img):
    """検出のスレッドが最後に出した結果を img に描く"""
    if FILTER_MODE == "roi" and field_roi is not None:
        cv2.polylines(img, [field_roi.astype(np.int32)], True, (0, 255, 255), 2)
    elif FILTER_MODE == "auto" and field_outline:
        cv2.polylines(img, field_outline, False, (0, 255, 255), 2)
    for x1, y1, x2, y2, color, text in overlay_items:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
        if text:
            cv2.putText(img, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
            cv2.putText(img, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    for k, (text, color) in enumerate(overlay_labels):
        cv2.putText(img, text, (10, 35 + 35 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


shown_canvas = None         # "separate" のとき、マップのウィンドウに最後に出したマップ
# 真上マップを重ねる場所（"inset" のとき）: 映像の左側の、検出をしない範囲（検出範囲の左端より左）。左上のモード表示の下から
map_inset = (fm.MapInset((SOURCE_WIDTH, SOURCE_HEIGHT), right=None if det_rect is None else det_rect[0])
             if VIDEO_LAYOUT == "inset" else None)
shown = 0
last_count = first_count
last_log_time = time.perf_counter()
log_count, log_shown, log_proc = first_count, 0, 0
frame = first_frame

while not stop_event.is_set():
    view = frame.copy()
    draw_overlay(view)
    canvas = last_field_canvas
    if map_inset is not None:
        map_inset.draw(view, canvas)   # 左側の検出しない範囲に真上マップを重ねる
    cv2.imshow("Molkky Live (Number Recognition)", cv2.resize(view, (DISPLAY_WIDTH, DISPLAY_HEIGHT)))
    if map_inset is None and canvas is not None and canvas is not shown_canvas:
        cv2.imshow("Field Map (top-down 4m x 10m)", canvas)   # "separate": マップは別のウィンドウ（変わったときだけ描き直す）
        shown_canvas = canvas
    shown += 1
    # 元の映像の保存は、読み込みのスレッド（camera.LatestFrameReader）が行う

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        print("⚠️  'q' が押されました。終了します...")
        break
    elif key in (ord("s"), ord("t")):
        key_queue.put(chr(key))

    now = time.perf_counter()
    if LOG_INTERVAL_SEC is not None and now - last_log_time >= LOG_INTERVAL_SEC:
        span = now - last_log_time
        ms = 1000 * sum(proc_times) / len(proc_times) if proc_times else 0.0
        up, fl = last_counts
        print(f"{'🟢 静止' if mode == 'static' else '🔴 投擲'} | 立 {up:2d}本・横 {fl}個 | "
              f"表示 {(shown - log_shown) / span:4.1f} fps | カメラ {(last_count - log_count) / span:4.1f} fps | "
              f"検出 {(proc_count - log_proc) / span:3.1f} 回/秒（1回 {ms:.0f} ms）")
        last_log_time, log_count, log_shown, log_proc = now, last_count, shown, proc_count

    # 次のフレームが届くまで待つ
    frame, count = reader.read(last_count)
    if frame is None:
        print("映像が終了しました。")
        break
    last_count = count
    with latest_lock:
        latest["frame"], latest["count"] = frame, count

stop_event.set()
worker.join(timeout=5)
if mode == "static":
    flush_eval("end", at_rollback=False)   # 静止モードのまま終わったときは、最後の盤面を保存する
reader.stop()   # 元の映像を保存しているときは、ここで動画を閉じる
cv2.destroyAllWindows()

total = time.perf_counter() - run_start
print(f"\n📈 集計（{total:.0f} 秒）")
print(f"   表示したフレーム: {shown}（{shown / total:.1f} fps）/ 届いたフレーム {last_count}")
if all_proc_times:
    print(f"   検出・番号付け  : {proc_count} 回（{proc_count / total:.1f} 回/秒）/ 1回 平均 "
          f"{1000 * np.mean(all_proc_times):.0f} ms・最大 {1000 * max(all_proc_times):.0f} ms"
          f"（間隔 {PROCESS_INTERVAL_SEC * 1000:.0f} ms）")
if RAW_VIDEO_PATH:
    print(f"   元の映像: {RAW_VIDEO_PATH}（{last_count} フレーム。movie 版の INPUT_VIDEO_PATH に指定すると処理し直せる）")
if SAVE_EVAL:
    print(f"   評価用: {EVAL_DIR}（静止モードの記録 {eval_snap_count} 件。採点は evaluate_snapshots.py）")
