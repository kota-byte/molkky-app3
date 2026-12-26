import math
import multiprocessing as mp
import os
import random
import sys
from contextlib import contextmanager

import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

# このファイルはStreamlit・DBへの依存を一切持たない（import math/random/pandas
# だけで完結する）。run_simulationの候補・試行をmultiprocessingで複数プロセスに
# 分散するには、ワーカー関数がpickle可能なトップレベル関数である必要があるが、
# app.py自身はトップレベルでst.set_page_config()やDB接続を行っているため、
# そこに定義した関数を子プロセスにimportさせると副作用が重複してしまう。
# そのためシミュレーションエンジン本体をこの独立ファイルに切り出している。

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

#  評価実験シート（スキットル配置の生座標が残っている行）で、通常の
#  障害物フラグが8方位とも0本（＝周囲threshold以内に何も無い）の投擲を
#  対象に、奥(n)方位だけ半径を広げて「成功以外（得点あり失敗/ガシャ）」に
#  なった率を調べたところ、0.8m以内に奥方位のスキットルがあるかどうかで
#  大きな差が出た（0.5m・1.0mでも同様の傾向）。モルックは投げたスキットル
#  自体が的に当たった後も前に進み続けるため、的の奥にあるスキットルは
#  手前・左右よりずっと遠くからでも巻き込まれやすい、という実際の物理に
#  合う結果。サンプル数とのバランスで0.8mを採用
#
#  距離別に見ると3.5m（至近距離）だけ傾向が違い、奥の有無によらず常に
#  高め（約5〜6割）だった。盤面全体が小さくまとまっているため、3.5mでは
#  「周囲に本当に何も無い」投擲がほぼ存在しない（的から一番近い他の
#  スキットルまでの距離を見ても大半が0.8m以内）ことが原因と見られ、
#  サンプルも16件と少なく奥方位の効果を正しく測れていない可能性が高いため、
#  3.5mを除いた他の距離（4.0m以上）だけを合算して最終値を決めた
#  （2026-12-18時点、評価実験シート全体のflag_count=0・4.0m以上の投擲
#  415件（kota含む。モデル較正用途のため[[project_kota_is_experimenter_not_subject]]
#  の除外対象外）を対象に算出。_other_rate_forのflag_count=0の扱いに反映）
_REAR_OBSTACLE_RADIUS_M = 0.8

def get_obstacle_info(target_num, skittle_coords, threshold=0.225, skittle_diameter=0.059,
                       close=0.2, near=0.4, rear_radius=_REAR_OBSTACLE_RADIUS_M):
    """get_obstacle_flags()とget_obstacle_proximity_counts()を1回の走査で
    まとめて計算する版（シミュレーションのホットパス用）。
    close_count/near_countは「本数」ではなく「その範囲に障害物がある方位の
    数」（同じ方角に複数本重なっていても1として数える。塞がれているかは
    方角の種類で決まるため。throw_logs側のclose_count＝8方位フラグの合計も
    方位の種類数なので、意味を揃えている）
    has_rearは、通常のflags（threshold基準）とは別に、奥(n)方位だけ
    rear_radius以内に何かあるかを見た真偽値（_other_rate_for専用。
    flags['n']はthreshold以内かどうかなのでhas_rearとは別物＝
    flags['n']=0でもhas_rear=Trueはあり得る）
    戻り値は (flags辞書, close_count, near_count, has_rear)"""
    if skittle_coords[target_num] is None:
        return {}, 0, 0, False

    tx, ty = skittle_coords[target_num]
    dirs = ['n', 'ne', 'e', 'se', 's', 'sw', 'w', 'nw']
    flags = {d: 0 for d in dirs}
    center_threshold = threshold + skittle_diameter
    close_dirs = set()
    near_dirs = set()
    has_rear = False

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

        if direction == 'n' and dist <= rear_radius:
            has_rear = True

    if co_located_nums:
        _assign_colocated_dirs(target_num, co_located_nums, flags, dirs)
        has_rear = True  # 同じマスに重なっている＝距離0なので奥方位扱いで安全側に倒す

    close_count = len(close_dirs) + len(co_located_nums)
    near_count = len(near_dirs - close_dirs)
    return flags, close_count, near_count, has_rear

# 投げた距離（狙った的のy座標、0.5m刻み）ごとの「的自身が当たって動いた距離」の
# 実測ヒストグラム（throw_logsの「スキットル配置」→「スキットル配置（投擲後）」を
# 番号ごとに比較、成功・ガシャ（複数本倒れた）のみ、カメラの番号取り違えと思われる
# 2.0m超の移動は除外。distanceは0.1m単位に丸めてカメラの格子解像度に合わせている。
# 2026-12-22時点、Sheets直接集計、335件。6.0m以上はサンプルが少ない(n=31)ため
# 1つにまとめている。距離は3.5m〜5.0mで伸び、5.0mを超えると逆に短くなる傾向が
# あったが、6.0m以上はサンプル不足で確証は無い）
_TARGET_FALL_DIST_HIST_BY_THROW_DIST = {
    3.5: {0.0: 14, 0.1: 7, 0.2: 1, 0.3: 1, 0.4: 1, 0.5: 2, 0.6: 3, 0.7: 2, 0.8: 1, 1.1: 3, 1.4: 1, 1.6: 1},
    4.0: {0.0: 24, 0.1: 16, 0.2: 7, 0.3: 5, 0.4: 7, 0.5: 4, 0.6: 4, 0.7: 4, 0.8: 1, 0.9: 2, 1.1: 4, 1.2: 4, 1.3: 1, 1.6: 1, 1.7: 1},
    4.5: {0.0: 23, 0.1: 6, 0.2: 4, 0.3: 5, 0.4: 10, 0.5: 6, 0.6: 1, 0.7: 5, 0.8: 5, 0.9: 7, 1.0: 4, 1.1: 3, 1.2: 3, 1.4: 1, 1.5: 1, 1.6: 1, 1.7: 1},
    5.0: {0.0: 13, 0.1: 4, 0.2: 2, 0.3: 4, 0.4: 2, 0.5: 2, 0.6: 6, 0.7: 2, 0.8: 2, 0.9: 4, 1.0: 3, 1.1: 1, 1.2: 1, 1.4: 1, 1.5: 1, 1.6: 1, 1.7: 1, 1.8: 2},
    5.5: {0.0: 16, 0.1: 6, 0.2: 3, 0.3: 2, 0.4: 1, 0.5: 1, 0.6: 3, 0.7: 2, 0.8: 3, 0.9: 2, 1.2: 1, 1.3: 2, 1.4: 1, 1.7: 1},
    6.0: {0.0: 16, 0.1: 2, 0.2: 1, 0.3: 1, 0.4: 2, 0.5: 3, 0.6: 2, 0.7: 1, 0.9: 2, 1.1: 1},   # 6.0m以上(n=31)をまとめたもの
}

# 巻き込まれて（ガシャ・得点あり失敗で）倒れたスキットル自身の移動距離の実測
# ヒストグラム。上と同じthrow_logsデータから、「動いた」と判定された743件を
# 的からの距離では分けずにまとめたもの（距離別の実測はまだ無いため）。2026-12-22時点
_COLLATERAL_FALL_DIST_HIST = {
    0.1: 492, 0.2: 50, 0.3: 15, 0.4: 24, 0.5: 20, 0.6: 23, 0.7: 16, 0.8: 21,
    0.9: 14, 1.0: 11, 1.1: 7, 1.2: 5, 1.3: 6, 1.4: 2, 1.6: 9, 1.7: 15, 1.8: 6, 1.9: 5, 2.0: 2,
}

def _sample_fall_distance(hist):
    """ヒストグラム（距離→件数）から件数を重みにして実測値を1つそのまま
    抜き出す（分布を当てはめず、観測値自体を再サンプリングする）"""
    return random.choices(list(hist.keys()), weights=list(hist.values()), k=1)[0]

def get_fall_offset(throw_dist=None):
    """倒れたスキットルの移動量を返す（dx, dy）。距離はthrow_logsの実測データ
    からそのまま再サンプリングする（lognormal等への当てはめはしない）。
    throw_distが渡された時（的自身が倒れた場合）は投げた距離ごとの
    ヒストグラムを、渡されない時（巻き込みで倒れた場合）は全体をまとめた
    ヒストグラムを使う。方向（角度）は実測データが無いため、従来通り
    奥(投擲方向)を中心に左右にブレるという仮定のまま"""
    if throw_dist is not None:
        bucket = min(_TARGET_FALL_DIST_HIST_BY_THROW_DIST, key=lambda b: abs(b - throw_dist))
        distance = _sample_fall_distance(_TARGET_FALL_DIST_HIST_BY_THROW_DIST[bucket])
    else:
        distance = _sample_fall_distance(_COLLATERAL_FALL_DIST_HIST)
    angle_deg = random.gauss(0, 30)
    angle_rad = math.radians(angle_deg)
    dx = distance * math.sin(angle_rad)
    dy = distance * math.cos(angle_rad)
    return dx, dy

# 「成功（狙った番号だけが倒れる）」以外に何か起きる（得点あり失敗+ガシャ）
# 確率...ではなく、「成功しなかった場合に限って」それが完全ミスではなく
# 得点あり失敗/ガシャになる条件付き確率 P(other | not success) を持つ。
#
# 2026-12-18以前は無条件のP(other)をそのままrateに加算していたが、rateと
# このP(other)はそれぞれ別の過去データ条件（距離+障害物パターン／障害物
# 方位数）から独立に推定しているため、単純に足すと1.0を超えることが
# あり（特に密集した的でrateも高めに出た場合）、上限でキャップするしか
# なく、キャップに複数の候補が張り付いて比較できなくなる問題があった。
# 「not successの場合に限った条件付き確率」に変えれば、どんなrateと
# 組み合わせても1-(1-rate)*(1-this)は数学的に必ず0〜1に収まるため、
# キャップ自体が不要になる（詳しくはget_candidate_ratesのdocstring参照）。
#
# 障害物方位数（flag_count）ごとのthrow_logs実データ（2026-12-18時点、
# Postgres直接集計、player除くtest、1442件）から算出：
# 0本: miss46.2%/other15.8%→条件付き25.5%(n=1082)
# 1本: miss35.2%/other36.1%→条件付き50.6%(n=230)
# 2本以上: miss31.4%/other68.6%→条件付き68.6%(n=130、2/3/4/5/6本まとめ）
#
# ただしflag_count=0は、_REAR_OBSTACLE_RADIUS_Mのコメントにある通り
# 奥方位の離れたスキットルの有無で条件付き確率も59.5% vs 16.5%と大きく
# 割れている（評価実験シート、3.5m除く）ため、0本の場合だけhas_rearで
# 2値に分けた値を使う。1本以上はまだこの分割を検証していないため、
# 従来通りflag_countだけで決める
# 2026-12-27に再推定：巻き込み半径1.0m以内に候補が1本以上ある「成功しなかった投擲」
# （throw_logsシート・kota含む・初手ブレイク除く）で、得点あり失敗かガシャになった割合を
# 区分ごとに集計し、以前の値を20件分の重みとして混ぜた（候補0本の投擲はシミュレーション
# 上もともと0点になるため集計から除く）。古い60%で推定→新しい40%で評価したところ、
# 4分類のBrierスキルが+0.026→+0.030（ブートストラップで90%の確率で改善）。
# 以前の値（12/08時点）は 0.595／0.165／0.506／0.686
_OTHER_RATE_FLAG0_WITH_REAR = 0.601  # flag_count=0 かつ奥0.8m以内にスキットルあり（実データ35/58）
_OTHER_RATE_FLAG0_NO_REAR = 0.225    # flag_count=0 かつ奥0.8m以内に無し（実データ50/217）
_OTHER_RATE_BY_FLAG_COUNT = {1: 0.563}   # 実データ67/117
_OTHER_RATE_FLAG2PLUS_DEFAULT = 0.667    # 実データ37/56

def _other_rate_for(flag_count, has_rear=False):
    """戻り値は無条件のP(other)ではなく、P(other | 成功しなかった場合)。
    呼び出し側はrateと単純に足してはいけない。「1 - (1-rate)*(1-戻り値)」
    （＝成功か、成功しなかった上でさらにこの条件付き確率で得点が入るか）
    として組み合わせること"""
    if flag_count == 0:
        return _OTHER_RATE_FLAG0_WITH_REAR if has_rear else _OTHER_RATE_FLAG0_NO_REAR
    return _OTHER_RATE_BY_FLAG_COUNT.get(flag_count, _OTHER_RATE_FLAG2PLUS_DEFAULT)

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
# (候補数の上限（この本数以下ならこの確率）, ガシャになる確率)。最後のNoneは上限無し。
# 巻き込み半径（_COLLATERAL_RADIUS_M=1.0m）以内の候補数で数えた値。throw_logsシート
# （kota含む）の得点あり失敗・ガシャ189件から集計し、上と同じくK=4で仮値とブレンドした。
# 以前の0.5m用の表は 0〜2本0.48／3〜5本0.52／6本以上0.73（12/08時点の58件から推定）。
# 12/23に一度1.0m用に置き換え→計算時間を気にして0.5mに戻し→12/24、成功率計算の高速化で
# 時間に余裕ができたため再び1.0mにした（半径と表は必ずセットで変えること）
_GASHA_PROB_BY_CAND_COUNT = [
    (2, 0.51),     # 1〜2本（実データ 10/21 = 0.48）
    (5, 0.64),     # 3〜5本（実データ 27/42 = 0.64）
    (None, 0.70),  # 6本以上（実データ 88/126 = 0.70）
]

def _gasha_prob_for_candidate_count(n):
    for upper, prob in _GASHA_PROB_BY_CAND_COUNT:
        if upper is None or n <= upper:
            return prob
    return _GASHA_PROB_BY_CAND_COUNT[-1][1]

# throw_logsの「得点あり失敗」かつ密着フラグが1方向だけ立っている行
# （＝倒れたのがほぼ確実にその方向と推定できるケース）を母数込みで集計した
# 結果、前後（奥28.6%・手前25.0%）はほぼ差が無かった一方、左右で明確な差
# （左40.7%・右16.7%、比は約2.44倍）が出たため、奥優遇ではなく左右優遇の
# 係数に変更。値は「真左/真右の重み比が2.44倍になる」よう(1+f)/(1-f)=2.44
# から逆算（f≈0.42）。個人ごとの推定は「どれが倒れたか」自体が間接推定で
# 1人あたりのサンプルが少なすぎるため行わず、全員共通の値として使う
_COLLATERAL_DIRECTION_FACTOR = 0.42

# ガシャで実際に倒れた本数の内訳を、投げる前の盤面の密集度
# （_board_close_pairsが返す「0.5m以内のペア数」）別に分けた実測分布
# （2026-12-22時点、throw_logsの「倒れたスキットル番号」列と「スキットル配置」
# （投げる前）から直接集計、全367件）。密集度が高いほど倒れる本数も
# はっきり増える傾向が出ている（平均：0〜9ペア=2.51本、10〜24=3.33本、
# 25〜44=4.16本、45〜64=5.56本、65以上=7.92本。close_pairsと倒れた本数の
# Pearson相関r=0.598）。キーは「このペア数未満ならこのバケット」という
# 上限（最後のNoneは上限無し＝catch-all）。以前の_GASHA_COUNT_WEIGHTS
# （密集度を区別しない一律の分布、全61件）はこれに置き換えた。
# 2026-12-27に再推定：上の367件には番号を狙わない「ガシャ狙い」の投擲や初手ブレイクも
# 含まれていて、番号を狙った投擲がたまたまガシャになった場合（シミュレーションが扱うのは
# こちら）より倒れる本数が多く、バックテストで本数を多めに予測していた（予測3.46本／
# 実際2.67本）。そこで番号を狙った投擲のガシャ108件（初手除く、実際は2本が74%）を
# 密集度バケット別に数え、以前の分布を各バケット10件分の重みとして混ぜた。古い60%で推定→
# 新しい40%で評価したところ、予測平均3.36本→2.86本（実際2.64本）、本数の対数損失
# 1.124→1.034に改善。65ペア以上（初期配置に近い盤面）は実データが無いため以前の分布のまま
_GASHA_COUNT_WEIGHTS_BY_DENSITY = [
    (10, {2: 27.1, 3: 10.17, 4: 0.49, 6: 0.24}),   # 実データ28件
    (25, {2: 40.15, 3: 10.45, 4: 2.7, 5: 2.85, 6: 0.43, 9: 0.21, 10: 1.21}),   # 実データ48件
    (45, {2: 23.47, 3: 3.02, 4: 3.12, 5: 1.84, 6: 2.12, 7: 0.82, 8: 0.1, 9: 0.41, 10: 0.1}),   # 実データ25件
    (65, {2: 4.67, 3: 2.25, 4: 0.69, 5: 1.39, 6: 3.67, 7: 1.69, 8: 0.83, 9: 1.11, 10: 0.42, 11: 0.28}),   # 実データ7件
    (None, {2: 6, 3: 3, 4: 1, 5: 7, 6: 4, 7: 4, 8: 2, 9: 8, 10: 12, 11: 9, 12: 6}),   # 実データ0件（以前のまま）
]
# 各バケットの重みの合計も、呼ばれるたび計算し直さず1回だけ計算しておく
_GASHA_COUNT_TOTAL_WEIGHT_BY_DENSITY = [sum(w.values()) for _, w in _GASHA_COUNT_WEIGHTS_BY_DENSITY]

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

# 巻き込み候補とみなす狙った的からの距離。2026-12-23に0.5m→1.0mへ一度変更した。
# throw_logsシート（kota含む）で、得点あり失敗で倒れた1本が的から0.5m以内にあったのは
# 34%だけ（中央値0.64m、1.0m以内なら69〜71%）で、0.5mでは候補0本と判定された投擲の一部が
# 実際には得点していた。backtest_sim.pyと同じ予測を、古い60%で表を作り新しい40%（326投）で
# 評価したところ、4分類のBrierスキルは0.5mの+0.008に対し0.7〜1.2mで+0.027〜+0.030、
# 対数損失は1.57→1.32（1.0m）に改善。0.7m〜1.2mの差は誤差程度だったため、
# 単発ヒットの捕捉率が7割になる1.0mを採用した。
# 半径を広げると候補が増えてシミュレーションが4〜11%遅くなる（盤面による）ため、
# 同日ユーザーの判断で一旦0.5mに戻したが、12/24に成功率計算をnumpy化して全体が
# 2〜7倍速くなったので、精度の良い1.0mに戻した
_COLLATERAL_RADIUS_M = 1.0

# 盤面の密集度（_board_close_pairs、ガシャで倒れる本数の分布を選ぶ指標）に使う半径。
# _GASHA_COUNT_WEIGHTS_BY_DENSITYのバケットはこの0.5mで数えたペア数から作ったため、
# 巻き込み候補の半径（_COLLATERAL_RADIUS_M）を変えてもこちらは0.5mのまま固定する
_DENSITY_PAIR_RADIUS_M = 0.5

# 半径で区切らず、的からの距離ごとの「倒れやすさ」の実測曲線で全スキットルに重みを付ける方式
# （True）か、_COLLATERAL_RADIUS_M以内だけを候補にして1/(dist+0.1)で重みを付ける方式（False）か。
# 曲線はthrow_logsシートの得点あり失敗・ガシャ（初手以外、kota含む）で、各スキットルが
# 倒れたかどうかを的からの距離に対して a*exp(-d/λ)+floor で最尤推定したもの
# （0.3mで0.26、0.5mで0.16、1.0mで0.07、それ以遠も0.045程度で横ばい）
_COLLATERAL_USE_DECAY = False
_COLLATERAL_DECAY_A = 0.558
_COLLATERAL_DECAY_LAMBDA_M = 0.309
_COLLATERAL_DECAY_FLOOR = 0.045
# 曲線方式でのガシャ時の的自身の重み（ガシャで的自身も倒れる割合の実測69%を再現する値）
_TARGET_SELF_FALL_WEIGHT_DECAY = 0.7

def _collateral_fall_weight(dist):
    return _COLLATERAL_DECAY_A * math.exp(-dist / _COLLATERAL_DECAY_LAMBDA_M) + _COLLATERAL_DECAY_FLOOR

def _near_candidate_count(target_num, coords_dict):
    """ガシャになる確率（_gasha_prob_for_candidate_count）の区分に使う、的から
    _COLLATERAL_RADIUS_M以内にある他のスキットルの本数。どちらの方式でもこの本数で区分する"""
    t = coords_dict.get(target_num)
    if t is None:
        return 0
    return sum(1 for n, c in coords_dict.items()
               if n != target_num and c is not None and math.hypot(c[0] - t[0], c[1] - t[1]) <= _COLLATERAL_RADIUS_M)

def _collateral_candidates(target_num, coords_dict):
    """巻き込まれうる候補番号と、それぞれの巻き込まれやすさの重みを返す
    （resolve_partial_hitとEV計算側の_expected_partial_hit_valueの両方から使う
    共通ロジック）。_COLLATERAL_USE_DECAYで方式が変わる"""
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
        if _COLLATERAL_USE_DECAY:
            candidates.append(n)
            direction_mult = 1.0 - _COLLATERAL_DIRECTION_FACTOR * (dx / dist if dist > 0 else 0)
            weights.append(_collateral_fall_weight(dist) * direction_mult)
        elif dist <= _COLLATERAL_RADIUS_M:
            candidates.append(n)
            # 近いほど重みが大きい。実データ上、狙った的より左側にある
            # 候補の方が右側にある候補より巻き込まれやすい傾向があった
            # ため、角度成分(dx/dist、右向きで+1・左向きで-1)による補正を
            # 加える（前後方向は実データ上ほぼ差が無かったため中立のまま）
            direction_mult = 1.0 - _COLLATERAL_DIRECTION_FACTOR * (dx / dist if dist > 0 else 0)
            weights.append((1.0 / (dist + 0.1)) * direction_mult)
    return candidates, weights

def _board_close_pairs(coords_dict):
    """盤面全体（狙った的に関係なく）で、_DENSITY_PAIR_RADIUS_M以内にある
    スキットルの組の数。ガシャで何本倒れるかの実測分布（_GASHA_COUNT_WEIGHTS_BY_DENSITY）
    を選ぶのに使う密集度の指標。throw_logsの実データで、倒れた本数に
    依存しない（投げる前の盤面だけで決まる）指標として検証済み
    （close_pairsとガシャの倒れた本数のPearson相関 r=0.598、n=367）"""
    nums = list(coords_dict.keys())
    count = 0
    for i in range(len(nums)):
        ci = coords_dict[nums[i]]
        for j in range(i + 1, len(nums)):
            cj = coords_dict[nums[j]]
            if math.hypot(ci[0] - cj[0], ci[1] - cj[1]) <= _DENSITY_PAIR_RADIUS_M:
                count += 1
    return count

def _gasha_count_weights_for(coords_dict):
    """盤面全体の密集度に応じた、ガシャの倒れた本数の重み（weights, total_weight）を返す"""
    close_pairs = _board_close_pairs(coords_dict)
    for (upper, weights), total in zip(_GASHA_COUNT_WEIGHTS_BY_DENSITY, _GASHA_COUNT_TOTAL_WEIGHT_BY_DENSITY):
        if upper is None or close_pairs < upper:
            return weights, total
    return _GASHA_COUNT_WEIGHTS_BY_DENSITY[-1][1], _GASHA_COUNT_TOTAL_WEIGHT_BY_DENSITY[-1]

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
    番号を重み付き平均、ガシャの期待値は盤面の密集度別の本数分布
    （_gasha_count_weights_for）の本数を重み付き平均
    （_weighted_sample_without_replacementと同じく候補数で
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
    gasha_weights_dict, gasha_total_weight = _gasha_count_weights_for(coords_dict)
    gasha_value = sum(min(k, max_k) * w for k, w in gasha_weights_dict.items()) / gasha_total_weight
    gasha_prob = _gasha_prob_for_candidate_count(_near_candidate_count(target_num, coords_dict))
    return gasha_prob * gasha_value + (1 - gasha_prob) * single_hit_value

def resolve_partial_hit(target_num, coords_dict, move_fn):
    """「得点あり失敗」の分岐（_other_rate_forで決まる確率）の中身を解決する。別の1本だけに
    当たるか、複数本まとめて倒れる「ガシャ」（倒した本数が得点）になる
    かは、0.5m以内の候補数が多いほど起きやすいという実データの傾向に
    合わせて段階的に確率を変える。倒れたスキットルはmove_fnで移動させる。
    ガシャで実際に何本倒れるかは、盤面全体の密集度
    （_gasha_count_weights_for、throw_logsの実データで密集度と倒れた
    本数の相関r=0.598を確認済み）に応じた本数分布から選ぶ。
    ガシャ（2本以上倒れる方）は的自身も一緒に倒れることがある（的だけ
    1本倒れるケースは既に「成功」側で扱っているため、ここで的を混ぜて
    良いのは2本以上倒れるガシャの時だけ。単発の「得点あり失敗」側は
    的自身が倒れたら「成功」と区別できなくなるため、的を含めない）。
    戻り値は加算すべき得点（候補が無ければ0）"""
    candidates, weights = _collateral_candidates(target_num, coords_dict)
    if not candidates:
        return 0

    gasha_prob = _gasha_prob_for_candidate_count(_near_candidate_count(target_num, coords_dict))
    if random.random() < gasha_prob:
        gasha_weights_dict, _ = _gasha_count_weights_for(coords_dict)
        count = random.choices(
            list(gasha_weights_dict.keys()),
            weights=list(gasha_weights_dict.values()), k=1
        )[0]
        gasha_candidates = candidates + [target_num]
        gasha_weights = weights + [_TARGET_SELF_FALL_WEIGHT_DECAY if _COLLATERAL_USE_DECAY else _TARGET_SELF_FALL_WEIGHT]
        fallen = _weighted_sample_without_replacement(gasha_candidates, gasha_weights, count)
        for n in fallen:
            move_fn(coords_dict, n, n == target_num)
        return len(fallen)
    else:
        hit = random.choices(candidates, weights=weights, k=1)[0]
        move_fn(coords_dict, hit, False)   # hitはtarget_numを含まないcandidates由来なので常に巻き込み側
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
# データ件数による信頼度の調整値（大きいほどベース値を重視）。個人データの重みはn/(n+K)。
# 2026-12-23に4→50へ変更。backtest_sim.py（814投、その投擲より前の過去データだけで予測）で
# 成功率の予測を比べたところ、K=4では障害物パターンが一致した数件のデータに強く引っ張られて
# 成功率予測のBrierスキルが-0.032（個人データを混ぜない方がまし）だったのに対し、K=50で+0.022、
# K=100で+0.026に改善した。プレイヤー間の成功率には実際に差がある（カイ二乗検定p=0.012）ため、
# 個人差をより残せるK=50を採用（同じ状況でのプレイヤー間の差の平均：K=4で0.39、K=50で0.18）。
# なお上の_GASHA_PROB_*のブレンドに使ったK=4は当時の計算の記録で、この値とは独立
K = 50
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

def _rate_arrays(df, dir_count=None):
    """get_success_rateの計算に使う列を、pandasを通さずに扱えるnumpy配列にまとめる。
    pandasのSeries演算は1回ごとのオーバーヘッドが大きく、シミュレーション中に
    何万回も呼ばれるget_success_rateの時間の大半がそれだった（プロファイルで判明）。
    計算内容は従来のpandas版と同一（欠損値の扱いも、比較はFalse・合計は0扱いで同じ）"""
    if len(df) == 0:
        return {"dist": np.zeros(0), "succ": np.zeros(0, dtype=bool),
                "dirs": np.zeros((0, len(DIRS))), "dir_count": np.zeros(0)}
    dirs = np.column_stack([pd.to_numeric(df[d], errors="coerce").to_numpy(dtype=float) for d in DIRS])
    if dir_count is None:
        dc = np.nansum(dirs, axis=1)
    else:
        dc = pd.to_numeric(pd.Series(dir_count), errors="coerce").to_numpy(dtype=float)
    return {
        "dist": pd.to_numeric(df["dist"], errors="coerce").to_numpy(dtype=float),
        "succ": pd.to_numeric(df["is_success"], errors="coerce").to_numpy(dtype=float) == 1,
        "dirs": dirs,
        "dir_count": dc,
    }

def _obstacle_near_mask_np(dirs, obstacle_flags):
    """_obstacle_near_maskのnumpy版（判定内容は同一）"""
    n = len(DIRS)
    flagged_idx = [i for i, d in enumerate(DIRS) if obstacle_flags.get(d, 0)]
    allowed_idx = set()
    for i in flagged_idx:
        allowed_idx.update({(i - 1) % n, i, (i + 1) % n})
    mask = np.ones(dirs.shape[0], dtype=bool)
    for i in flagged_idx:
        mask &= (dirs[:, (i - 1) % n] == 1) | (dirs[:, i] == 1) | (dirs[:, (i + 1) % n] == 1)
    for i in range(n):
        if i not in allowed_idx:
            mask &= (dirs[:, i] == 0)
    return mask

def _success_rate_from_arrays(dist, obstacle_flags, arr, close_count=0, near_count=0, personalize=True):
    """get_success_rateの本体（_rate_arraysで作った配列を使う）。ロジックの説明は
    get_success_rateのdocstringを参照"""
    close_penalty = _CLOSE_PENALTY_BY_COUNT.get(close_count, _CLOSE_PENALTY_CAP)
    near_penalty = _CLOSE_PENALTY_BY_COUNT.get(near_count, _CLOSE_PENALTY_CAP) * _NEAR_PENALTY_FACTOR
    base = max(0.05, BASE_RATE.get(round(dist * 2) / 2, 0.5) - close_penalty - near_penalty)

    if not personalize:
        return base

    succ = arr["succ"]
    same_close_count = arr["dir_count"] == close_count
    n_cc = int(same_close_count.sum())
    if n_cc > 0:
        actual_cc_rate = succ[same_close_count].mean()
        weight_cc = n_cc / (n_cc + K)
        base = base * (1 - weight_cc) + actual_cc_rate * weight_cc

    dist_arr = arr["dist"]
    dirs = arr["dirs"]
    dist_exact = dist_arr == dist
    diff = np.abs(dist_arr - dist)
    dist_05 = diff <= 0.5
    dist_10 = diff <= 1.0
    flags = np.array([obstacle_flags.get(d, 0) for d in DIRS], dtype=float)
    obstacle_exact = np.all(dirs == flags, axis=1)
    obstacle_near = _obstacle_near_mask_np(dirs, obstacle_flags)

    stages = [
        dist_exact & obstacle_exact,
        dist_exact & obstacle_near,
        dist_05 & obstacle_exact,
        dist_10 & obstacle_exact,
        dist_exact,
    ]

    for i, stage_mask in enumerate(stages):
        n = int(stage_mask.sum())
        if n > 0:
            actual_rate = succ[stage_mask].mean()
            if i == len(stages) - 1:   # 障害物パターンを問わない最後の段階だけ、実データにも密集度ペナルティを適用する
                actual_rate = max(0.05, actual_rate - close_penalty - near_penalty)
            weight = n / (n + K)
            return float(base * (1 - weight) + actual_rate * weight)

    return float(base)

def get_success_rate(dist, obstacle_flags, df, close_count=0, near_count=0, personalize=True, dir_count=None):
    """ベース値（距離別）に過去データの実測値を重み付けして混ぜる。
    一致するデータが見つかるまで、以下の順でマッチング条件を緩める：
    1. 距離完全一致 ＋ 障害物パターン完全一致
    2. 距離完全一致 ＋ 障害物は隣接方位も許容
    3. 距離±0.5m ＋ 障害物パターン完全一致
    4. 距離±1.0m ＋ 障害物パターン完全一致
    5. 距離完全一致（障害物パターンは問わない）＝ 距離が成功率への影響が
       一番大きいため、障害物条件を諦めてでも距離の一致を優先する。
       ただしこの段階だけは障害物配置を見ずに混ぜた実データなので、密集度
       ペナルティ（close_penalty/near_penalty）をこの実データ自体にも適用する
       （そうしないと、密集していない場面の実データが多いと密集ペナルティが
       ほぼ消えてしまう）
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
    if not personalize:
        return _success_rate_from_arrays(dist, obstacle_flags, None, close_count, near_count, personalize=False)
    return _success_rate_from_arrays(dist, obstacle_flags, _rate_arrays(df, dir_count), close_count, near_count)

def get_candidate_rates(target_num, coords_dict, df):
    """画面2のTOP3表示用に、target_numを狙った場合の的中率（ちょうど
    その的だけ倒れる確率）と、得点が入る確率（的中に加えて得点あり失敗・
    ガシャも含む、完全ミスにならない確率）を、シミュレーションを回さず
    現在の盤面1回分の幾何情報だけから計算する。勝利確率（run_simulationの
    試合全体の推定）とは別の軽量な補助値。
    rateとother_rate（_other_rate_forの戻り値、P(other|not success)）は
    別の過去データ条件（距離+障害物パターン／障害物方位数）から独立に
    推定しているが、other_rateが「成功しなかった場合に限った」条件付き
    確率なので、1-(1-rate)*(1-other_rate)という組み合わせ方をすれば
    rate・other_rateがそれぞれどんな値でも結果は数学的に必ず0〜1に
    収まる（＝的中率と得点確率の足し算が1.0を超えてキャップに複数の
    候補が張り付き区別できなくなる、という以前の問題が構造的に起きない）"""
    obs, close_count, near_count, has_rear = get_obstacle_info(target_num, coords_dict)
    d = round(coords_dict[target_num][1] / 0.5) * 0.5
    d = max(3.0, min(10.0, d))
    rate = get_success_rate(d, obs, df, close_count, near_count)
    other_rate = _other_rate_for(sum(obs.values()), has_rear)
    return rate, rate + (1 - rate) * other_rate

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


def _simulate_candidate_chunk(target_num, my_score, my_miss, opponents, skittle_coords, df, n_sim_chunk):
    """target_numを狙い続けた場合の勝率を、n_sim_chunk回の独立したモンテカルロ
    試行で推定する（run_simulationの計算の核）。
    候補・試行をプロセスプールに分散しやすいよう、1候補・1チャンク（n_simの
    一部）だけを完全に自己完結した形で計算するトップレベル関数にしている
    （multiprocessingでワーカーに渡すにはpickle可能なトップレベル関数で
    ある必要があるため）。ロジック自体は以前run_simulation内にあった
    ものと同一で、対象を1候補だけに絞っただけ。戻り値は勝った試行数（int）"""
    base_active = {n: c for n, c in skittle_coords.items() if c is not None}
    if not base_active or n_sim_chunk <= 0:
        return 0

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
    # クリアせず、このチャンク全体で使い回す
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
    # 判明した。このチャンク全体で1回だけ計算して使い回す
    _df_dir_count = df[DIRS].sum(axis=1)
    # get_success_rateが使う列をnumpy配列にしたもの。これもチャンク全体で1回だけ作る
    _rate_arr = _rate_arrays(df, _df_dir_count)

    def get_rate_for(num, coords_dict, personalize=True):
        """現在の配置に基づいてnum番の成功率を計算（キャッシュ付き）。
        personalize=Falseなら過去データとブレンドせず素の値を返す"""
        if num not in geom_cache:
            geom_cache[num] = get_obstacle_info(num, coords_dict)
        obs, close_count, near_count, _has_rear = geom_cache[num]
        if num not in rate_key_cache:
            d = round(coords_dict[num][1] / 0.5) * 0.5
            d = max(3.0, min(10.0, d))
            rate_key_cache[num] = (d, tuple(sorted(obs.items())))
        d, obs_tuple = rate_key_cache[num]
        key = (d, obs_tuple, close_count, near_count, personalize)
        if key not in rate_memo:
            rate_memo[key] = _success_rate_from_arrays(d, obs, _rate_arr, close_count, near_count, personalize=personalize)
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
        """_other_rate_forに渡す「障害物フラグが立っている方位の数」と
        「奥方位の離れたスキットルの有無(has_rear)」のタプルを返す
        キャッシュ付きラッパー。EV計算のループで同じ候補numのother_rateを
        何度も参照する（_greedy_value・pick_targetどちらからも）ため、
        geom_cache同様に盤面が動くまで使い回す"""
        if num not in flag_count_cache:
            if num not in geom_cache:
                geom_cache[num] = get_obstacle_info(num, coords_dict)
            flags, _close_count, _near_count, has_rear = geom_cache[num]
            flag_count_cache[num] = (sum(flags.values()), has_rear)
        return flag_count_cache[num]

    def move_skittle(coords_dict, num, is_target=False):
        """num番のスキットルを倒れた位置に移動。is_target=Trueなら狙った的
        自身が倒れたケース（投げた距離ごとの実測ヒストグラムを使う）、
        Falseなら巻き込まれて倒れたケース（全体の実測ヒストグラムを使う）"""
        if coords_dict.get(num) is None:
            return
        x, y = coords_dict[num]
        dx, dy = get_fall_offset(throw_dist=y if is_target else None)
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
            other_rate = _other_rate_for(*get_flag_count_for(n, coords_dict))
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
            # other_rateは_other_rate_forの戻り値＝P(other|not success)なので、
            # 「成功」か「成功しなかった上でさらにother_rateで得点」かの
            # 2段階として展開する（根拠はget_candidate_ratesのdocstring参照）
            other_contribution = (1 - rate) * other_rate
            miss_rate = (1 - rate) * (1 - other_rate)
            ev = rate * value_success + other_contribution * value_partial + miss_rate * value_miss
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
        # （試行ループ）側で既に作って使い回している場合はそれをそのまま使い、
        # 再計算しない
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
            other_rate = _other_rate_for(*get_flag_count_for(n, coords_dict))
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
            other_contribution = (1 - rate) * other_rate
            miss_rate = (1 - rate) * (1 - other_rate)
            ev = rate * value_success + other_contribution * value_partial + miss_rate * value_miss
            if ev > best_ev:
                best_ev = ev
                best_n = n
                best_rate = rate
        return best_n, best_rate

    # 盤面の初期状態（まだ1本も倒れていない状態）でのgeom_cache/rate_key_cache
    # は、どの試行で使っても共通（coords_dictが同じなため）。試行ループの中で
    # 毎回空にしてから同じ計算をn_sim_chunk回やり直していた（get_obstacle_info
    # がプロファイルで全体の2割近くを占めていた）ので、ここで1回だけ計算し、
    # 各試行の開始時はこの「素の状態」を複製するだけにする（的を倒して盤面が
    # 動いたら、move_skittle側で通常通り空にする）
    for _n in base_active:
        get_rate_for(_n, skittle_coords)
        get_partial_hit_value(_n, skittle_coords)
        get_flag_count_for(_n, skittle_coords)
    _pristine_geom_cache = dict(geom_cache)
    _pristine_rate_key_cache = dict(rate_key_cache)
    _pristine_partial_hit_cache = dict(partial_hit_cache)
    _pristine_flag_count_cache = dict(flag_count_cache)

    # 盤上にある的の番号集合（active_now）は、的が倒れても盤から消えずに
    # 移動するだけ（move_skittle参照）なので、このチャンク全体を通して
    # base_active.keys()と常に同じ集合になる。1回だけ作って使い回す
    # （active_tupleもソートし直さず併せて使い回す）
    active_now = list(base_active.keys())
    active_tuple = tuple(sorted(active_now))

    win_count = 0

    for _ in range(n_sim_chunk):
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
        my_other_rate = _other_rate_for(*get_flag_count_for(target_num, sim_coords))
        result = random.random()
        if result < my_rate:
            ms += target_num
            mm = 0
            move_skittle(sim_coords, target_num, is_target=True)
            if ms == 50:
                win_count += 1
                continue
            elif ms > 50:
                ms = 25
        elif result < my_rate + (1 - my_rate) * my_other_rate:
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
                other_rate2 = _other_rate_for(*get_flag_count_for(best, sim_coords))

                r2 = random.random()
                if r2 < rate2:
                    ms += best
                    mm = 0
                    move_skittle(sim_coords, best, is_target=True)
                    if ms == 50:
                        win_count += 1
                        break
                    elif ms > 50:
                        ms = 25
                elif r2 < rate2 + (1 - rate2) * other_rate2:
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
                other_rate3 = _other_rate_for(*get_flag_count_for(opp_target, sim_coords))

                r3 = random.random()
                if r3 < opp_rate:
                    opp["score"] += opp_target
                    opp["miss"] = 0
                    move_skittle(sim_coords, opp_target, is_target=True)
                    if opp["score"] == 50:
                        break
                    elif opp["score"] > 50:
                        opp["score"] = 25
                elif r3 < opp_rate + (1 - opp_rate) * other_rate3:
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

    return win_count


# 並列化に使うワーカー数。的候補は最大12個（モルックのスキットル本数）しか
# ないので、無駄にプロセスを増やさないよう上限を設ける。CPUが1個しか無い
# （os.cpu_count()がNone/1を返す）環境、またはプロセスプール自体が作れない
# 環境（サンドボックス等）では並列化を使わず、常に動く直列計算にフォール
# バックする
def _effective_cpu_count():
    """このプロセスが実際に使えるCPU数。クラウド（Streamlit Community Cloud等の
    コンテナ）では、os.cpu_count()がホスト全体のCPU数を返す一方で、コンテナには
    それより少ないCPU時間しか割り当てられていないことがある。その場合に割り当て
    以上のプロセスを立ち上げても速くならず、プロセスの起動やデータの受け渡しの
    分だけCPUを余計に使う（CPU使用量の制限にかかりやすくなる）ため、
    CPUアフィニティとcgroupのCPUクォータも見て一番小さい値を使う"""
    counts = [os.cpu_count() or 1]
    try:
        counts.append(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    try:   # cgroup v2: "max 100000" または "200000 100000"
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()[:2]
        if quota != "max" and int(period) > 0:
            counts.append(max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        try:   # cgroup v1
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:
                quota = int(f.read())
            with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
                period = int(f.read())
            if quota > 0 and period > 0:
                counts.append(max(1, quota // period))
        except (OSError, ValueError):
            pass
    return min(counts)

_MAX_WORKERS = min(_effective_cpu_count(), 8)
if mp.current_process().name == "MainProcess":   # 作業プロセス側では表示しない
    print(f"[sim_engine] workers={_MAX_WORKERS} (os.cpu_count={os.cpu_count()})", file=sys.stderr)
_executor = None
_executor_broken = False
# _executorが"spawn"コンテキストで作られている（＝_suppress_main_reexec()で
# 保護しながらsubmitする必要がある）かどうか。forkのときはFalseのまま
_executor_needs_main_guard = False


@contextmanager
def _suppress_main_reexec():
    """"spawn"方式で子プロセスを作る・増やす（ProcessPoolExecutorはsubmit時に
    遅延して子プロセスを起動する）間だけ、sys.modules["__main__"]の
    __file__/__spec__を外す。
    理由：Streamlitはユーザースクリプト(app.py)を実行する際、
    sys.modules["__main__"]をapp.py自身を指す偽のモジュールに差し替える
    （streamlit/runtime/scriptrunner/script_runner.pyで実装・コメントあり）。
    "spawn"方式の子プロセスは起動時にこの__main__を再現しようとし、
    __file__が付いているとapp.py全体を子プロセス側で丸ごと再実行してしまい、
    st.set_page_config()やDB接続・gspread認証などの副作用が子プロセスの数だけ
    重複して走る（実機のWindows環境で、ガード無しのテストスクリプトが子
    プロセスの中で自分自身を再実行してしまう現象を確認済み）。
    __file__/__spec__を外すと、multiprocessing.spawn側はpreparation_dataに
    main_path/main_mod_nameを含めなくなり、子プロセスは最初からの再実行を
    しない（ワーカー関数自体はこのsim_engine.py側の通常のモジュールとして
    importされるので、それだけで動く）。処理が終わったら必ず元に戻す"""
    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        yield
        return
    had_file = hasattr(main_mod, "__file__")
    saved_file = getattr(main_mod, "__file__", None)
    saved_spec = getattr(main_mod, "__spec__", None)
    try:
        if had_file:
            del main_mod.__file__
        main_mod.__spec__ = None
        yield
    finally:
        if had_file:
            main_mod.__file__ = saved_file
        main_mod.__spec__ = saved_spec


def _get_executor():
    global _executor, _executor_broken, _executor_needs_main_guard
    if _MAX_WORKERS <= 1 or _executor_broken:
        return None
    if _executor is None:
        try:
            # "fork"方式はメモリをそのまま複製するだけで子プロセスがapp.pyを
            # 再実行することはないので、使える環境（Linux/mac）ではこちらを
            # 優先する。forkが使えない環境（Windows等）ではget_context自体が
            # 失敗するので、下のexceptで"spawn"にフォールバックする
            ctx = mp.get_context("fork")
            _executor = ProcessPoolExecutor(max_workers=_MAX_WORKERS, mp_context=ctx)
            _executor_needs_main_guard = False
        except ValueError:
            # forkが無い環境（Windows等）。_suppress_main_reexec()で保護
            # しながら"spawn"を使えば並列化できる（検証済み）
            try:
                with _suppress_main_reexec():
                    ctx = mp.get_context("spawn")
                    _executor = ProcessPoolExecutor(max_workers=_MAX_WORKERS, mp_context=ctx)
                _executor_needs_main_guard = True
            except Exception:
                _executor_broken = True
                return None
        except Exception:
            # プロセスプール自体を作れない実行環境（一部のサンドボックス/
            # PaaS等）だと判断し、以降は毎回作り直しを試さず直列にする
            _executor_broken = True
            return None
    return _executor

def _run_serial(candidates, my_score, my_miss, opponents, skittle_coords, df, n_sim):
    """直列フォールバック：候補ごとにn_sim回ずつ、プロセスを分けずに計算する。
    _simulate_candidate_chunkを並列化なしで直接呼ぶだけで、元のrun_simulation
    と完全に同じ計算ロジックになる"""
    results = {}
    for target_num in candidates:
        win_count = _simulate_candidate_chunk(target_num, my_score, my_miss, opponents, skittle_coords, df, n_sim)
        results[target_num] = win_count / n_sim
    return results

def run_simulation(
    my_score, my_miss, opponents,
    skittle_coords, df,
    n_sim=800
):
    base_active = {n: c for n, c in skittle_coords.items() if c is not None}
    if not base_active:
        return {}

    # 安全な（当てても50点を超えない）的が1本でもあれば、バースト確定の的は
    # そもそも推薦候補にしない（_non_bust_candidatesの説明の通り、実際の
    # 試合でわざわざ狙う選手はいないため）。全部バーストする状況だけは
    # 選択の余地がないので、全部を候補に残す
    candidates = _non_bust_candidates(my_score, base_active.keys())

    executor = _get_executor()
    if executor is None:
        return _run_serial(candidates, my_score, my_miss, opponents, skittle_coords, df, n_sim)

    # 候補ごとにn_simをチャンクに分割し、全チャンクをまとめてプロセスプールに
    # 投げる（的候補が少なくても1候補のn_sim自体を分割することで、コアを
    # 余らせないようにする）。各チャンクは完全に独立したモンテカルロ試行
    # なので、結果を足し合わせるだけで良い（＝的ごとのwin_countの合計は、
    # 同じ乱数列でなくても統計的に単一プロセスでn_sim回まとめて計算した
    # 場合と同じ分布になる）。
    # 1候補あたりのチャンク数は「ワーカー数 ÷ 候補数」を基準にする（候補数が
    # ワーカー数より多い序盤は1候補1チャンクに留め、無駄なタスク数を増やさない）。
    # "spawn"（Windows）ではタスクごとにdf等の引数をpickleし直すコストがあり、
    # 候補数が多いとき（的候補ほぼ全部が安全になる序盤）旧来の「候補ごとに
    # 必ずワーカー数ぶん分割」だと、候補数×ワーカー数個のタスクが発生して
    # このpickleコストが計算そのものより重くなり、直列より遅くなっていた
    # （実測で確認）。forkではこのコストはほぼ無い（メモリ共有）が、分割を
    # 減らしても合計ワーカー稼働量は変わらないので損はない
    chunks_per_candidate = max(1, min(_MAX_WORKERS, n_sim) // max(1, len(candidates)))
    tasks = []  # (target_num, chunk_size)
    for target_num in candidates:
        num_chunks = min(chunks_per_candidate, n_sim)
        if num_chunks <= 0:
            continue
        base, rem = divmod(n_sim, num_chunks)
        for i in range(num_chunks):
            chunk = base + (1 if i < rem else 0)
            if chunk > 0:
                tasks.append((target_num, chunk))

    win_counts = {target_num: 0 for target_num in candidates}
    try:
        # "spawn"のプールは子プロセスをここ（submit）で遅延して起動するため、
        # プール生成時だけでなくここでも_suppress_main_reexec()で保護する
        # （ワーカーがクラッシュして後から補充されるときもここを通る）
        if _executor_needs_main_guard:
            with _suppress_main_reexec():
                futures = {
                    executor.submit(_simulate_candidate_chunk, target_num, my_score, my_miss, opponents, skittle_coords, df, chunk): target_num
                    for target_num, chunk in tasks
                }
        else:
            futures = {
                executor.submit(_simulate_candidate_chunk, target_num, my_score, my_miss, opponents, skittle_coords, df, chunk): target_num
                for target_num, chunk in tasks
            }
        for future in as_completed(futures):
            target_num = futures[future]
            win_counts[target_num] += future.result()
    except Exception:
        # プロセスプールが壊れた（子プロセスのクラッシュ等）場合は、この
        # プールを捨てて次回以降も直列にフォールバックし、今回の結果は
        # 直列計算でやり直す（部分的に終わっていたタスクの結果は使わず
        # 捨てる＝二重加算の心配はない）
        global _executor
        try:
            executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        _executor = None
        return _run_serial(candidates, my_score, my_miss, opponents, skittle_coords, df, n_sim)

    return {target_num: win_counts[target_num] / n_sim for target_num in candidates}
