"""
スキットルが当たったときにどれくらい飛ぶ（移動する）かを、実際のthrow_logs（Google
Sheetsの投擲ログ）から統計的に推定する。sim_engine.pyの_COLLATERAL_RADIUS_M（巻き込み
半径、現在0.5mの仮置き）・_FALLEN_MOVE_THRESHOLD_M（「動いた」とみなす閾値、現在0.3mの
仮置き）・_COLLATERAL_DIRECTION_FACTORの検証・改善のための基礎データ作り。

データ源: throw_logsシートの「スキットル配置」（投げる前）と「スキットル配置（投擲後）」
（カメラが検知した投げた後の配置）。この2つを番号ごとに比較して移動距離を求める。

ノイズ処理: 完全ミス（何にも当たっていないはず）の行でも稀に数メートル規模の「移動」が
記録されている。これは物理的な飛距離ではなく、カメラが番号を取り違えた（同じ物理
スキットルに別の番号が付き直った）ことによる見かけ上のジャンプだと考えられる
（2026-12-21、ユーザーとの相談の上、_NOISE_CUTOFF_M を超える移動は統計から除外する
方針にした）。
"""
import json
import math
import statistics
from collections import defaultdict

import gspread
import toml
from google.oauth2.service_account import Credentials

_NOISE_CUTOFF_M = 2.0   # これを超える「移動」はカメラの番号取り違えとみなして除外する


def _load_throw_logs():
    secrets = toml.load(".streamlit/secrets.toml")
    creds = Credentials.from_service_account_info(
        dict(secrets["gcp_service_account"]),
        scopes=["https://www.googleapis.com/auth/spreadsheets"],
    )
    client = gspread.authorize(creds)
    sh = client.open_by_key(secrets["gsheets"]["sheet_id"])
    return sh.worksheet("throw_logs").get_all_records()


def _parse_coords(v):
    if not v:
        return None
    try:
        d = json.loads(v)
    except Exception:
        return None
    if not isinstance(d, dict) or not d:
        return None
    return {int(k): tuple(xy) for k, xy in d.items()}


def _dist(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


def percentiles(values, ps=(10, 25, 50, 75, 90, 95, 99)):
    if not values:
        return {}
    s = sorted(values)
    n = len(s)
    return {p: s[min(int(p * n / 100), n - 1)] for p in ps}


def summarize(label, values):
    if not values:
        print(f"{label}: n=0")
        return
    pct = percentiles(values)
    print(f"{label}: n={len(values)}  mean={statistics.mean(values):.3f}  "
          f"median={pct[50]:.3f}  p25={pct[25]:.3f}  p75={pct[75]:.3f}  "
          f"p90={pct[90]:.3f}  p95={pct[95]:.3f}  max={max(values):.3f}")


def main():
    rows = _load_throw_logs()

    target_moves = []          # 狙った的自身の移動距離（結果別に分ける）
    target_moves_by_result = defaultdict(list)
    target_moves_by_throw_dist = defaultdict(list)   # 投げた距離（スキットルのy座標）別。成功・ガシャのみ
    collateral_by_bucket = defaultdict(lambda: [0, 0])   # 距離バケット -> [moved, not_moved]
    collateral_move_dist = []  # 巻き込まれて動いた場合の、その移動距離そのもの
    excluded_as_noise = 0
    total_pairs = 0

    bucket_edges = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 99.0]

    def bucket_of(d):
        for i in range(len(bucket_edges) - 1):
            if bucket_edges[i] <= d < bucket_edges[i + 1]:
                return f"{bucket_edges[i]:.2f}-{bucket_edges[i+1]:.2f}"
        return "3.00+"

    for r in rows:
        before = _parse_coords(r.get("スキットル配置"))
        after = _parse_coords(r.get("スキットル配置（投擲後）"))
        if not before or not after:
            continue
        result = r.get("投擲結果")
        target_raw = r.get("実際に選んだスキットル番号")
        target_num = target_raw if isinstance(target_raw, int) else None

        common = set(before) & set(after)
        for n in common:
            total_pairs += 1
            d = _dist(before[n], after[n])
            if d > _NOISE_CUTOFF_M:
                excluded_as_noise += 1
                continue
            if target_num is not None and n == target_num:
                target_moves.append(d)
                target_moves_by_result[result].append(d)
                if result in ("成功", "ガシャ（複数本倒れた）"):
                    # sim_engine.pyのget_candidate_ratesと同じ考え方：yが投げる方向の距離
                    throw_dist = round(before[target_num][1] / 0.5) * 0.5
                    target_moves_by_throw_dist[throw_dist].append(d)
            elif target_num is not None and target_num in before:
                dist_from_target = _dist(before[n], before[target_num])
                b = bucket_of(dist_from_target)
                moved = d > 0.0  # 完全一致=0.0のみ「動いていない」扱い（粒度はカメラの0.1m格子）
                collateral_by_bucket[b][0 if moved else 1] += 1
                if moved:
                    collateral_move_dist.append(d)

    print(f"ノイズ（{_NOISE_CUTOFF_M}m超）として除外した移動: {excluded_as_noise} / {total_pairs} "
          f"({excluded_as_noise/total_pairs:.1%})")
    print()
    print("=== 狙った的自身の移動距離（結果別） ===")
    for result in ["成功", "得点あり失敗", "ガシャ（複数本倒れた）", "完全ミス"]:
        summarize(result, target_moves_by_result.get(result, []))
    print()
    summarize("的自身・全結果合計", target_moves)
    print()

    print("=== 狙った的自身の移動距離（投げた距離別、成功・ガシャのみ） ===")
    for throw_dist in sorted(target_moves_by_throw_dist):
        summarize(f"{throw_dist:.1f}m", target_moves_by_throw_dist[throw_dist])
    print()

    print("=== 巻き込み（非ターゲット）: 的からの距離ごとの「動いた」割合 ===")
    for i in range(len(bucket_edges) - 1):
        b = f"{bucket_edges[i]:.2f}-{bucket_edges[i+1]:.2f}"
        moved, not_moved = collateral_by_bucket.get(b, [0, 0])
        n = moved + not_moved
        if n == 0:
            continue
        print(f"  的から{b}m: 動いた {moved}/{n} ({moved/n:.0%})")
    print()
    summarize("巻き込まれて動いた場合の移動距離", collateral_move_dist)


if __name__ == "__main__":
    main()
