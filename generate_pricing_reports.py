#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from pricing.constants import BASE_DIR, DEFAULT_OUTPUT_DIR, ET


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate detailed and user-friendly pricing reports from pricing JSON.")
    parser.add_argument("--game-date", required=True, help="Game date in YYYY-MM-DD.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=BASE_DIR,
        help="Directory for generated Markdown reports. Defaults to the repository root.",
    )
    return parser.parse_args()


def load_results(game_date: str, output_dir: Path) -> list[dict[str, Any]]:
    json_path = output_dir / f"nba_pricing_{game_date}.json"
    if not json_path.exists():
        raise SystemExit(f"Pricing JSON not found: {json_path}")
    return json.loads(json_path.read_text(encoding="utf-8"))


def fmt_num(value: Any, digits: int = 2) -> str:
    if value is None or value == "":
        return "null"
    return f"{float(value):.{digits}f}"


def fmt_signed(value: Any, digits: int = 2) -> str:
    if value is None or value == "":
        return "null"
    number = float(value)
    return f"{number:+.{digits}f}"


def fmt_spread_label(home_team: str, spread_home: Any) -> str:
    if spread_home is None or spread_home == "":
        return "NO_PRICE"
    number = float(spread_home)
    if number > 0:
        return f"{home_team} -{number:.2f}"
    if number < 0:
        return f"{home_team} +{abs(number):.2f}"
    return "PK"


def fmt_expected_score(row: dict[str, Any]) -> str:
    if row.get("expected_home_points") is None or row.get("expected_away_points") is None:
        return "N/A"
    return (
        f"{row['home_team']} {float(row['expected_home_points']):.2f} - "
        f"{row['away_team']} {float(row['expected_away_points']):.2f}"
    )


def injury_label(value: str | None) -> str:
    if not value:
        return "N/A"
    parsed = datetime.fromisoformat(value)
    return parsed.strftime("%Y-%m-%d %I:%M %p ET")


def sort_key(row: dict[str, Any]) -> tuple[int, str]:
    game_time = (row.get("game_time_et") or "").strip()
    if not game_time:
        return (99_99, "")
    try:
        parsed = datetime.strptime(game_time.replace("ET", "").strip(), "%I:%M %p")
        return (parsed.hour * 60 + parsed.minute, game_time)
    except ValueError:
        return (99_99, game_time)


def warning_list(row: dict[str, Any]) -> list[str]:
    warnings = row.get("warnings") or []
    if isinstance(warnings, list):
        return [str(warning) for warning in warnings if str(warning).strip()]
    return [part.strip() for part in str(warnings).split("|") if part.strip()]


def priced_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row["pricing_status"] == "PRICED"]


def priced_matchup_labels(rows: list[dict[str, Any]]) -> list[str]:
    return [f"{row['away_team']} @ {row['home_team']}" for row in priced_rows(rows)]


def featured_rows(rows: list[dict[str, Any]], limit: int = 2) -> list[dict[str, Any]]:
    confidence_rank = {"high": 2, "medium": 1, "low": 0}

    def rank(row: dict[str, Any]) -> tuple[int, int, float]:
        spread = abs(float(row["fair_spread_home"])) if row.get("fair_spread_home") not in (None, "") else 0.0
        return (
            confidence_rank.get(str(row.get("confidence", "")).lower(), 0),
            -len(warning_list(row)),
            spread,
        )

    return sorted(priced_rows(rows), key=rank, reverse=True)[:limit]


def matchup_list_text(labels: list[str]) -> str:
    if not labels:
        return "无"
    return "、".join(f"`{label}`" for label in labels)


def strongest_spread_drivers(row: dict[str, Any]) -> list[tuple[str, float]]:
    fields = [
        ("spread_team_base", "赛季底盘"),
        ("spread_injury_rotation", "伤病"),
        ("spread_schedule", "赛程"),
        ("spread_matchup", "对位"),
        ("spread_recent_form", "近期状态"),
    ]
    drivers = []
    for field, label in fields:
        value = row.get(field)
        if value is None or value == "":
            continue
        drivers.append((label, float(value)))
    return sorted(drivers, key=lambda item: abs(item[1]), reverse=True)


def strongest_total_drivers(row: dict[str, Any]) -> list[tuple[str, float]]:
    fields = [
        ("total_base_total", "总分底盘"),
        ("total_environment_uplift", "环境抬升"),
        ("total_shot_ft", "出手/罚球结构"),
        ("total_feature_adjustment", "特征层修正"),
        ("total_injury_rotation", "伤病"),
        ("total_schedule", "赛程"),
        ("total_endgame_variance", "收官波动"),
        ("total_base_offset", "条件性 offset"),
        ("total_market_shrinkage", "市场回收"),
    ]
    drivers = []
    for field, label in fields:
        value = row.get(field)
        if value is None or value == "":
            continue
        drivers.append((label, float(value)))
    return sorted(drivers, key=lambda item: abs(item[1]), reverse=True)


def spread_direction_text(row: dict[str, Any]) -> str:
    spread = float(row["fair_spread_home"])
    if spread > 0:
        return f"模型明显更看好 `{row['home_team']}`，主队方向是当前主判断。"
    if spread < 0:
        return f"模型反而更偏向客队 `{row['away_team']}`，虽然比赛在 `{row['home_team']}` 主场。"
    return "模型把这场看得非常接近五五开。"


def total_direction_text(row: dict[str, Any]) -> str:
    total = float(row["fair_total"])
    if total >= 240:
        return "总分属于当天最夸张的高位区间，模型认为这场非常容易打成对攻。"
    if total >= 232:
        return "总分明显偏高，模型认为这场更像高分环境。"
    if total >= 224:
        return "总分在中高位，模型偏向比赛不会太闷。"
    return "总分没有被模型推得很高，说明比赛环境并不算特别开放。"


def confidence_text(row: dict[str, Any]) -> str:
    status = row["pricing_status"]
    confidence = row["confidence"]
    warnings = warning_list(row)
    if not warnings:
        return f"当前状态是 `{status}`，置信度 `{confidence}`，这场没有额外 warning。"
    joined = "；".join(warnings)
    return f"当前状态是 `{status}`，置信度 `{confidence}`。主要提醒是：{joined}。"


def markdown_link(target: Path, *, base_dir: Path) -> str:
    return Path(os.path.relpath(target, start=base_dir)).as_posix()


def build_overview(rows: list[dict[str, Any]], *, output_dir: Path, report_dir: Path) -> str:
    game_date = rows[0]["game_date"]
    csv_link = markdown_link(output_dir / f"nba_pricing_{game_date}.csv", base_dir=report_dir)
    json_link = markdown_link(output_dir / f"nba_pricing_{game_date}.json", base_dir=report_dir)
    priced = sum(1 for row in rows if row["pricing_status"] == "PRICED")
    low = sum(1 for row in rows if row["pricing_status"] == "PASS_LOW_CONFIDENCE")
    no_price = sum(1 for row in rows if row["pricing_status"] == "NO_PRICE")
    latest_ts = max(
        (row.get("selected_injury_report_timestamp_et") for row in rows if row.get("selected_injury_report_timestamp_et")),
        default=None,
    )
    return "\n".join(
        [
            "## 概览",
            "",
            f"- 当前共更新 `{len(rows)}` 场比赛。",
            f"- `PRICED`：`{priced}` 场；`PASS_LOW_CONFIDENCE`：`{low}` 场；`NO_PRICE`：`{no_price}` 场。",
            f"- 本次报告使用的最新官方伤病版本是 `{injury_label(latest_ts)}`。",
            f"- 定价文件：",
            f"  [nba_pricing_{game_date}.csv]({csv_link})",
            f"  [nba_pricing_{game_date}.json]({json_link})",
        ]
    )


def build_summary_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Matchup | Tipoff ET | Fair Spread | Fair Total | Expected Score | Status |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row['away_team']} @ {row['home_team']} | "
            f"{row.get('game_time_et') or ''} | "
            f"{fmt_spread_label(row['home_team'], row.get('fair_spread_home'))} | "
            f"{fmt_num(row.get('fair_total'))} | "
            f"{fmt_expected_score(row)} | "
            f"{row['pricing_status']} |"
        )
    return "\n".join(lines)


def detailed_section(row: dict[str, Any]) -> str:
    spread_drivers = strongest_spread_drivers(row)
    total_drivers = strongest_total_drivers(row)
    spread_bits = "，".join(f"{label} {fmt_signed(value)}" for label, value in spread_drivers[:3])
    total_bits = "，".join(f"{label} {fmt_signed(value)}" for label, value in total_drivers[:4])
    return "\n".join(
        [
            f"## {row['away_team']} @ {row['home_team']}",
            "",
            f"- 盘口结论：`{fmt_spread_label(row['home_team'], row.get('fair_spread_home'))}`，`{fmt_num(row.get('fair_total'))}`",
            f"- 隐含比分：`{fmt_expected_score(row)}`",
            f"- 当前使用伤病版本：`{injury_label(row.get('selected_injury_report_timestamp_et'))}`",
            "",
            spread_direction_text(row),
            f"让分端最主要的驱动是：{spread_bits}。"
            f" 现在的 `fair_spread_home_raw = {fmt_num(row.get('fair_spread_home_raw'), 4)}`，"
            f"`spread_market_shrinkage = {fmt_signed(row.get('spread_market_shrinkage'), 4)}`，"
            f"`spread_edge_decay = {fmt_signed(row.get('spread_edge_decay'), 4)}`，"
            f"最后落在 `{fmt_spread_label(row['home_team'], row.get('fair_spread_home'))}`。",
            "",
            total_direction_text(row),
            f"总分端最主要的驱动是：{total_bits}。"
            f" 其中 `expected_pace = {fmt_num(row.get('expected_pace'), 2)}`，"
            f"`expected_combined_efficiency = {fmt_num(row.get('expected_combined_efficiency'), 2)}`，"
            f"`opponent_defense_context = {fmt_signed(row.get('total_opponent_defense_context'))}`，"
            f"`recent_scoring_context = {fmt_signed(row.get('total_recent_scoring_context'))}`。",
            "",
            confidence_text(row),
            "",
        ]
    )


def user_section(row: dict[str, Any]) -> str:
    warnings = warning_list(row)
    warning_line = "这场目前没有明显 warning。" if not warnings else f"这场当前最主要的风险是：{'；'.join(warnings)}。"
    spread = float(row["fair_spread_home"])
    total = float(row["fair_total"])
    if abs(spread) >= 10:
        spread_take = "属于强弱比较分明的比赛。"
    elif abs(spread) >= 6:
        spread_take = "模型对胜负方向有比较明确的倾向。"
    elif abs(spread) >= 2:
        spread_take = "模型有方向，但不是特别夸张的单边盘。"
    else:
        spread_take = "这场更接近均势，别把它当成绝对强弱分明的比赛。"
    if total >= 240:
        total_take = "总分属于全天最高的一档，模型把它看成很明显的高分比赛。"
    elif total >= 232:
        total_take = "总分偏高，模型更倾向比赛会比较开放。"
    elif total >= 224:
        total_take = "总分在中高位，模型不认为这是低分闷战。"
    else:
        total_take = "总分没有被推得很高，说明模型对比赛环境相对保守。"

    return "\n".join(
        [
            f"## {row['away_team']} @ {row['home_team']}",
            "",
            f"- 模型给的让分：`{fmt_spread_label(row['home_team'], row.get('fair_spread_home'))}`",
            f"- 模型给的总分：`{fmt_num(row.get('fair_total'))}`",
            f"- 模型预估比分：`{fmt_expected_score(row)}`",
            "",
            spread_direction_text(row),
            spread_take,
            "",
            total_direction_text(row),
            total_take,
            "",
            warning_line,
            "",
        ]
    )


def build_detailed_report(rows: list[dict[str, Any]], *, output_dir: Path, report_dir: Path) -> str:
    priced_labels = priced_matchup_labels(rows)
    low_confidence_labels = [
        f"{row['away_team']} @ {row['home_team']}" for row in rows if row["pricing_status"] == "PASS_LOW_CONFIDENCE"
    ]
    parts = [
        f"# NBA {rows[0]['game_date']} 定价报告（详细版）",
        "",
        build_overview(rows, output_dir=output_dir, report_dir=report_dir),
        "",
        "## 全场摘要",
        "",
        build_summary_table(rows),
        "",
        "## 逐场详细解析",
        "",
    ]
    for row in rows:
        parts.append(detailed_section(row))
    parts.extend(
        [
            "## 当前使用建议",
            "",
            "- 今天这份是基于最新官方伤病版的日内报告，可以直接用来做盘前筛选。",
            f"- 当前 `PRICED` 场次有：{matchup_list_text(priced_labels)}。",
            f"- 当前需要谨慎处理的场次有：{matchup_list_text(low_confidence_labels)}。",
            "- 如果临场前官方伤病 PDF 再更新一次，仍然建议重跑以刷新最后一版口径。",
            "",
        ]
    )
    return "\n".join(parts)


def build_user_report(rows: list[dict[str, Any]], *, output_dir: Path, report_dir: Path) -> str:
    game_date = rows[0]["game_date"]
    csv_link = markdown_link(output_dir / f"nba_pricing_{game_date}.csv", base_dir=report_dir)
    json_link = markdown_link(output_dir / f"nba_pricing_{game_date}.json", base_dir=report_dir)
    featured_labels = [f"{row['away_team']} @ {row['home_team']}" for row in featured_rows(rows, limit=2)]
    latest_ts = max(
        (row.get("selected_injury_report_timestamp_et") for row in rows if row.get("selected_injury_report_timestamp_et")),
        default=None,
    )
    parts = [
        f"# NBA {game_date} 定价报告（用户版）",
        "",
        "## 先看结论",
        "",
        f"- 这版已经更新到 `{injury_label(latest_ts)}` 的官方伤病报告。",
        f"- 今天一共 `{len(rows)}` 场，当前有 `{sum(1 for row in rows if row['pricing_status'] == 'PRICED')}` 场可以直接看，"
        f"`{sum(1 for row in rows if row['pricing_status'] == 'PASS_LOW_CONFIDENCE')}` 场建议谨慎看。",
        f"- 定价文件：",
        f"  [nba_pricing_{game_date}.csv]({csv_link})",
        f"  [nba_pricing_{game_date}.json]({json_link})",
        "",
        "## 全场一览",
        "",
        "| 比赛 | 模型让分 | 模型总分 | 模型预估比分 | 当前状态 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        parts.append(
            f"| {row['away_team']} @ {row['home_team']} | "
            f"{fmt_spread_label(row['home_team'], row.get('fair_spread_home'))} | "
            f"{fmt_num(row.get('fair_total'))} | "
            f"{fmt_expected_score(row)} | "
            f"{row['pricing_status']} |"
        )
    parts.extend(["", "## 逐场解释", ""])
    for row in rows:
        parts.append(user_section(row))
    parts.extend(
        [
            "## 最后怎么用这份报告",
            "",
            "- 如果你现在只想先看今天的大方向，这版已经够用了。",
            "- 如果你更在意临场精度，还是建议晚些时候官方再更新伤病 PDF 后重跑一次。",
            f"- 今天最适合先看方向的两场是：{matchup_list_text(featured_labels)}。",
            "",
        ]
    )
    return "\n".join(parts)


def main() -> int:
    args = parse_args()
    rows = load_results(args.game_date, args.output_dir)
    if not rows:
        raise SystemExit("No pricing rows found.")

    rows.sort(key=sort_key)
    report_dir = args.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    date_label = args.game_date.replace("-", "_")
    detailed_path = report_dir / f"nba_{date_label}_pricing_report_detailed_zh.md"
    user_path = report_dir / f"nba_{date_label}_pricing_report_user_friendly_zh.md"

    detailed_path.write_text(
        build_detailed_report(rows, output_dir=args.output_dir, report_dir=report_dir),
        encoding="utf-8",
    )
    user_path.write_text(
        build_user_report(rows, output_dir=args.output_dir, report_dir=report_dir),
        encoding="utf-8",
    )

    print(detailed_path)
    print(user_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
