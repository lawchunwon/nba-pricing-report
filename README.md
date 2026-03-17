# NBA Pricing Report

CLI tools for NBA spread/total pricing, report generation, and benchmark review.

这个仓库提供一套可运行的 NBA 定价命令行工具，核心能力包括：

- 抓取官方赛程、球队/球员统计、伤病报告和市场盘口
- 为单场或整天 slate 生成让分与总分定价
- 产出详细版/用户版中文报告
- 对历史 slate 做市场复盘与 benchmark 评估

## What This Repo Includes

- Core pricing package: `pricing/`
- Main CLI entrypoint: `price_nba_games.py`
- Report generation: `generate_pricing_reports.py`
- Legacy comparison flow: `generate_legacy_pricing_report.py`
- Benchmark review: `benchmark_nba_pricing.py`
- Backtest helper: `backtest_nba_pricing_logic.py`
- Unit tests: `tests/`

## What This Repo Does Not Ship

- No cached web responses or local `.cache/`
- No guaranteed historical output snapshots
- No bundled sportsbook databases for backtesting
- No redistribution of third-party raw data beyond small examples you choose to add yourself

## Requirements

- Python 3.9+
- Network access for live pricing commands

## Installation

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

安装完成后会提供这些 CLI：

- `nba-price`
- `nba-pricing-report`
- `nba-pricing-report-legacy`
- `nba-pricing-benchmark`
- `nba-pricing-backtest`
- `nba-export-player-stats`
- `nba-export-theringer-top100`

## Quick Start

为某一天的全部比赛定价：

```bash
nba-price --game-date 2026-03-16 --all-games
```

为单场比赛定价：

```bash
nba-price --game-date 2026-03-16 --away-team BOS --home-team OKC
```

根据已有 JSON/CSV 生成中文报告：

```bash
nba-pricing-report --game-date 2026-03-16
```

如果你想自定义输出目录：

```bash
nba-price --game-date 2026-03-16 --all-games --output-dir out/pricing
nba-pricing-report --game-date 2026-03-16 --output-dir out/pricing --report-dir out/reports
```

生成 benchmark 复盘：

```bash
nba-pricing-benchmark --output-dir pricing_outputs
```

运行回测（需要你自己准备 SQLite 数据库）：

```bash
nba-pricing-backtest --odds-db path/to/OddsData.sqlite --team-db path/to/TeamData.sqlite
```

## Output Layout

默认情况下：

- 定价 CSV/JSON 输出到 `pricing_outputs/`
- Markdown 报告输出到仓库根目录
- Legacy 输出到 `pricing_outputs_legacy/`

这些目录默认已加入 `.gitignore`，避免把运行产物直接提交到 GitHub。

## Tests

```bash
python -m unittest discover -s tests -v
```

## Data Sources

运行时会访问公开网页/API，包括但不限于：

- NBA / stats.nba.com
- official.nba.com injury reports
- ESPN scoreboard / summary / odds endpoints

请在你自己的使用场景里确认这些来源的服务条款、频率限制和再分发边界。这个仓库默认定位为“开源代码 + 本地运行”，而不是“打包分发第三方原始数据”。

## Project Structure

```text
pricing/                     Core pricing logic
pricing/benchmarks/          Frozen benchmark manifests
tests/                       Unit tests
price_nba_games.py           Main pricing CLI
generate_pricing_reports.py  Markdown report renderer
benchmark_nba_pricing.py     Benchmark CLI
```

## License

MIT. See `LICENSE`.
