from __future__ import annotations

import html
import json
from pathlib import Path

from .models import EvaluationResult


def write_evaluation(result: EvaluationResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation.json").write_text(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rows = "".join(f"<tr><td>{html.escape(name)}</td><td>{value:.4f}</td><td>{result.bootstrap_ci[name].lower:.4f}–{result.bootstrap_ci[name].upper:.4f}</td></tr>" for name, value in result.metrics.items())
    document = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>双细胞评测报告</title><style>body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;margin:32px;color:#172033}}table{{border-collapse:collapse;width:100%}}th,td{{padding:10px;border-bottom:1px solid #e5e7eb;text-align:left}}th{{background:#eef4ff}}</style></head><body><h1>双细胞检测评测</h1><p>数据分区：{result.split_role}；阈值：{result.threshold:.4f}（{result.threshold_source}）</p><table><thead><tr><th>指标</th><th>估计值</th><th>95% Bootstrap 区间</th></tr></thead><tbody>{rows}</tbody></table><p>{html.escape(' '.join(result.limitations))}</p></body></html>"""
    (output_dir / "evaluation.html").write_text(document, encoding="utf-8")
