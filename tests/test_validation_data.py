"""Согласованность валидационного набора.

Проверяет, что data/validation_all.jsonl соответствует данным, на которых
считались метрики: состав dev и test совпадает с файлами сплитов и с
запросами в reports/eval_*.json.

Зачем: однажды в репозитории лежал validation_all.jsonl на 75 вопросов
старой версии, а README ссылался на 166. Проверка ловит такое сразу.

Запуск: python tests/test_validation_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"

failed: list[str] = []
checked = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global checked
    checked += 1
    status = "OK  " if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        failed.append(name)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main() -> int:
    all_rows = load_jsonl(DATA / "validation_all.jsonl")
    dev = load_jsonl(DATA / "validation_dev.jsonl")
    test = load_jsonl(DATA / "validation_test.jsonl")

    check("validation_all.jsonl существует", bool(all_rows), f"записей: {len(all_rows)}")

    if not all_rows:
        print("\nНечего проверять: нет validation_all.jsonl.")
        return 1

    check("в каждой записи есть split",
          all("split" in r for r in all_rows))
    check("split принимает только dev/test",
          {r["split"] for r in all_rows} <= {"dev", "test"},
          f"значения: {sorted({r['split'] for r in all_rows})}")

    n_dev = sum(1 for r in all_rows if r["split"] == "dev")
    n_test = sum(1 for r in all_rows if r["split"] == "test")

    check("всего 166 записей", len(all_rows) == 166, f"факт: {len(all_rows)}")
    check("dev = 97", n_dev == 97, f"факт: {n_dev}")
    check("test = 69", n_test == 69, f"факт: {n_test}")

    # Состав классов: 59/30/8 в dev и 40/21/8 в test.
    def classes(rows: list[dict]) -> tuple[int, int, int]:
        ins = sum(1 for r in rows if not r["out_of_scope"] and not r.get("is_stale"))
        oos = sum(1 for r in rows if r["out_of_scope"])
        st = sum(1 for r in rows if r.get("is_stale"))
        return ins, oos, st

    dev_rows = [r for r in all_rows if r["split"] == "dev"]
    test_rows = [r for r in all_rows if r["split"] == "test"]
    check("dev: in-scope/out-of-scope/stale = 59/30/8",
          classes(dev_rows) == (59, 30, 8), f"факт: {classes(dev_rows)}")
    check("test: in-scope/out-of-scope/stale = 40/21/8",
          classes(test_rows) == (40, 21, 8), f"факт: {classes(test_rows)}")

    # Если файлы сплитов лежат рядом — сверяем порядок запросов.
    if dev:
        check("validation_all.dev совпадает с validation_dev.jsonl",
              [r["query"] for r in dev] == [r["query"] for r in dev_rows],
              f"dev-файл: {len(dev)}, в all: {len(dev_rows)}")
    if test:
        check("validation_all.test совпадает с validation_test.jsonl",
              [r["query"] for r in test] == [r["query"] for r in test_rows],
              f"test-файл: {len(test)}, в all: {len(test_rows)}")

    # Сверка с отчётами: набор должен быть тем же, на котором считали метрики.
    for split in ("dev", "test"):
        path = REPORTS / f"eval_{split}.json"
        if not path.exists():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        details = report.get("details") or []
        report_queries = [d["query"] for d in details if "query" in d]
        data_queries = [r["query"] for r in all_rows if r["split"] == split]
        check(f"eval_{split}: n в отчёте = {report.get('n')}",
              len(report_queries) == report.get("n"),
              f"details: {len(report_queries)}")
        check(f"eval_{split}: запросы в отчёте и в наборе совпадают",
              set(report_queries) == set(data_queries),
              f"отчёт: {len(report_queries)}, набор: {len(data_queries)}, "
              f"нет в наборе: {len(set(report_queries) - set(data_queries))}")

    print()
    if failed:
        print(f"ПРОВАЛЕНО: {len(failed)} из {checked}")
        for name in failed:
            print(f"  - {name}")
        return 1
    print(f"Все проверки пройдены: {checked}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
