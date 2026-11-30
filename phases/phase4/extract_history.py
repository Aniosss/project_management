"""Export the frozen phase 1–3 history from the workbook to CSV on stdout.

Optional dependency: openpyxl (used only to read the Excel workbook).
"""
import argparse
import csv
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
import re

from openpyxl import load_workbook


def monday(day):
    return day - timedelta(days=day.weekday())


def weekly_history(tracker):
    workbook = load_workbook(tracker, data_only=True, read_only=True)
    completed, hours = Counter(), Counter()
    seen = set()
    try:
        for row in workbook["Учет работ"].iter_rows(min_row=12, max_col=15, values_only=True):
            task, start, finish, total = row[1], row[7], row[8], row[12]
            if not isinstance(task, str) or not re.fullmatch(r"T\d{2}|P[23]-\d{2}", task):
                continue
            if row[14] != "OK" or not isinstance(start, datetime) or not isinstance(finish, datetime):
                continue
            if task in seen or finish < start or not isinstance(total, (int, float)):
                raise ValueError(f"Incorrect or duplicate history row: {task}")
            if total <= 0 or abs(total - sum(value or 0 for value in row[9:12])) > 1e-8:
                raise ValueError(f"Inconsistent actual hours: {task}")
            seen.add(task)
            start, finish = start.date(), finish.date()
            completed[monday(finish)] += 1
            days = (finish - start).days + 1
            for day in range(days):
                hours[monday(start + timedelta(days=day))] += total / days
    finally:
        workbook.close()
    if not seen:
        raise ValueError("No complete phase 1–3 records")
    week = min(hours)
    while week <= max(hours):
        yield week.isoformat(), completed[week], round(hours[week], 8)
        week += timedelta(weeks=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[2] / "attachments" / "project-tracker.xlsm"
    parser.add_argument("tracker", nargs="?", type=Path, default=default)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("monday", "completed", "hours"))
    writer.writerows(weekly_history(parser.parse_args().tracker))
