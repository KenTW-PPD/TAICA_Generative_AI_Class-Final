import calendar
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from html import escape

from config import TZ, CALENDAR_FIRST_WEEKDAY, CALENDAR_MAX_EVENTS_PER_DAY

QUERY = """
MATCH (c:CalendarEvent)
RETURN c.uuid AS uuid, c.title AS title, c.start AS start, c.all_day AS all_day
ORDER BY c.start
"""


def _to_dt(v):
    """相容 neo4j DateTime / datetime / ISO 字串，統一轉成台灣時間"""
    if v is None:
        return None
    if hasattr(v, "to_native"):
        v = v.to_native()
    if isinstance(v, str):
        v = datetime.fromisoformat(v.replace("Z", "+00:00"))
    if v.tzinfo is None:
        v = v.replace(tzinfo=timezone.utc)
    return v.astimezone(TZ)


async def fetch_events(graphiti) -> list[dict]:
    records, _, _ = await graphiti.driver.execute_query(QUERY)
    now = datetime.now(TZ)
    events = []
    for r in records:
        start = _to_dt(r["start"])
        if start is None:
            continue
        events.append({
            "uuid": r["uuid"],
            "title": r["title"] or "",
            "start": start,
            "all_day": bool(r["all_day"]),
            "past": start < now,
        })
    return events


def _in_month(e, year, month):
    d = e["start"]
    return d.year == year and d.month == month


def _time_text(e) -> str:
    return "全天" if e["all_day"] else e["start"].strftime("%H:%M")


def month_rows(events, year, month) -> list[list[str]]:
    """給 gr.Dataframe 的當月事件表"""
    rows = []
    for e in events:
        if _in_month(e, year, month):
            rows.append([
                f"{e['start'].strftime('%m/%d')} {_time_text(e)}",
                e["title"],
                "已過" if e["past"] else "待辦",
            ])
    return rows


CSS = """
<style>
.cal { width:100%; border-collapse:collapse; table-layout:fixed; }
.cal th, .cal td { border:1px solid var(--border-color-primary); padding:4px;
                   vertical-align:top; font-size:12px; }
.cal th { text-align:center; background:var(--background-fill-secondary); }
.cal td { height:92px; overflow:hidden; }
.cal .day { font-weight:600; margin-bottom:2px; }
.cal .today { background:var(--background-fill-secondary); }
.cal .today .day { color:var(--color-accent); }
.cal .ev { background:var(--color-accent-soft); border-radius:4px; padding:1px 4px;
           margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.cal .ev.dead { opacity:.45; text-decoration:line-through; }
</style>
"""


def build_month_html(events, year, month) -> str:
    by_day = defaultdict(list)
    for e in events:
        if _in_month(e, year, month):
            by_day[e["start"].day].append(e)

    today = datetime.now(TZ).date()
    cal = calendar.Calendar(firstweekday=CALENDAR_FIRST_WEEKDAY)  # 週日開頭
    names = "一二三四五六日"   # 週一為 0
    head = "".join(f"<th>{names[(CALENDAR_FIRST_WEEKDAY + i) % 7]}</th>" for i in range(7))
    out = [CSS, f"<h3 style='text-align:center'>{year} 年 {month} 月</h3>",
           f"<table class='cal'><tr>{head}</tr>"]

    for week in cal.monthdayscalendar(year, month):
        out.append("<tr>")
        for day in week:
            if day == 0:
                out.append("<td></td>")
                continue
            is_today = (year, month, day) == (today.year, today.month, today.day)
            cell = [f"<div class='day'>{day}</div>"]
            for e in by_day.get(day, [])[:CALENDAR_MAX_EVENTS_PER_DAY]:
                cls = "ev dead" if e["past"] else "ev"
                t = "" if e["all_day"] else e["start"].strftime("%H:%M") + " "
                cell.append(
                    f"<div class='{cls}' title='{escape(e['title'])}'>"
                    f"{t}{escape(e['title'])}</div>"
                )
            extra = len(by_day.get(day, [])) - CALENDAR_MAX_EVENTS_PER_DAY
            if extra > 0:
                cell.append(f"<div class='ev'>… 還有 {extra} 筆</div>")
            out.append(f"<td class='{'today' if is_today else ''}'>{''.join(cell)}</td>")
        out.append("</tr>")
    out.append("</table>")
    return "".join(out)