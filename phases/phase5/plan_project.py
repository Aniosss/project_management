"""Generate and validate 3KA resource-constrained schedules with Python 3."""
import argparse
from datetime import date, timedelta
import json
from random import Random

# ID, phase-3 estimate code, description, net hours, skill, predecessors.
TASKS = [
    ('T01', 'О5', 'План релизов, риски и координация', 50, 'PM', ''),
    ('T02', 'О2', 'PostgreSQL, схема данных и окружение', 30, 'BE', ''),
    ('T03', 'О2', 'CI/CD, резервное копирование и развёртывание', 25, 'BE', 'T02'),
    ('T04', 'О1', 'Очистка истории и признаки загруженности', 45, 'ML', ''),
    ('T05', 'О1', 'Обучение, валидация и публикация модели', 100, 'ML', 'T04'),
    ('T06', 'UC1', 'Регистрация через email и VK ID', 35, 'BE', 'T02'),
    ('T07', 'UC2', 'Вход, сессии и разграничение ролей', 25, 'BE', 'T06'),
    ('T08', 'UC3', 'Восстановление пароля', 20, 'BE', 'T07'),
    ('T09', 'UC15', 'Импорт транспортных данных из CSV', 55, 'BE', 'T02'),
    ('T10', 'UC11', 'Редактор остановок', 30, 'BE', 'T07 T09'),
    ('T11', 'UC12', 'Редактор маршрутов', 30, 'BE', 'T10'),
    ('T12', 'UC13', 'Редактор расписаний', 35, 'BE', 'T11'),
    ('T13', 'UC4', 'Поиск по графу и подключение прогноза', 50, 'BE', 'T05 T09'),
    ('T14', 'UC4', 'Карта и выбор маршрута на Android', 40, 'AND', 'T13 T07'),
    ('T15', 'UC5', 'Фильтры и предпочтения пассажира', 35, 'AND', 'T14'),
    ('T16', 'UC6', 'Сохранение избранных остановок', 20, 'AND', 'T07 T09'),
    ('T17', 'UC7', 'Сообщение о дорожном событии', 40, 'AND', 'T14'),
    ('T18', 'UC8', 'Уведомление о приближении транспорта', 45, 'AND', 'T14 T12'),
    ('T19', 'UC9', 'Отзыв и оценка точности прогноза', 25, 'AND', 'T14'),
    ('T20', 'UC10', 'Доступ пользователей и журнал аудита', 40, 'BE', 'T07'),
    ('T21', 'UC14', 'Очередь модерации событий', 30, 'BE', 'T17 T20'),
    ('T22', 'О3', 'Сценарии приёмки и ранние проверки API', 25, 'QA', 'T07 T09'),
    ('T23', 'О3', 'Сквозные и нагрузочные испытания', 60, 'QA', 'T03 T08 T12 T15 T16 T18 T19 T21 T22'),
    ('T24', 'О4', 'Документация, инструкции и обучение', 35, 'PM', 'T23 T01'),
]
# Split UX work within existing UC estimates, preserving their sums.
TASKS[13] = ('T14', 'UC4', 'Карта и выбор маршрута на Android', 35, 'AND', 'T13 T25 T07')
TASKS.append(('T25', 'UC4', 'Прототип карты и выбора маршрута', 5, 'UX', ''))
# QA and PM share one resource. Part-time shifts for QA and PM are disjoint.
PEOPLE = {'BE': 'BE', 'AND': 'AND', 'ML': 'ML', 'QA': 'QA/PM', 'PM': 'QA/PM', 'UX': 'UX'}
PART = {
    'BE': [range(4)] * 5, 'AND': [range(4)] * 5, 'ML': [range(3)] * 5,
    'QA': [range(2), range(2), range(2), range(1), range(1)],
    'PM': [range(2, 4), range(2, 4), range(2, 3), range(1, 2), range(1, 2)],
    'UX': [range(1)] * 5,
}
TASK = {row[0]: row for row in TASKS}
HOURS = {key: row[3] for key, row in TASK.items()}
PRED = {key: row[-1].split() for key, row in TASK.items()}
SUCC = {key: [k for k in TASK if key in PRED[k]] for key in TASK}


def topology():
    order = []
    remaining = set(TASK)
    while remaining:
        ready = sorted(k for k in remaining if set(PRED[k]) <= set(order))
        if not ready:
            raise ValueError('Precedence cycle')
        order.extend(ready)
        remaining.difference_update(ready)
    return order


def priorities():
    order = topology()
    earliest = {}
    for key in order:
        earliest[key] = max((earliest[p] + HOURS[p] for p in PRED[key]), default=0)
    bound = max(earliest[k] + HOURS[k] for k in order)
    late_finish = {}
    for k in reversed(order):
        late_finish[k] = min((late_finish[s] - HOURS[s] for s in SUCC[k]), default=bound)
    rules = {name: {} for name in ('SLK', 'FREE', 'LST', 'LFT', 'LSTLFT', 'GRPW', 'LPT', 'MIS', 'GRD', 'GRWC', 'GCRWC', 'ROT')}
    for k in order:
        dur, es, lf = HOURS[k], earliest[k], late_finish[k]
        ls = lf - dur
        values = [ls-es, min((earliest[s] for s in SUCC[k]), default=bound)-es-dur,
                  ls, lf, ls+lf, -dur-sum(HOURS[s] for s in SUCC[k]), -dur, -len(SUCC[k]),
                  -dur, -1, -1-len(SUCC[k]), -1/dur]
        for rule, value in zip(rules.values(), values):
            rule[k] = value
    return rules, bound


def allowed(role, hour, part_time):
    return not part_time or hour % 8 in PART[role][hour // 8 % 5]


def schedule(priority, part_time):
    active = {person: set() for person in PEOPLE.values()}
    result = {}
    while len(result) < len(TASK):
        ready = [k for k in TASK if k not in result and all(p in result for p in PRED[k])]
        key = min(ready, key=lambda k: (priority[k], k))
        role = TASK[key][4]
        busy = active[PEOPLE[role]]
        hour = max((result[p][-1] + 1 for p in PRED[key]), default=0)
        slots = []
        # ponytail: reserve a contiguous sequence of the role's available hours.
        # If interruptions within a working shift are allowed, model those explicitly.
        while len(slots) < HOURS[key]:
            if allowed(role, hour, part_time):
                if hour in busy:
                    slots.clear()
                else:
                    slots.append(hour)
            hour += 1
        busy.update(slots)
        result[key] = slots
    return result


def verify(result, part_time):
    assert set(result) == set(TASK)
    occupied = set()
    for key, slots in result.items():
        role = TASK[key][4]
        assert len(slots) == HOURS[key]
        assert all(result[p][-1] < slots[0] for p in PRED[key])
        for h in slots:
            assert allowed(role, h, part_time)
            slot = (PEOPLE[role], h)
            assert slot not in occupied
            occupied.add(slot)
    assert len(occupied) == 925


def stamp(hour, start, finish=False):
    day, within = divmod(hour, 8)
    d = start + timedelta(days=day // 5 * 7 + day % 5)
    return f'{d.isoformat()} {9 + within + finish:02d}:00'


def run(start, trials):
    rules, bound = priorities()
    rng = Random(305)
    rules.update((f'RND-{i+1:04d}', {k: rng.random() for k in TASK}) for i in range(trials))
    scenarios = {}
    for scenario, part_time in [('full', False), ('part', True)]:
        scores, best, best_name, best_end = {}, None, None, float('inf')
        for name, priority in rules.items():
            current = schedule(priority, part_time)
            verify(current, part_time)
            end = max(slots[-1] for slots in current.values()) + 1
            scores[name] = end
            if end < best_end:
                best, best_name, best_end = current, name, end
        rows = []
        for key, code, name, hours, role, pred in TASKS:
            slots = best[key]
            rows.append([key, code, name, hours, role, 1, pred, stamp(slots[0], start),
                         stamp(slots[-1], start, finish=True), slots[0], slots[-1] + 1])
        scenarios[scenario] = dict(best=best_name, end=best_end, weeks=best_end/40, scores=scores,
                                   rows=rows, slots=best)
    return dict(start=start.isoformat(), trials=trials, bound=bound, scenarios=scenarios)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=date.fromisoformat, default=date(2026, 12, 7))
    parser.add_argument('--trials', type=int, default=400)
    args = parser.parse_args()
    if args.start.weekday() != 0 or args.trials < 1:
        parser.error('start must be a Monday and trials must be positive')
    assert len(TASK) == 25 and sum(HOURS.values()) == 925
    print(json.dumps(run(args.start, args.trials), ensure_ascii=False))
