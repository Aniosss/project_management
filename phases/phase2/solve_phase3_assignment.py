"""
Модель оптимального распределения задач фазы 3 проекта «3КА»
Метод: целочисленное линейное программирование (scipy.optimize.milp)
"""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

# ==============================================================================
# 1. ИСХОДНЫЕ ДАННЫЕ (ЧЕЛОВЕКОЧИТАЕМЫЙ ВВОД)
# ==============================================================================

PARTICIPANTS = {
    "У1": {"name": "Роман Родионов", "available_hours": 30.0},
    "У2": {"name": "Алексей Кирьянов", "available_hours": 32.0},
    "У3": {"name": "Семён Шишкин", "available_hours": 28.0},
}

# Задачи фазы 2 назначаются вручную до запуска оптимизации.
# Для коллективных задач все участники тратят указанные часы; ответственный — организатор.
PHASE2_TASKS = [
    {"id": "P2-01", "name": "Изучить требования фаз 2 и 3", "type": "Индивидуальная", "hours": 1.5, "assigned_to": "У3"},
    {"id": "P2-02", "name": "Уточнить декомпозицию и зависимости", "type": "Индивидуальная", "hours": 2.0, "assigned_to": "У3"},
    {"id": "P2-03", "name": "Собрать независимые оценки и предпочтения", "type": "Коллективная", "hours": 1.5, "assigned_to": "У3"},
    {"id": "P2-04", "name": "Согласовать трудозатраты и доступность", "type": "Коллективная", "hours": 1.5, "assigned_to": "У3"},
    {"id": "P2-05", "name": "Настроить и решить модель назначения", "type": "Индивидуальная", "hours": 2.0, "assigned_to": "У3"},
    {"id": "P2-06", "name": "Утвердить назначения и календарный план", "type": "Коллективная", "hours": 1.0, "assigned_to": "У3"},
]

# Задачи фазы 3 распределяются решателем ЦЛП для максимизации суммы предпочтений.
# preferences: оценка желательности (1..5); allowed: 1 — допущен, 0 — запрет по компетенциям.
PHASE3_TASKS = [
    {
        "id": "P3-01",
        "name": "Зафиксировать границы оценки и допущения",
        "type": "Коллективная",
        "hours": 1.5,
        "preferences": {"У1": 4, "У2": 3, "У3": 5},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-02",
        "name": "Проверить описания UC 1–5",
        "type": "Индивидуальная",
        "hours": 2.5,
        "preferences": {"У1": 2, "У2": 5, "У3": 3},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-03",
        "name": "Проверить описания UC 6–10",
        "type": "Индивидуальная",
        "hours": 2.5,
        "preferences": {"У1": 3, "У2": 5, "У3": 3},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-04",
        "name": "Проверить описания UC 11–15",
        "type": "Индивидуальная",
        "hours": 2.5,
        "preferences": {"У1": 2, "У2": 5, "У3": 3},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-05",
        "name": "Согласовать единую версию каталога",
        "type": "Коллективная",
        "hours": 1.5,
        "preferences": {"У1": 4, "У2": 3, "У3": 5},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-06",
        "name": "Изучить правила COSMIC и границы измерения",
        "type": "Индивидуальная",
        "hours": 2.0,
        "preferences": {"У1": 5, "У2": 2, "У3": 3},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-07",
        "name": "Выделить функциональные процессы",
        "type": "Индивидуальная",
        "hours": 3.0,
        "preferences": {"У1": 5, "У2": 2, "У3": 3},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-08",
        "name": "Описать движения данных E, X, R, W",
        "type": "Индивидуальная",
        "hours": 4.0,
        "preferences": {"У1": 5, "У2": 2, "У3": 3},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-09",
        "name": "Проверить COSMIC и подсчитать CFP",
        "type": "Индивидуальная",
        "hours": 2.5,
        "preferences": {"У1": 5, "У2": 1, "У3": 3},
        "allowed": {"У1": 1, "У2": 0, "У3": 1},  # Запрет для У2: финальный аудит без LLM
    },
    {
        "id": "P3-10",
        "name": "Изучить UCP и согласовать правило транзакций",
        "type": "Индивидуальная",
        "hours": 2.0,
        "preferences": {"У1": 3, "У2": 5, "У3": 3},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-11",
        "name": "Подсчитать транзакции и веса Use Cases",
        "type": "Индивидуальная",
        "hours": 2.5,
        "preferences": {"У1": 3, "У2": 5, "У3": 3},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-12",
        "name": "Составить реестр акторов и рассчитать UAW",
        "type": "Индивидуальная",
        "hours": 1.5,
        "preferences": {"У1": 3, "У2": 4, "У3": 4},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-13",
        "name": "Оценить технические факторы и среду",
        "type": "Коллективная",
        "hours": 1.5,
        "preferences": {"У1": 4, "У2": 3, "У3": 4},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-14",
        "name": "Рассчитать UCP и обосновать перевод в часы",
        "type": "Индивидуальная",
        "hours": 2.0,
        "preferences": {"У1": 4, "У2": 4, "У3": 3},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-15",
        "name": "Подготовить объекты коллективной оценки",
        "type": "Индивидуальная",
        "hours": 1.5,
        "preferences": {"У1": 4, "У2": 3, "У3": 4},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-16",
        "name": "Независимо оценить разработку UC и общих работ",
        "type": "Коллективная",
        "hours": 1.5,
        "preferences": {"У1": 4, "У2": 3, "У3": 4},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-17",
        "name": "Провести согласование экспертных оценок",
        "type": "Коллективная",
        "hours": 1.5,
        "preferences": {"У1": 4, "У2": 3, "У3": 5},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-18",
        "name": "Агрегировать экспертные трудозатраты",
        "type": "Индивидуальная",
        "hours": 1.5,
        "preferences": {"У1": 4, "У2": 3, "У3": 4},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-19",
        "name": "Сопоставить методы и объяснить различия",
        "type": "Индивидуальная",
        "hours": 2.5,
        "preferences": {"У1": 5, "У2": 3, "У3": 4},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-20",
        "name": "Оценить состав команды разработки и срок",
        "type": "Индивидуальная",
        "hours": 2.0,
        "preferences": {"У1": 3, "У2": 3, "У3": 5},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-21",
        "name": "Предложить сокращение MVP",
        "type": "Индивидуальная",
        "hours": 2.0,
        "preferences": {"У1": 3, "У2": 3, "У3": 5},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-22",
        "name": "Собрать отчёт и ссылки на расчёты",
        "type": "Индивидуальная",
        "hours": 2.5,
        "preferences": {"У1": 2, "У2": 5, "У3": 3},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-23",
        "name": "Провести взаимную проверку и исправить замечания",
        "type": "Коллективная",
        "hours": 1.5,
        "preferences": {"У1": 4, "У2": 3, "У3": 4},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
    {
        "id": "P3-24",
        "name": "Подготовить комплект к сдаче",
        "type": "Индивидуальная",
        "hours": 1.0,
        "preferences": {"У1": 2, "У2": 4, "У3": 5},
        "allowed": {"У1": 1, "У2": 1, "У3": 1},
    },
]


# ==============================================================================
# 2. ПОСТАНОВКА И РЕШЕНИЕ МОДЕЛИ ЦЛП
# ==============================================================================

def solve_assignment(participants: dict, phase2_tasks: list, phase3_tasks: list) -> None:
    user_ids = list(participants.keys())
    n_users = len(user_ids)
    n_tasks = len(phase3_tasks)

    # Расчёт заранее зарезервированного времени (коллективные задачи + индивидуальные фазы 2)
    collective_hours = sum(
        t["hours"] for t in (phase2_tasks + phase3_tasks) if t["type"] == "Коллективная"
    )
    phase2_ind_hours = {
        u: sum(
            t["hours"]
            for t in phase2_tasks
            if t["type"] == "Индивидуальная" and t["assigned_to"] == u
        )
        for u in user_ids
    }
    remaining_capacity = np.array([
        participants[u]["available_hours"] - collective_hours - phase2_ind_hours[u]
        for u in user_ids
    ])

    # Переменные x_{i,j} in {0, 1} развёрнуты в вектор длины n_tasks * n_users
    c_obj = np.zeros(n_tasks * n_users)
    lb = np.zeros(n_tasks * n_users)
    ub = np.ones(n_tasks * n_users)
    integrality = np.ones(n_tasks * n_users)  # 1 = целочисленная переменная

    for i, task in enumerate(phase3_tasks):
        for j, u in enumerate(user_ids):
            idx = i * n_users + j
            # milp минимизирует целевую функцию, поэтому берём предпочтения со знаком минус
            c_obj[idx] = -task["preferences"][u]
            if task["allowed"][u] == 0:
                ub[idx] = 0.0

    # Ограничение 1: у каждой задачи фазы 3 ровно один ответственный (sum_j x_{i,j} == 1)
    a_eq = np.zeros((n_tasks, n_tasks * n_users))
    for i in range(n_tasks):
        for j in range(n_users):
            a_eq[i, i * n_users + j] = 1.0
    one_owner_constraint = LinearConstraint(a_eq, np.ones(n_tasks), np.ones(n_tasks))

    # Ограничение 2: индивидуальная нагрузка фазы 3 не превышает остаток ёмкости
    a_cap = np.zeros((n_users, n_tasks * n_users))
    for i, task in enumerate(phase3_tasks):
        if task["type"] == "Индивидуальная":
            for j in range(n_users):
                a_cap[j, i * n_users + j] = task["hours"]
    capacity_constraint = LinearConstraint(a_cap, -np.inf, remaining_capacity)

    # Запуск решателя
    result = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=[one_owner_constraint, capacity_constraint],
    )

    if not result.success:
        raise RuntimeError(f"Оптимальное решение не найдено (status={result.status}): {result.message}")

    x_matrix = np.round(result.x).astype(int).reshape((n_tasks, n_users))

    # Вывод результатов
    print(f"Статус решателя: Оптимально (status={result.status})")
    print(f"Значение целевой функции (сумма предпочтений фазы 3): {-result.fun:.0f} баллов\n")

    print("=== СВОДКА ЗАГРУЗКИ УЧАСТНИКОВ ===")
    p3_ind_hours = {u: 0.0 for u in user_ids}
    for i, task in enumerate(phase3_tasks):
        assigned_j = int(np.argmax(x_matrix[i]))
        u = user_ids[assigned_j]
        if task["type"] == "Индивидуальная":
            p3_ind_hours[u] += task["hours"]

    for u in user_ids:
        avail = participants[u]["available_hours"]
        planned = collective_hours + phase2_ind_hours[u] + p3_ind_hours[u]
        print(
            f"{u} — {participants[u]['name']}: "
            f"план {planned:.1f} ч / доступно {avail:.1f} ч "
            f"(остаток {avail - planned:.1f} ч, загрузка {planned / avail:.1%})"
        )

    print("\n=== НАЗНАЧЕНИЯ ЗАДАЧ ФАЗЫ 3 ===")
    for i, task in enumerate(phase3_tasks):
        assigned_j = int(np.argmax(x_matrix[i]))
        u = user_ids[assigned_j]
        pref = task["preferences"][u]
        role_label = "организатор" if task["type"] == "Коллективная" else "исполнитель"
        print(
            f"{task['id']} | {u} ({role_label:11s}) | "
            f"{task['hours']:4.1f} ч | предпочтение: {pref}/5 | {task['name']}"
        )


if __name__ == "__main__":
    solve_assignment(PARTICIPANTS, PHASE2_TASKS, PHASE3_TASKS)
