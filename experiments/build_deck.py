from pathlib import Path
import shutil
import yaml

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "AgentGate_Pitch"
PAGES = OUT / "pages"
MEDIA = OUT / "media"
PAGES.mkdir(parents=True, exist_ok=True)
MEDIA.mkdir(parents=True, exist_ok=True)

console_source = ROOT / "analysis" / "media" / "Практическое_занятие_3_AgentGate-2" / "image1.png"
shutil.copy2(console_source, MEDIA / "agentgate_console.png")

W, H = 960, 540
BG = "$bg"
INK = "$ink"
PRIMARY = "$primary"
ACCENT = "$accent"
MUTED = "$muted"
LINE = "$line"
PAPER = "$paper"
WHITE = "$white"


def fill(color):
    return {"type": "solid", "color": color}


def text(eid, x, y, w, h, value, size=16, color=INK, bold=False,
         font="Arial", align=("left", "top"), line_height=1.15,
         letter_spacing=None, wrap=True, opacity=None):
    content = {
        "text": value,
        "fontSize": size,
        "fontFamily": font,
        "color": color,
        "bold": bold,
        "lineHeight": line_height,
        "align": list(align),
        "wrap": wrap,
    }
    if letter_spacing is not None:
        content["letterSpacing"] = letter_spacing
    element = {
        "elementId": eid,
        "elementType": "text",
        "bounds": [x, y, w, h],
        "content": content,
    }
    if opacity is not None:
        element["opacity"] = opacity
    return element


def rect(eid, x, y, w, h, color=None, border=None, width=1, style="solid", opacity=None):
    element = {
        "elementId": eid,
        "elementType": "shape",
        "bounds": [x, y, w, h],
        "shapeName": "rect",
    }
    if color is not None:
        element["fill"] = fill(color)
    if border is not None:
        element["border"] = {"style": style, "width": width, "color": border}
    if opacity is not None:
        element["opacity"] = opacity
    return element


def line(eid, x, y, w, h, color=LINE, width=1, style="solid", arrow=None, points=None):
    element = {
        "elementId": eid,
        "elementType": "line",
        "bounds": [x, y, w, h],
        "viewBox": [w, h],
        "points": points or f"0,0 {w},0",
        "curve": "sharp",
        "border": {"style": style, "width": width, "color": color},
    }
    if arrow:
        element["arrow"] = arrow
    return element


def hline(eid, x, y, w, color=LINE, width=1, style="solid"):
    return line(eid, x, y, w, 1, color, width, style, points=f"0,0 {w},0")


def vline(eid, x, y, h, color=LINE, width=1, style="solid"):
    return line(eid, x, y, 1, h, color, width, style, points=f"0,0 0,{h}")


def arrow(eid, x, y, w, h=1, color=PRIMARY, width=2, style="solid", points=None):
    return line(eid, x, y, w, h, color, width, style, [None, "arrow"], points)


def icon(eid, x, y, w, h, name, color=PRIMARY, opacity=None):
    element = {
        "elementId": eid,
        "elementType": "icon",
        "bounds": [x, y, w, h],
        "iconName": name,
        "fill": fill(color),
    }
    if opacity is not None:
        element["opacity"] = opacity
    return element


def image(eid, x, y, w, h, src, mode="contain", border=None):
    element = {
        "elementId": eid,
        "elementType": "image",
        "bounds": [x, y, w, h],
        "src": src,
        "fit": {"mode": mode},
    }
    if border:
        element["border"] = {"style": "solid", "width": 1, "color": border}
    return element


def table(eid, x, y, w, h, rows, widths, heights=None, font_size=12):
    if heights is None:
        heights = [1 / len(rows)] * len(rows)
    total = sum(heights)
    heights = [v / total for v in heights]
    total_w = sum(widths)
    widths = [v / total_w for v in widths]
    cooked = []
    for r, row in enumerate(rows):
        cooked_row = []
        for cell in row:
            if isinstance(cell, dict):
                cooked_row.append(cell)
            else:
                cooked_row.append({"text": str(cell), "fontSize": font_size})
        cooked.append(cooked_row)
    return {
        "elementId": eid,
        "elementType": "table",
        "bounds": [x, y, w, h],
        "columnWidths": widths,
        "rowHeights": heights,
        "rows": cooked,
        "style": "$default",
    }


def base_page(num, section, title_value, subtitle=None, source="", title_size=28):
    elements = [
        text("section", 56, 20, 650, 18, f"{num:02d}  /  {section.upper()}", 9, ACCENT, True,
             letter_spacing=1.5, wrap=False),
        text("page-number", 846, 20, 58, 18, f"{num:02d} / 17", 9, MUTED,
             align=("right", "top"), wrap=False),
        text("title", 56, 46, 848, 64, title_value, title_size, INK, True, "Georgia",
             line_height=1.05),
    ]
    if subtitle:
        elements.append(text("subtitle", 56, 112, 848, 22, subtitle, 12.5, MUTED))
    elements.extend([
        hline("footer-rule", 56, 496, 848, LINE, 0.8),
        text("source", 56, 503, 730, 23, source, 8.2, MUTED, line_height=1.05),
        text("footer-brand", 790, 503, 114, 16, "AgentGate  •  2026", 8.2, MUTED,
             align=("right", "top"), wrap=False),
    ])
    return {"pageType": "content", "background": fill(BG), "elements": elements}


def add_node(elements, prefix, x, y, w, h, title_value, subtitle_value=None,
             border=PRIMARY, fill_color=PAPER, title_size=14, icon_name=None):
    elements.append(rect(prefix + "-box", x, y, w, h, fill_color, border, 1.2))
    tx = x + 12
    if icon_name:
        elements.append(icon(prefix + "-icon", x + 12, y + 13, 22, 22, icon_name, border))
        tx = x + 42
    elements.append(text(prefix + "-title", tx, y + 11, w - (tx - x) - 10, 24,
                         title_value, title_size, INK, True, align=("left", "middle"), wrap=False))
    if subtitle_value:
        elements.append(text(prefix + "-sub", x + 12, y + 40, w - 24, h - 46,
                             subtitle_value, 10.5, MUTED, line_height=1.1))


pages = []

# 01 — Cover
e = [
    rect("accent-spine", 0, 0, 18, H, ACCENT),
    text("kicker", 64, 48, 450, 22, "ИТОГОВАЯ ПРЕЗЕНТАЦИЯ ПРОЕКТА", 10, "$light", True,
         letter_spacing=2.1, wrap=False),
    text("product", 62, 92, 500, 76, "AgentGate", 54, WHITE, True, "Georgia", wrap=False),
    text("subtitle", 64, 178, 480, 100,
         "Система управления и контроля доступа\nИИ-агентов в корпоративной сети",
         25, WHITE, False, "Georgia", line_height=1.18),
    hline("cover-rule", 64, 300, 420, ACCENT, 3),
    text("course", 64, 326, 450, 52,
         "Дисциплина «Архитектура бизнеса\nв высокотехнологичных отраслях»",
         14, "$light", line_height=1.25),
    text("team", 64, 418, 460, 24, "Проектная команда: Лебедев / Миронов", 13, WHITE),
    text("contact", 64, 450, 460, 22, "Контакт: [указать]   •   2026", 11, "$light"),
    text("visual-label", 628, 60, 250, 20, "ЦЕЛЕВОЙ КОНТУР КОНТРОЛЯ", 9, "$light", True,
         letter_spacing=1.5, wrap=False),
    rect("gate", 700, 134, 70, 250, ACCENT),
    text("gate-text", 713, 161, 44, 196, "A\nG\nE\nN\nT\nG\nA\nT\nE", 13, WHITE, True,
         align=("center", "middle"), line_height=1.1),
]
for i, (label, yy) in enumerate((("support-bot", 122), ("analytics-agent", 236), ("RPA-agent", 350))):
    e.append(icon(f"agent-icon-{i}", 586, yy, 30, 30, "fas:robot", WHITE))
    e.append(text(f"agent-label-{i}", 620, yy + 4, 76, 24, label, 10, "$light", wrap=False))
    e.append(arrow(f"agent-arrow-{i}", 664, yy + 15, 34, 1, "$light", 1.2))
for i, (label, yy, ic) in enumerate((("API", 122, "fas:plug"), ("Данные", 236, "fas:database"), ("Файлы", 350, "fas:file-lines"))):
    e.append(arrow(f"resource-arrow-{i}", 772, yy + 15, 38, 1, "$light", 1.2))
    e.append(icon(f"resource-icon-{i}", 820, yy, 30, 30, ic, WHITE))
    e.append(text(f"resource-label-{i}", 856, yy + 4, 52, 24, label, 10, "$light", wrap=False))
e.extend([
    hline("visual-bottom", 586, 426, 322, "$light", 0.8),
    text("visual-note", 586, 442, 322, 42, "Идентичность  •  Политика\nАудит  •  Реакция", 13, WHITE,
         align=("center", "top"), line_height=1.3),
])
pages.append(("01_cover.page", {"pageType": "cover", "background": fill(PRIMARY), "elements": e}))

# 02 — Problem
p = base_page(2, "Проблема", "ИИ-агент стал самостоятельным субъектом доступа",
              "Классический контроль пользователя не покрывает автономные цепочки действий агента.",
              "Источник: практики №1 и №3; OWASP LLM06:2025 Excessive Agency.")
e = p["elements"]
e.extend([
    text("classic-label", 56, 140, 410, 20, "КЛАССИЧЕСКАЯ МОДЕЛЬ", 10, MUTED, True, letter_spacing=1.2),
    icon("human", 62, 176, 32, 32, "fas:user", MUTED),
    arrow("human-arrow", 110, 191, 88, 1, MUTED, 1.5),
    icon("resource-classic", 214, 176, 32, 32, "fas:database", MUTED),
    text("classic-text", 264, 174, 230, 44, "Пользователь действует\nв пределах своей сессии", 14, MUTED),
    hline("model-separator", 56, 232, 434, LINE, 1),
    text("agent-label", 56, 252, 410, 20, "АГЕНТНАЯ МОДЕЛЬ", 10, ACCENT, True, letter_spacing=1.2),
    icon("robot", 62, 289, 36, 36, "fas:robot", ACCENT),
    arrow("agent-arrow", 112, 306, 80, 1, ACCENT, 2),
])
for i, (ic, label) in enumerate((("fas:plug", "API"), ("fas:database", "БД"), ("fas:file-lines", "Файлы"), ("fas:screwdriver-wrench", "Инструменты"))):
    xx = 212 + i * 68
    e.append(icon(f"agent-resource-{i}", xx, 286, 28, 28, ic, PRIMARY))
    e.append(text(f"agent-resource-label-{i}", xx - 8, 322, 48, 20, label, 10, MUTED, align=("center", "top"), wrap=False))
e.extend([
    text("agent-explanation", 56, 362, 438, 70,
         "Агент сам обращается к API, читает и изменяет данные, запускает инструменты и выполняет цепочки действий без участия человека.",
         16, INK, line_height=1.25),
    vline("right-axis", 528, 142, 296, ACCENT, 2),
    text("gaps-title", 558, 140, 346, 28, "Три разрыва контроля", 20, INK, True, "Georgia"),
])
for i, (head, body) in enumerate((
    ("Избыточные права", "Агент получает больше полномочий, чем требует задача."),
    ("Нет прослеживаемости", "Неясно: владелец, действие, ресурс, правило и результат."),
    ("Ручная реакция", "Аномалия разбирается постфактум при дефиците специалистов."),
)):
    yy = 190 + i * 82
    e.append(text(f"gap-num-{i}", 558, yy, 38, 30, f"0{i+1}", 20, ACCENT, True, "Georgia", wrap=False))
    e.append(text(f"gap-head-{i}", 604, yy, 300, 24, head, 16, INK, True))
    e.append(text(f"gap-body-{i}", 604, yy + 27, 300, 44, body, 12.5, MUTED, line_height=1.2))
    if i < 2:
        e.append(hline(f"gap-rule-{i}", 604, yy + 68, 300, LINE, 0.8))
e.extend([
    rect("scenario-band", 56, 448, 848, 36, "$lightAccent"),
    text("scenario", 70, 454, 820, 25,
         "Сценарий риска: support-bot запрашивает выгрузку всей клиентской базы — критическое действие должно быть остановлено до выполнения.",
         12.5, INK, align=("left", "middle")),
])
pages.append(("02_problem.page", p))

# 03 — Why now
mck = "https://www.mckinsey.com/capabilities/quantumblack/our-insights/the-state-of-ai-how-organizations-are-rewiring-to-capture-value"
gartner = "https://www.gartner.com/en/newsroom/press-releases/2025-06-25-gartner-predicts-over-40-percent-of-agentic-ai-projects-will-be-canceled-by-end-of-2027"
p = base_page(3, "Актуальность", "Спрос на контроль растёт вместе с распространением агентов",
              "Рынок получает одновременно драйвер внедрения и предупреждение о цене слабого риск-контроля.",
              f'Источники: <a href="{mck}">McKinsey, 12.03.2025</a>; <a href="{gartner}">Gartner, 25.06.2025</a>; PEST — учебная экспертная оценка.')
e = p["elements"]
e.extend([
    text("stat-ai", 56, 145, 180, 60, "78%", 48, PRIMARY, True, "Georgia", wrap=False),
    text("stat-ai-label", 224, 151, 272, 58,
         "организаций использовали ИИ\nхотя бы в одной функции в 2024 г.", 14, INK, line_height=1.2),
    hline("stat-rule-1", 56, 222, 438, LINE, 1),
    text("stat-risk", 56, 244, 190, 58, ">40%", 44, ACCENT, True, "Georgia", wrap=False),
    text("stat-risk-label", 224, 244, 282, 78,
         "проектов agentic AI могут быть отменены\nк концу 2027 г.: стоимость, неясная ценность\nи недостаточный риск-контроль", 12.5, INK, line_height=1.18),
    hline("stat-rule-2", 56, 338, 438, LINE, 1),
    text("stat-2028", 56, 360, 104, 42, "33%", 30, PRIMARY, True, "Georgia", wrap=False),
    text("stat-2028-label", 166, 359, 330, 50,
         "корпоративных приложений будут включать\nagentic AI к 2028 г. — прогноз Gartner", 12.5, MUTED, line_height=1.2),
    rect("decision-band", 56, 432, 438, 42, PRIMARY),
    text("decision", 70, 439, 410, 28, "Вывод для продукта: контроль и доказуемая ценность должны входить в MVP.", 12.5, WHITE, align=("left", "middle")),
    text("pest-title", 560, 145, 344, 44, "Взвешенная значимость\nвнешних факторов", 19, INK, True, "Georgia", line_height=1.1),
])
for i, (label, value) in enumerate((("T — технологические", 1.28), ("P — политические", 1.20), ("E — экономические", 1.11), ("S — социальные", 0.84))):
    yy = 214 + i * 57
    e.append(text(f"pest-label-{i}", 560, yy, 220, 20, label, 12.5, INK, wrap=False))
    e.append(text(f"pest-value-{i}", 842, yy, 62, 20, f"{value:.2f}".replace(".", ","), 12.5, PRIMARY if i == 0 else MUTED, True, align=("right", "top"), wrap=False))
    e.append(rect(f"pest-base-{i}", 560, yy + 27, 344, 8, "$line"))
    e.append(rect(f"pest-bar-{i}", 560, yy + 27, 344 * value / 1.4, 8, PRIMARY if i == 0 else "$mutedLight"))
e.append(text("pest-note", 560, 449, 344, 28, "Приоритет: коннекторы, аудит, on-premise и сочетание политик с поведенческим анализом.", 11.5, MUTED, line_height=1.15))
pages.append(("03_why_now.page", p))

# 04 — Solution and UI
p = base_page(4, "Решение", "AgentGate объединяет права, аудит и реакцию в одном контуре",
              "Специализированный слой между ИИ-агентами и корпоративными ресурсами.",
              "Источник: практика №3. Концепт консоли; значения на экране иллюстративные.")
e = p["elements"]
e.extend([
    text("value", 56, 142, 252, 72, "Каждый агент получает идентичность и профиль доступа.", 18, PRIMARY, True, "Georgia", line_height=1.15),
])
for i, (head, body) in enumerate((
    ("Минимальные привилегии", "Правила «агент — ресурс — действие»."),
    ("Проверка каждого запроса", "Разрешить, запретить или согласовать."),
    ("Понятный аудит", "Кто, что, к чему, по какому правилу."),
    ("Превентивная реакция", "Блокировка и отзыв прав при нарушении."),
)):
    yy = 230 + i * 53
    e.append(text(f"value-num-{i}", 56, yy, 30, 24, f"0{i+1}", 14, ACCENT, True, "Georgia", wrap=False))
    e.append(text(f"value-head-{i}", 94, yy, 214, 21, head, 14, INK, True, wrap=False))
    e.append(text(f"value-body-{i}", 94, yy + 23, 214, 29, body, 11.5, MUTED, line_height=1.1))
e.extend([
    text("deployment", 56, 452, 252, 28, "On-premise  •  REST API  •  SIEM", 11.5, PRIMARY, True, align=("center", "middle")),
    image("console", 342, 137, 562, 316, "media/agentgate_console.png", "contain", LINE),
    text("console-caption", 342, 458, 562, 20, "Концепт консоли инженера ИБ: карта взаимодействий, инциденты, политики и согласования.", 10, MUTED, align=("center", "top")),
])
pages.append(("04_solution.page", p))

# 05 — Architecture
p = base_page(5, "Архитектура", "Каждый запрос проходит проверку до обращения к ресурсу",
              "Целевая логика MVP: единый шлюз, явные решения и журналирование каждого обращения.",
              "Источник: практики №3 и №5. Разработка модулей и BPMN — планируемые работы.")
e = p["elements"]
e.extend([
    rect("trust-boundary", 318, 130, 316, 264, None, MUTED, 1, "dash"),
    text("trust-label", 334, 136, 284, 18, "КОНТУР ЗАКАЗЧИКА  •  ON-PREMISE", 9, MUTED, True, letter_spacing=1.1, align=("center", "top"), wrap=False),
    text("agents-label", 56, 137, 200, 20, "ИИ-АГЕНТЫ", 10, MUTED, True, letter_spacing=1.2),
    text("resources-label", 734, 137, 170, 20, "РЕСУРСЫ", 10, MUTED, True, letter_spacing=1.2),
])
for i, (name, yy) in enumerate((("support-bot", 174), ("analytics-agent", 254), ("RPA-agent", 334))):
    add_node(e, f"agent-{i}", 56, yy, 186, 58, name, "зарегистрированный субъект", MUTED, PAPER, 12, "fas:robot")
    e.append(arrow(f"agent-flow-{i}", 246, yy + 29, 92, 1, PRIMARY, 1.5))
add_node(e, "gateway", 354, 166, 244, 174, "AgentGate", "Шлюз контроля обращений", PRIMARY, "$lightPrimary", 20, "fas:shield-halved")
e.extend([
    hline("gateway-rule-1", 374, 229, 204, PRIMARY, 0.8),
    text("gateway-modules", 374, 241, 204, 80,
         "01  Реестр идентичностей\n02  Политика доступа\n03  Журнал и анализ аномалий", 12, INK, line_height=1.35),
    text("decision-label", 362, 350, 228, 24, "ALLOW  /  DENY  /  APPROVAL", 11, PRIMARY, True, align=("center", "middle"), wrap=False),
])
for i, (name, yy, ic) in enumerate((("API и сервисы", 174, "fas:plug"), ("Базы данных", 254, "fas:database"), ("Файловые хранилища", 334, "fas:file-lines"))):
    e.append(arrow(f"resource-flow-{i}", 602, yy + 29, 108, 1, PRIMARY, 1.8))
    add_node(e, f"resource-{i}", 718, yy, 186, 58, name, "доступ по политике", PRIMARY, PAPER, 12, ic)
e.append(arrow("siem-flow", 598, 342, 110, 76, MUTED, 1.2, "dash", "0,0 110,76"))
add_node(e, "siem", 708, 414, 196, 54, "SIEM", "syslog / CEF / webhook", MUTED, PAPER, 12, "fas:arrow-right-arrow-left")
e.append(arrow("console-flow", 476, 344, 1, 66, ACCENT, 1.5, "dash", "0,0 0,66"))
add_node(e, "console", 354, 414, 244, 54, "Консоль инженера ИБ", "инцидент • отзыв прав • отчёт", ACCENT, "$lightAccent", 12, "fas:user-shield")
e.append(text("latency", 56, 426, 250, 42, "Цели реакции:\nобнаружение ≤ 60 с  •  блокировка ≤ 30 с", 11.5, MUTED, line_height=1.25))
pages.append(("05_architecture.page", p))

# 06 — MVP
p = base_page(6, "MVP", "MVP замыкает полный цикл контроля",
              "Всё, что не проверяет ключевую гипотезу, отложено до результатов пилота.",
              "Источник: практика №3. Функции — область версии 1.0, а не подтверждённая реализация.")
e = p["elements"]
features = [
    ("01", "Реестр агентов", "Идентификатор, владелец, тип и профиль прав."),
    ("02", "Политики доступа", "Минимальные привилегии и шаблоны."),
    ("03", "Шлюз обращений", "Allow / deny / approval для API, БД и файлов."),
    ("04", "Журнал действий", "Запись с защитой от изменения."),
    ("05", "Обнаружение аномалий", "Правила и простая поведенческая базовая линия."),
    ("06", "Автоблокировка", "Остановка действия, отзыв токена, уведомление."),
    ("07", "Консоль инженера ИБ", "Агенты, инциденты, отчёты и согласования."),
    ("08", "Экспорт в SIEM", "syslog / CEF или webhook; минимум одна интеграция."),
]
for i, (num, head, body) in enumerate(features):
    col = 0 if i < 4 else 1
    row = i if i < 4 else i - 4
    x = 56 + col * 300
    y = 148 + row * 76
    e.append(text(f"feature-num-{i}", x, y, 34, 25, num, 16, ACCENT, True, "Georgia", wrap=False))
    e.append(text(f"feature-head-{i}", x + 40, y, 250, 23, head, 14.5, INK, True, wrap=False))
    e.append(text(f"feature-body-{i}", x + 40, y + 27, 246, 39, body, 11.5, MUTED, line_height=1.15))
    if row < 3:
        e.append(hline(f"feature-rule-{i}", x + 40, y + 64, 246, LINE, 0.7))
e.extend([
    vline("mvp-divider", 650, 148, 292, ACCENT, 2),
    text("outside-title", 682, 145, 222, 28, "За границей MVP", 18, INK, True, "Georgia"),
    text("outside-list", 682, 190, 222, 194,
         "—  глубокие ML-детекторы\n\n—  поиск «теневых» агентов\n\n—  мультитенантный SaaS и биллинг\n\n—  полный набор IAM/PAM-коннекторов\n\n—  сертификация до пилота", 12, MUTED, line_height=1.15),
    rect("hypothesis-band", 56, 453, 848, 30, "$lightPrimary"),
    text("hypothesis", 70, 457, 820, 22, "Проверка гипотезы: 10–15 интервью → 1–2 пилота → решение о развитии или изменении продукта.", 12, PRIMARY, True, align=("center", "middle")),
])
pages.append(("06_mvp.page", p))

# 07 — Market
statista = "https://www.statista.com/topics/7335/information-security-and-cyber-crime-in-russia/"
p = base_page(7, "Рынок", "Вход — через регулируемые отрасли и развёртывание в контуре клиента",
              "Широкий рынок ИБ дан для контекста; денежная оценка ниши AI Security требует отдельного исследования.",
              f'Источники: <a href="{statista}">Statista, прогноз расходов на ИБ в РФ на 2025 г.</a>; финансовая модель AgentGate.')
e = p["elements"]
e.extend([
    text("tam-label", 56, 140, 250, 20, "TAM  /  ШИРОКИЙ КОНТЕКСТ", 10, MUTED, True, letter_spacing=1.1),
    text("tam-value", 56, 169, 260, 58, "132 млрд ₽", 38, PRIMARY, True, "Georgia", wrap=False),
    text("tam-description", 56, 230, 262, 68, "Прогноз расходов конечных пользователей на решения ИБ в России на 2025 г. Это не объём рынка контроля ИИ-агентов.", 12.5, MUTED, line_height=1.2),
    arrow("market-arrow-1", 326, 215, 64, 1, MUTED, 1.5),
    text("sam-label", 404, 140, 230, 20, "SAM  /  НАЧАЛЬНЫЙ СЕГМЕНТ", 10, MUTED, True, letter_spacing=1.1),
    text("sam-title", 404, 174, 226, 50, "Средний и крупный\nбизнес с ИИ-агентами", 20, INK, True, "Georgia", line_height=1.1),
    text("sam-description", 404, 239, 226, 82, "Финансы и финтех\nТелеком и крупный ритейл\nПромышленность и ИТ\nOn-premise, критичные API и данные", 12.5, INK, line_height=1.3),
    text("sam-note", 404, 332, 226, 36, "Численная оценка — после обследования целевых организаций.", 11, ACCENT, True, line_height=1.15),
    arrow("market-arrow-2", 640, 215, 54, 1, MUTED, 1.5),
    text("som-label", 710, 140, 194, 20, "SOM  /  СЦЕНАРИЙ ГОДА 5", 10, MUTED, True, letter_spacing=1.1),
    text("som-value", 710, 172, 194, 54, "20 клиентов", 29, ACCENT, True, "Georgia", wrap=False),
    text("som-revenue", 710, 236, 194, 40, "41,6 млн ₽", 24, PRIMARY, True, "Georgia", wrap=False),
    text("som-description", 710, 280, 194, 64, "Выручка года 5 в учебной модели: 2 → 20 активных клиентов за пятилетний период.", 12, MUTED, line_height=1.2),
    hline("market-rule", 56, 390, 848, LINE, 1),
    text("early-label", 56, 410, 184, 20, "ПРОФИЛЬ РАННЕГО КЛИЕНТА", 9.5, ACCENT, True, letter_spacing=1.1),
    text("early-text", 250, 407, 654, 56,
         "Агенты уже работают с критичными ресурсами; CISO отвечает за риск; службе ИБ нужны доказуемый аудит, минимальные привилегии и интеграция с действующим SIEM.",
         14, INK, line_height=1.25),
])
pages.append(("07_market.page", p))

# 08 — Business model
p = base_page(8, "Бизнес-модель", "Основной доход — годовая подписка за управляемых агентов",
              "Цены — коммерческие гипотезы; окончательная модель проверяется на пилоте.",
              "Источники: Lean Canvas и финансовая модель AgentGate, практики №3–4.")
e = p["elements"]
e.extend([
    text("price-label", 56, 142, 300, 20, "БАЗОВАЯ ПОДПИСКА", 10, MUTED, True, letter_spacing=1.2),
    text("price-value", 56, 170, 300, 56, "1,6 млн ₽ / год", 34, PRIMARY, True, "Georgia", wrap=False),
    text("price-note", 56, 228, 350, 40, "Гипотеза для организации; тарификация зависит от числа управляемых агентов.", 13, MUTED, line_height=1.2),
    hline("price-rule", 56, 284, 480, LINE, 1),
    text("setup-value", 56, 306, 230, 42, "+ 450 тыс. ₽", 26, ACCENT, True, "Georgia", wrap=False),
    text("setup-note", 292, 309, 244, 40, "разовое внедрение\nи интеграция", 13, INK, line_height=1.2),
    text("additional", 56, 374, 480, 54, "Дополнительные потоки: поддержка по SLA и отраслевые пакеты политик. Цены определяются после пилота.", 13, MUTED, line_height=1.2),
    rect("formula-band", 56, 444, 480, 36, "$lightPrimary"),
    text("formula", 70, 450, 452, 24, "Логика: управляемые агенты × тариф + внедрение", 12.5, PRIMARY, True, align=("center", "middle")),
    vline("channels-axis", 586, 145, 292, ACCENT, 2),
    text("channels-title", 618, 140, 286, 28, "Каналы выхода", 20, INK, True, "Georgia"),
])
for i, (head, body) in enumerate((
    ("Прямые продажи", "Служба ИБ и CISO; демонстрация сценариев риска."),
    ("Пилоты", "1–2 компании; измерение KPI до масштабирования."),
    ("Партнёры", "Интеграторы и MSSP для внедрения и поддержки."),
    ("Профессиональное сообщество", "Конференции ИБ, вебинары и отраслевые материалы."),
)):
    yy = 188 + i * 64
    e.append(text(f"channel-num-{i}", 618, yy, 34, 24, f"0{i+1}", 14, ACCENT, True, "Georgia", wrap=False))
    e.append(text(f"channel-head-{i}", 658, yy, 246, 21, head, 14, INK, True, wrap=False))
    e.append(text(f"channel-body-{i}", 658, yy + 24, 246, 35, body, 11.5, MUTED, line_height=1.12))
pages.append(("08_business_model.page", p))

# 09 — Competition
p = base_page(9, "Конкуренция", "Учебная модель ставит AgentGate выше по интегральному индексу",
              "Фактическое преимущество ещё предстоит подтвердить испытаниями, пилотом и коммерческими условиями.",
              "Источники: практики №2 и №4. Баллы, цены альтернатив и индексы — учебные сценарные оценки.")
e = p["elements"]
e.extend([
    text("index-label", 56, 140, 488, 22, "ИНТЕГРАЛЬНЫЙ ИНДЕКС КОНКУРЕНТОСПОСОБНОСТИ", 10, MUTED, True, letter_spacing=1.05),
])
for i, (name, value, color) in enumerate((("AgentGate", 0.939, PRIMARY), ("IAM/PAM + SIEM", 0.875, "$mutedLight"), ("API Gateway + скрипты", 0.778, "$lineDark"))):
    yy = 182 + i * 60
    e.append(text(f"competitor-{i}", 56, yy, 190, 22, name, 13, INK, i == 0, wrap=False))
    e.append(rect(f"competitor-base-{i}", 250, yy + 4, 244, 14, "$line"))
    e.append(rect(f"competitor-bar-{i}", 250, yy + 4, 244 * value, 14, color))
    e.append(text(f"competitor-value-{i}", 504, yy, 54, 22, f"{value:.3f}".replace(".", ","), 13, color, True, align=("right", "top"), wrap=False))
rows = [
    ["Частный индекс", "AgentGate", "IAM/PAM\n+ SIEM", "API Gateway\n+ скрипты"],
    ["Функции", "0,973", "1,000", "0,659"],
    ["Предпочтения", "1,000", "0,762", "0,667"],
    ["Организация", "0,826", "1,000", "0,761"],
    ["Цена", "0,919", "0,703", "1,000"],
]
e.append(table("partials", 56, 365, 502, 105, rows, [0.38, 0.20, 0.21, 0.21], [0.24, 0.19, 0.19, 0.19, 0.19], 10.5))
e.extend([
    vline("porter-axis", 606, 143, 316, ACCENT, 2),
    text("porter-title", 636, 140, 268, 26, "Давление по пяти силам", 19, INK, True, "Georgia"),
])
for i, (name, value) in enumerate((("Товары-заменители", 12), ("Власть покупателей", 11), ("Текущая конкуренция", 10), ("Новые игроки", 8), ("Власть поставщиков", 4))):
    yy = 188 + i * 43
    e.append(text(f"porter-name-{i}", 636, yy, 168, 20, name, 11.5, INK, wrap=False))
    e.append(rect(f"porter-base-{i}", 806, yy + 4, 70, 9, "$line"))
    e.append(rect(f"porter-bar-{i}", 806, yy + 4, 70 * value / 12, 9, ACCENT if i < 3 else "$mutedLight"))
    e.append(text(f"porter-value-{i}", 878, yy, 26, 20, str(value), 11.5, ACCENT if i < 3 else MUTED, True, align=("right", "top"), wrap=False))
e.extend([
    hline("porter-rule", 636, 414, 268, LINE, 0.8),
    text("porter-response", 636, 428, 268, 48, "Ответ: специализация на агенте как субъекте доступа + встраивание в действующий SIEM, а не замена всей ИБ-инфраструктуры.", 11.5, PRIMARY, True, line_height=1.15),
])
pages.append(("09_competition.page", p))

# 10 — Metrics
p = base_page(10, "Метрики", "Пилот проверяет шесть измеримых целей",
              "Показатели сформулированы как критерии приёмки MVP, а не как достигнутые результаты.",
              "Источник: SMART-цель и практика №3. Фактических результатов пилота в исходных материалах нет.")
e = p["elements"]
e.extend([
    text("big-target-label", 56, 146, 250, 22, "КЛЮЧЕВОЙ ЭФФЕКТ ПИЛОТА", 10, MUTED, True, letter_spacing=1.1),
    text("big-target", 56, 186, 270, 82, "−80%", 66, ACCENT, True, "Georgia", wrap=False),
    text("big-target-text", 56, 274, 254, 74, "неконтролируемых обращений\nк корпоративным ресурсам\nпосле внедрения", 17, INK, line_height=1.25),
    hline("target-rule", 56, 372, 254, ACCENT, 2),
    text("measurement", 56, 392, 254, 68, "Метод: сравнение базовой линии и пилотного периода на одном согласованном наборе агентов и ресурсов.", 12.5, MUTED, line_height=1.2),
])
rows = [
    ["Метрика", "Цель", "Как измерять"],
    ["Охват агентов", "≥95%", "Реестр / подключённые агенты"],
    ["Политики критичных ресурсов", "100%", "Ресурсы с политикой / все критичные"],
    ["Журналирование действий", "≥95%", "Записанные / все обращения"],
    ["Обнаружение аномалии", "≤60 с", "От события до сигнала"],
    ["Блокировка нарушения", "≤30 с", "От выявления до отзыва доступа"],
]
e.append(table("kpi-table", 354, 145, 550, 302, rows, [0.39, 0.14, 0.47], [0.14, 0.172, 0.172, 0.172, 0.172, 0.172], 12))
e.extend([
    rect("status-band", 354, 458, 550, 24, "$lightAccent"),
    text("status-text", 366, 460, 526, 20, "СТАТУС: ЦЕЛИ ПИЛОТА  •  ПОДТВЕРЖДЕНИЕ ПРЕДСТОИТ", 10, ACCENT, True, align=("center", "middle"), letter_spacing=0.7),
])
pages.append(("10_metrics.page", p))

# 11 — Economics
p = base_page(11, "Экономика", "Стартовая смета — 17,51 млн ₽; основная статья — разработка",
              "Стоимость создания продукта и стоимость владения одной клиентской инсталляцией показаны отдельно.",
              "Источник: практика №4. COCOMO II, цены, налоги, ставки и сметы — учебные предположения, без НДС.")
e = p["elements"]
e.extend([
    text("capex-label", 56, 141, 430, 20, "CAPEX РАЗРАБОТЧИКА  /  СОЗДАНИЕ + ПИЛОТ", 10, MUTED, True, letter_spacing=1.1),
    text("capex-value", 56, 169, 430, 54, "17,508 млн ₽", 36, PRIMARY, True, "Georgia", wrap=False),
])
parts = [("Разработка и внедрение", 15.608489, PRIMARY), ("Инфраструктура", 0.850, "$mutedLight"), ("Аудит", 0.600, ACCENT), ("Обучение", 0.450, "$lineDark")]
xx = 56
for i, (name, value, color) in enumerate(parts):
    ww = 470 * value / 17.508489
    e.append(rect(f"capex-part-{i}", xx, 241, ww, 22, color))
    xx += ww
for i, (name, value, color) in enumerate(parts):
    yy = 282 + i * 33
    e.append(rect(f"capex-key-{i}", 56, yy + 4, 10, 10, color))
    e.append(text(f"capex-name-{i}", 76, yy, 244, 20, name, 11.5, INK, wrap=False))
    e.append(text(f"capex-number-{i}", 328, yy, 120, 20, f"{value:.3f}".replace(".", ",") + " млн ₽", 11.5, color, True, align=("right", "top"), wrap=False))
    e.append(text(f"capex-share-{i}", 456, yy, 70, 20, f"{value/17.508489*100:.1f}%".replace(".", ","), 11, MUTED, align=("right", "top"), wrap=False))
e.extend([
    hline("cocomo-rule", 56, 423, 470, LINE, 1),
    text("cocomo", 56, 438, 470, 40, "COCOMO II: SIZE = 8 KSLOC  •  31,02 чел.-мес.  •  около 6,20 мес. для 5 разработчиков — оценка требует проверки.", 11.5, MUTED, line_height=1.2),
    vline("economics-divider", 566, 143, 320, ACCENT, 2),
    text("developer-label", 598, 141, 306, 20, "ЭКСПЛУАТАЦИЯ РАЗРАБОТЧИКА", 10, MUTED, True, letter_spacing=1.1),
    text("opex", 598, 171, 150, 46, "4,683", 29, PRIMARY, True, "Georgia", wrap=False),
    text("opex-label", 742, 177, 162, 40, "млн ₽ — OPEX\nпервого года", 12, INK, line_height=1.15),
    text("tco-dev", 598, 230, 150, 46, "32,270", 29, PRIMARY, True, "Georgia", wrap=False),
    text("tco-dev-label", 742, 236, 162, 40, "млн ₽ — TCO\nза 3 года", 12, INK, line_height=1.15),
    hline("client-rule", 598, 297, 306, LINE, 1),
    text("client-label", 598, 315, 306, 20, "ОДНА КЛИЕНТСКАЯ ИНСТАЛЛЯЦИЯ", 10, MUTED, True, letter_spacing=1.0),
    text("client-tco", 598, 345, 150, 46, "6,964", 29, ACCENT, True, "Georgia", wrap=False),
    text("client-tco-label", 742, 351, 162, 40, "млн ₽ — TCO\nклиента за 3 года", 12, INK, line_height=1.15),
    text("client-alternatives", 598, 410, 306, 54, "Для сравнения в учебной модели:\nIAM/PAM + SIEM — 9,100 млн ₽\nAPI Gateway + скрипты — 6,400 млн ₽", 11.5, MUTED, line_height=1.25),
])
pages.append(("11_economics.page", p))

# 12 — Financial forecast
p = base_page(12, "Финансовый прогноз", "В базовом сценарии проект окупается на пятом году",
              "Накопленный дисконтированный денежный поток, млн ₽; ставка дисконтирования — 20%.",
              "Источник: практика №4. Учебный коммерческий сценарий; показатели не являются доказанной доходностью.")
e = p["elements"]
chart = {
    "elementId": "dcf-chart",
    "elementType": "chart",
    "bounds": [48, 142, 574, 310],
    "data": {
        "cols": ["Год", "Накопленный DCF"],
        "rows": [["0", -17.508], ["1", -19.152], ["2", -17.133], ["3", -11.389], ["4", -2.042], ["5", 10.662]],
    },
    "series": [{
        "type": "line",
        "encode": {"x": "Год", "y": "Накопленный DCF"},
        "name": "Накопленный DCF",
        "lineColor": PRIMARY,
        "width": 3,
        "marker": {"shape": "circle", "size": 7, "fill": PRIMARY},
        "dataLabels": {"show": True, "fontSize": 10, "color": INK, "numberFormat": "0.0"},
    }],
    "xAxis": {"type": "category", "label": {"fontSize": 11, "color": MUTED}, "axisLine": {"color": MUTED, "width": 1}, "gridLine": False},
    "yAxis": {"min": -25, "max": 15, "label": {"fontSize": 10, "color": MUTED, "numberFormat": "0"}, "axisLine": False, "gridLine": {"color": LINE, "width": 0.8}},
    "legend": False,
    "fontFamily": "Arial",
}
e.append(chart)
e.extend([
    vline("finance-axis", 648, 147, 293, ACCENT, 2),
    text("npv-label", 678, 143, 226, 18, "NPV", 10, MUTED, True, letter_spacing=1.2),
    text("npv", 678, 165, 226, 42, "10,662 млн ₽", 27, PRIMARY, True, "Georgia", wrap=False),
    hline("finance-rule-1", 678, 217, 226, LINE, 0.8),
    text("irr-label", 678, 234, 92, 18, "IRR", 10, MUTED, True, letter_spacing=1.2),
    text("irr", 678, 254, 92, 34, "34,17%", 22, PRIMARY, True, "Georgia", wrap=False),
    text("dpp-label", 786, 234, 118, 18, "DPP", 10, MUTED, True, letter_spacing=1.2),
    text("dpp", 786, 254, 118, 34, "4,16 года", 22, ACCENT, True, "Georgia", wrap=False),
    hline("finance-rule-2", 678, 302, 226, LINE, 0.8),
    text("pi-label", 678, 319, 92, 18, "PI", 10, MUTED, True, letter_spacing=1.2),
    text("pi", 678, 339, 92, 34, "1,609", 22, PRIMARY, True, "Georgia", wrap=False),
    text("clients-label", 786, 319, 118, 18, "ГОД 5", 10, MUTED, True, letter_spacing=1.2),
    text("clients", 786, 339, 118, 34, "20 клиентов", 17, PRIMARY, True, "Georgia", wrap=False),
    text("assumptions", 678, 394, 226, 64, "Новые клиенты: 2, 3, 4, 5, 6\nВыручка года 5: 41,596 млн ₽\nГоризонт: 5 лет после инвестиций", 11.5, MUTED, line_height=1.25),
    text("chart-note", 56, 461, 566, 20, "Точка перехода накопленного DCF через ноль — между годами 4 и 5.", 10.5, MUTED, align=("center", "top")),
])
pages.append(("12_financials.page", p))

# 13 — Plan
p = base_page(13, "План", "Аналитическая база готова; следующий этап — разработка и пилот",
              "Семь этапов WBS сохранены; статусы отражают фактическое содержание исходных документов.",
              "Источник: практика №5. Разработка модулей, BPMN и пилот обозначены как планируемые работы.")
e = p["elements"]
stages = [
    ("01", "Идея и цели", "Проблема, аудитория, SMART и KPI", "ГОТОВО", PRIMARY),
    ("02", "Анализ среды", "PEST и пять сил Портера", "ГОТОВО", PRIMARY),
    ("03", "Концепция и MVP", "Концепция готова; разработка — впереди", "ЧАСТИЧНО", ACCENT),
    ("04", "Экономика", "COCOMO II, CAPEX/OPEX/TCO, DCF", "ГОТОВО", PRIMARY),
    ("05", "План и роли", "Приоритеты, WBS и RACI", "ГОТОВО", PRIMARY),
    ("06", "Бизнес-процессы", "BPMN регистрации, доступа и инцидентов", "ПЛАН", MUTED),
    ("07", "Пилот и Demo Day", "Стенд, испытания, KPI и презентация", "ПЛАН", MUTED),
]
for i, (num, name, body, status, color) in enumerate(stages):
    yy = 140 + i * 43
    e.append(text(f"stage-num-{i}", 56, yy, 38, 25, num, 15, color, True, "Georgia", wrap=False))
    e.append(text(f"stage-name-{i}", 104, yy, 216, 22, name, 14, INK, True, wrap=False))
    e.append(text(f"stage-body-{i}", 324, yy, 406, 24, body, 11.5, MUTED, wrap=False))
    e.append(text(f"stage-status-{i}", 766, yy, 138, 20, status, 10, color, True, align=("right", "top"), letter_spacing=1.0, wrap=False))
    e.append(hline(f"stage-rule-{i}", 104, yy + 31, 800, LINE, 0.7))
e.extend([
    rect("next-band", 56, 451, 848, 31, PRIMARY),
    text("next", 70, 456, 820, 22, "Ближайшие контрольные точки: работающий шлюз → негативные и нагрузочные тесты → 1–2 пилота с измерением KPI.", 12, WHITE, True, align=("center", "middle")),
])
pages.append(("13_plan.page", p))

# 14 — Team
p = base_page(14, "Команда", "RACI закрепляет ответственность за каждым пакетом работ",
              "Команда покрывает архитектуру, разработку, испытания, внедрение и документацию.",
              "Источники: смета и RACI, практики №4–5. A — ответственный, R — исполнитель, C — консультируемый, I — информируемый.")
e = p["elements"]
e.extend([
    text("team-1", 56, 146, 380, 32, "Лебедев", 24, PRIMARY, True, "Georgia"),
    text("team-1-roles", 56, 184, 380, 64, "Архитектура и проектирование\nНагрузочное тестирование\nВнедрение", 14, INK, line_height=1.35),
    hline("team-rule", 56, 264, 370, LINE, 1),
    text("team-2", 56, 286, 380, 32, "Миронов", 24, PRIMARY, True, "Georgia"),
    text("team-2-roles", 56, 324, 380, 64, "Разработка\nТестирование (QA)\nТехническая документация", 14, INK, line_height=1.35),
    rect("raci-rule-band", 56, 421, 370, 48, "$lightPrimary"),
    text("raci-rule", 70, 429, 342, 32, "Правило RACI: для каждого пакета один A и минимум один R.", 12.5, PRIMARY, True, align=("center", "middle")),
])
rows = [
    ["Пакет", "АРХ", "РАЗ", "QA", "НАГ", "ВНД", "ДОК"],
    ["Архитектура", "A/R", "C", "C", "I", "I", "I"],
    ["Шлюз и политики", "A", "R", "C", "C", "C", "I"],
    ["Тесты доступа", "C", "C", "A/R", "I", "I", "I"],
    ["Нагрузка и реакция", "I", "C", "C", "A/R", "I", "I"],
    ["Пилот и KPI", "C", "I", "C", "C", "A/R", "I"],
    ["Документация", "C", "I", "I", "I", "C", "A/R"],
]
e.append(table("raci-table", 462, 146, 442, 302, rows, [0.34, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11], None, 11))
e.append(text("raci-caption", 462, 459, 442, 20, "Фрагмент матрицы для ключевых пакетов работ.", 10, MUTED, align=("center", "top")))
pages.append(("14_team.page", p))

# 15 — Ask
p = base_page(15, "Запрос", "Для перехода к пилоту нужны 17,51 млн ₽ и три контрольные точки",
              "Запрос сформулирован по учебной смете; финансирование раскрывается только после уточнения допущений.",
              "Источник: практика №4. Готовность к коммерциализации 0,571 — учебная экспертная оценка, опрос не проводился.")
e = p["elements"]
e.extend([
    text("ask-label", 56, 144, 320, 20, "ОБЩИЙ ЗАПРОС", 10, MUTED, True, letter_spacing=1.2),
    text("ask-value", 56, 174, 340, 58, "17,51 млн ₽", 40, PRIMARY, True, "Georgia", wrap=False),
    text("ask-note", 56, 237, 330, 46, "Создание MVP, пилотная инфраструктура, обучение и независимый аудит.", 13, MUTED, line_height=1.2),
])
for i, (name, value, share) in enumerate((("Разработка и внедрение", "15,608 млн ₽", "89,1%"), ("Инфраструктура", "0,850 млн ₽", "4,9%"), ("Независимый аудит", "0,600 млн ₽", "3,4%"), ("Обучение", "0,450 млн ₽", "2,6%"))):
    yy = 305 + i * 35
    e.append(text(f"ask-part-{i}", 56, yy, 186, 20, name, 11.5, INK, wrap=False))
    e.append(text(f"ask-part-value-{i}", 246, yy, 116, 20, value, 11.5, PRIMARY, True, align=("right", "top"), wrap=False))
    e.append(text(f"ask-part-share-{i}", 366, yy, 44, 20, share, 10.5, MUTED, align=("right", "top"), wrap=False))
e.extend([
    hline("readiness-rule", 56, 456, 354, LINE, 1),
    text("readiness", 56, 466, 354, 20, "Готовность: 0,571 / 1 — требует доработки", 11, ACCENT, True, align=("center", "top")),
    vline("gates-axis", 458, 144, 314, ACCENT, 2),
])
for i, (head, body) in enumerate((
    ("MVP", "Реестр, политики, шлюз, журнал, консоль и SIEM; зафиксировать объём и трудоёмкость."),
    ("Испытания", "Функциональные, негативные, нагрузочные и атакующие сценарии; аудит безопасности."),
    ("Пилот", "1–2 компании; подтвердить KPI, спрос, тарифы, стоимость владения и условия поддержки."),
)):
    yy = 143 + i * 105
    e.append(text(f"gate-num-{i}", 492, yy, 46, 36, f"0{i+1}", 24, ACCENT, True, "Georgia", wrap=False))
    e.append(text(f"gate-head-{i}", 548, yy, 356, 28, head, 19, INK, True, "Georgia"))
    e.append(text(f"gate-body-{i}", 548, yy + 34, 356, 54, body, 12.5, MUTED, line_height=1.2))
    if i < 2:
        e.append(hline(f"gate-rule-{i}", 548, yy + 91, 356, LINE, 0.8))
e.append(text("gate-decision", 492, 455, 412, 26, "Масштабирование — только после прохождения трёх точек.", 12, PRIMARY, True, align=("center", "middle")))
pages.append(("15_ask.page", p))

# 16 — Final
e = [
    rect("accent-spine", 0, 0, 18, H, ACCENT),
    text("final-kicker", 64, 50, 600, 22, "AGENTGATE  /  ИТОГ", 10, "$light", True, letter_spacing=2.0, wrap=False),
    text("final-title", 64, 102, 800, 106, "Управляемый агент — это", 38, WHITE, True, "Georgia"),
]
terms = [("ИДЕНТИЧНОСТЬ", 64, 224, 180), ("МИНИМАЛЬНЫЕ ПРАВА", 282, 224, 210), ("АУДИТ", 542, 224, 120), ("РЕАКЦИЯ", 714, 224, 150)]
for i, (label, x, y, w) in enumerate(terms):
    e.append(text(f"term-{i}", x, y, w, 56, label, 16 if i != 1 else 14, WHITE, True, align=("left", "middle"), line_height=1.1))
    e.append(hline(f"term-rule-{i}", x, y + 63, w, ACCENT if i == 3 else "$light", 2))
    if i < 3:
        e.append(text(f"plus-{i}", x + w + 8, y + 8, 28, 34, "+", 25, ACCENT, True, "Georgia", align=("center", "middle"), wrap=False))
e.extend([
    text("final-decision", 64, 342, 792, 66,
         "Следующее решение: начать разработку MVP и пилотную проверку.\nМасштабирование — после подтверждения KPI и экономики.",
         20, WHITE, False, "Georgia", line_height=1.3),
    hline("final-rule", 64, 440, 792, "$light", 0.8),
    text("final-team", 64, 458, 520, 22, "Проектная команда: Лебедев / Миронов", 12, "$light"),
    text("final-page", 774, 458, 82, 22, "16 / 17", 10, "$light", align=("right", "top"), wrap=False),
])
pages.append(("16_final.page", {"pageType": "final", "background": fill(PRIMARY), "elements": e}))

# 17 — Sources
p = base_page(17, "Приложение", "Источники и статус данных",
              "В презентации разделены внешние факты, проектные цели, учебные оценки и планируемые работы.",
              "Материалы проекта AgentGate: практики №1–5; курс В. А. Оганяна, лекции №1–8.")
e = p["elements"]
left = f"""
<p><strong>Внешние источники</strong></p>
<p style="margin-top:10px">1. <a href="{mck}">McKinsey. The state of AI: How organizations are rewiring to capture value</a>. 12.03.2025.</p>
<p style="margin-top:8px">2. <a href="{gartner}">Gartner. Over 40% of Agentic AI Projects Will Be Canceled by End of 2027</a>. 25.06.2025.</p>
<p style="margin-top:8px">3. <a href="{statista}">Statista. Information security and cyber crime in Russia</a>. Прогноз расходов на 2025 г.</p>
<p style="margin-top:8px">4. <a href="https://genai.owasp.org/llmrisk/llm062025-excessive-agency/">OWASP GenAI Security Project. LLM06:2025 Excessive Agency</a>.</p>
<p style="margin-top:8px">5. <a href="https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-ai-rmf-10">NIST. Artificial Intelligence Risk Management Framework 1.0</a>.</p>
"""
right = """
<p><strong>Границы интерпретации</strong></p>
<p style="margin-top:10px">— 78% относится к использованию ИИ в целом в 2024 г., а не к доле защищённых ИИ-агентов.</p>
<p style="margin-top:8px">— 132 млрд ₽ — широкий рынок ИБ России, не денежная оценка ниши AgentGate.</p>
<p style="margin-top:8px">— KPI 95% / 60 с / 30 с / −80% — цели пилота, а не фактические результаты.</p>
<p style="margin-top:8px">— Индексы конкурентоспособности, цены, экспертные баллы, CAPEX/OPEX, NPV и IRR — учебные сценарии.</p>
<p style="margin-top:8px">— Консоль — концепт; разработка модулей, BPMN и пилот — планируемые работы.</p>
"""
e.extend([
    text("sources-left", 56, 143, 410, 302, left, 11.5, INK, line_height=1.18),
    vline("sources-divider", 492, 145, 302, ACCENT, 2),
    text("sources-right", 524, 143, 380, 316, right, 11.5, INK, line_height=1.18),
    hline("sources-rule", 56, 464, 848, LINE, 0.8),
    text("sources-note", 56, 472, 848, 18, "Для инвестиционного решения требуются пилот, подтверждённые коммерческие предложения, штатное расписание, налоги и обоснование ставки дисконтирования.", 10, MUTED, align=("center", "top")),
])
pages.append(("17_sources.page", p))

main = {
    "version": "v2",
    "title": "AgentGate — итоговая презентация проекта",
    "size": [W, H],
    "theme": {
        "colors": {
            "bg": "#F5F2EB",
            "paper": "#FBFAF7",
            "ink": "#172629",
            "primary": "#234E49",
            "accent": "#B6533F",
            "muted": "#697270",
            "mutedLight": "#94A29E",
            "line": "#D9D4CA",
            "lineDark": "#B8B4AA",
            "light": "#C8D6D1",
            "lightPrimary": "#E1EAE5",
            "lightAccent": "#F0DFD7",
            "white": "#FFFFFF",
        },
        "textStyles": {
            "body": {"fontSize": 14, "fontFamily": "Arial", "color": INK, "lineHeight": 1.2},
            "title": {"fontSize": 30, "fontFamily": "Georgia", "color": INK, "bold": True},
        },
        "tableStyles": {
            "default": {
                "cellStyle": {
                    "fontFamily": "Arial",
                    "fontSize": 12,
                    "color": INK,
                    "lineHeight": 1.1,
                    "align": ["left", "middle"],
                    "border": [None, None, {"style": "solid", "width": 0.7, "color": LINE}, None],
                },
                "firstRowStyle": {
                    "bold": True,
                    "color": PRIMARY,
                    "fill": fill("$lightPrimary"),
                    "border": [None, None, {"style": "solid", "width": 1.2, "color": PRIMARY}, None],
                },
                "bodyStyles": [{"fill": fill(PAPER)}, {"fill": fill(BG)}],
                "rowOverColumn": True,
            }
        },
    },
    "pages": [f"pages/{name}" for name, _ in pages],
}

(OUT / "AgentGate_Pitch.pptd").write_text(yaml.safe_dump(main, allow_unicode=True, sort_keys=False, width=120), encoding="utf-8")
for name, page in pages:
    (PAGES / name).write_text(yaml.safe_dump(page, allow_unicode=True, sort_keys=False, width=120), encoding="utf-8")

print(f"Created {OUT / 'AgentGate_Pitch.pptd'} with {len(pages)} pages")
