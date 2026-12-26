from __future__ import annotations

import textwrap

from engine.evaluator import Recommendation, forecast_opponent_move, recommend
from game.cards import full_card_name
from game.state import GameState


GREEN = "\033[92m"
BOLD = "\033[1m"
RESET = "\033[0m"
INNER_WIDTH = 60


def _paint(value: str, enabled: bool) -> str:
    return f"{GREEN}{BOLD}{value}{RESET}" if enabled else value


def _boxed_line(value: str = "", color: bool = False) -> list[str]:
    """Wrap plain text first, then color it so ANSI codes never break alignment."""
    chunks = textwrap.wrap(value, width=INNER_WIDTH, subsequent_indent="  ") or [""]
    result: list[str] = []
    for chunk in chunks:
        padding = max(0, INNER_WIDTH - len(chunk))
        visible = _paint(chunk, color)
        result.append(f"│ {visible}{' ' * padding} │")
    return result


def _player_name(player: str) -> str:
    return "ВЫ" if player == "you" else "СОПЕРНИК"


def _mode_name(state: GameState) -> str:
    return "ПОДКИДНОЙ" if state.variant == "throw" else "ПЕРЕВОДНОЙ"


def _recommendations(state: GameState) -> list[Recommendation]:
    return recommend(state) if state.current_player == "you" else []


def _format_recommendation(item: Recommendation) -> str:
    if item.action == "attack":
        return f"АТАКА — {full_card_name(item.card).upper()}"
    if item.action == "defend":
        return f"ЗАЩИТА — {full_card_name(item.card).upper()}"
    if item.action == "transfer":
        return f"ПЕРЕВОД — {full_card_name(item.card).upper()}"
    if item.action == "take":
        return "ВЗЯТЬ ВСЕ КАРТЫ СО СТОЛА"
    return "ЗАВЕРШИТЬ АТАКУ КОМАНДОЙ «БИТО»"


def _context_hint(state: GameState, primary: Recommendation | None) -> str:
    if state.phase == "defend" and state.defender == "you":
        if state.variant == "transfer":
            return "Ваш ответ: карта для защиты; «п карта» для перевода; «в» — взять стол."
        return "Ваш ответ: карта для защиты; «в» — взять стол."
    if state.phase == "defend" and state.defender == "opponent":
        if state.variant == "transfer":
            return "Введите точную карту защиты соперника; «п карта» — его перевод; «в» — он взял стол."
        return "Введите точную карту защиты соперника или «в», если он взял стол."
    if state.phase == "after_defense" and state.attacker == "you":
        if primary and primary.action == "pass":
            return "Введите «бито», чтобы закончить атаку и перейти к добору."
        return "Соперник отбился; можно подкинуть карту подходящего достоинства или ввести «бито»."
    if state.phase == "after_defense" and state.attacker == "opponent":
        return "Соперник может подкинуть карту или закончить атаку командой «бито»."
    if state.attacker == "you":
        return "Движок сам выполнит рекомендованную атаку."
    return "Дождитесь атаки соперника и введите его карту без команды."


def render_state(state: GameState, color: bool = False) -> str:
    """Render a compact dashboard with full-word recommendations and forecast."""
    recommendations = _recommendations(state)
    primary = recommendations[0] if recommendations else None
    message_lines = [line for line in state.last_message.splitlines() if line.strip()]

    lines = [
        "╭" + "─" * 62 + "╮",
        *_boxed_line(f"DURAK ENGINE v0.1.11    Раунд {state.round_number}    {_mode_name(state)}"),
        "├" + "─" * 62 + "┤",
        *_boxed_line(f"Козырь: {state.trump_card}    Колода: {state.deck_count}/{state.deck_size}    Сброс: {len(state.discard)}"),
        *_boxed_line(f"Соперник: {state.opponent_count} карт    Известно в руке: {' '.join(map(str, state.opponent_known)) or '—'}"),
        *(_boxed_line(f"Соперник уже разыграл: {' '.join(map(str, state.opponent_played[-6:]))}") if state.opponent_played else []),
        *_boxed_line(f"ВАША РУКА ({len(state.your_hand)}): " + ("  ".join(map(str, state.your_hand)) if state.your_hand else "—")),
        "├" + "─" * 62 + "┤",
        *_boxed_line("СТОЛ:"),
    ]

    if not state.table:
        lines.extend(_boxed_line("  пусто"))
    else:
        for pair in state.table:
            defense = str(pair.defense) if pair.defense else "ожидается"
            lines.extend(_boxed_line(f"  {pair.attack}  →  {defense}"))

    lines.extend([
        "├" + "─" * 62 + "┤",
        *_boxed_line(f"ХОД: {_player_name(state.current_player)}    ФАЗА: {state.phase.upper()}"),
    ])

    # The latest engine recommendation is preserved in last_message after an
    # automatic move; highlight it even though the opponent now has the turn.
    has_logged_recommendation = False
    if message_lines:
        for message in message_lines:
            is_recommendation = message.startswith("РЕКОМЕНДАЦИЯ ENGINE:")
            if is_recommendation:
                has_logged_recommendation = True
            lines.extend(_boxed_line(message, color and is_recommendation))

    if primary is not None and not has_logged_recommendation:
        lines.extend(_boxed_line(f"РЕКОМЕНДАЦИЯ ENGINE: {_format_recommendation(primary)}", color=color))
        lines.extend(_boxed_line(primary.explanation))
    elif primary is None and state.current_player == "you" and not has_logged_recommendation:
        lines.extend(_boxed_line("РЕКОМЕНДАЦИЯ ENGINE: пока нет доступного хода."))

    forecast = forecast_opponent_move(state)
    if forecast:
        lines.extend(["├" + "─" * 62 + "┤", *_boxed_line(forecast)])

    lines.extend([
        "├" + "─" * 62 + "┤",
        *([] if ("ТРЕБУЕТСЯ ВАШ ВВОД" in state.last_message or "СЛЕДУЮЩЕЕ ДЕЙСТВИЕ:" in state.last_message) else _boxed_line(_context_hint(state, primary))),
        "╰" + "─" * 62 + "╯",
    ])
    return "\n".join(lines)


def render_recommendations(state: GameState) -> str:
    recommendations = _recommendations(state)
    if not recommendations:
        return forecast_opponent_move(state) or _context_hint(state, None)
    lines = ["АНАЛИЗ ENGINE"]
    for index, item in enumerate(recommendations):
        prefix = "ЛУЧШИЙ ХОД" if index == 0 else "АЛЬТЕРНАТИВА"
        lines.append(f"{prefix}: {_format_recommendation(item)}")
        lines.append(item.explanation)
    forecast = forecast_opponent_move(state)
    if forecast:
        lines.append(forecast)
    lines.append(
        "Модель учитывает вашу руку, карты на столе, сброс и раскрытые карты соперника. "
        "Неизвестные карты распределяются между рукой соперника и колодой вероятностно."
    )
    return "\n".join(lines)


def render_help() -> str:
    return """
КОМАНДЫ DURAK ENGINE v0.1.11

  карта       — атаковать или защититься; ввод зависит от текущей фазы
  п 6к        — перевести атаку картой 6к (в переводном режиме)
  в           — взять весь стол, когда вы защищаетесь
  бито        — после полной защиты вашей атаки закончить раунд;
                во время вашей защиты — выполнить лучшую полную автозащиту
  карты       — показать текущую позицию и прогноз соперника
  подсказка   — повторно выполнить вероятностный анализ
  помощь      — эта справка
  выход       — закрыть программу

Примеры:
  Соперник атаковал кб → введите кб.
  Вы защищаетесь 9п → введите 9п.
  Соперник перевёл 6п → введите п 6п.
  Соперник отбился, вы не хотите подкидывать → введите бито.
  Соперник взял карты → введите в.

Запись карт: 6/7/8/9/10/в/д/к/т + п/ч/б/к.
Например: тк — туз крести, кб — король бубен, 9п — девятка пик.
""".strip()
