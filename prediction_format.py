from __future__ import annotations


def confidence_level(score: float, action: str, ml_prob_up: float | None) -> str:
    if action == "HOLD":
        return "N/A"
    if action == "BUY" and ml_prob_up is not None and ml_prob_up >= 0.65:
        score = min(1.0, score + 0.1)
    elif action == "SELL" and ml_prob_up is not None and ml_prob_up <= 0.35:
        score = min(1.0, score + 0.1)
    if score >= 0.85:
        return "🟢 Alta"
    if score >= 0.7:
        return "🟡 Media-alta"
    if score >= 0.55:
        return "🟠 Media"
    return "🔴 Baja"


def _interval_label(interval: str) -> str:
    labels = {"1min": "1 min", "5min": "5 min", "15min": "15 min", "30min": "30 min",
              "1hour": "1 hora", "4hour": "4 h", "1day": "1 dia", "2minutes": "2 min"}
    return labels.get(interval, interval)


def _signal_driver(strategy_score: float, ml_prob_up: float | None, action: str) -> str:
    """Determina si el motor dominante fue ML o Estrategia, y cuánto peso tuvo cada uno."""
    # Convertimos la probabilidad de ML a un score 0-1
    if ml_prob_up is not None:
        if action == "BUY":
            ml_score = ml_prob_up  # ya en 0-1 o en 0-100
            if ml_score > 1.0:  # si viene en porcentaje
                ml_score /= 100.0
        else:  # SELL
            ml_score = 1.0 - ml_prob_up if ml_prob_up <= 1.0 else (100.0 - ml_prob_up) / 100.0
    else:
        ml_score = 0.0

    # Pesos relativos
    ml_pct = int(round(ml_score * 100))
    strat_pct = int(round(strategy_score * 100))
    total = ml_pct + strat_pct
    if total == 0:
        return "⚖️ Sin datos de pesos", ""

    ml_share = ml_pct / total
    strat_share = strat_pct / total

    bar_len = 10
    ml_bars = round(ml_share * bar_len)
    strat_bars = bar_len - ml_bars
    bar = f"{'🟦' * ml_bars}{'🟩' * strat_bars}"

    if ml_share >= 0.65:
        driver = "🤖 Dominado por <b>IA/ML</b>"
    elif strat_share >= 0.65:
        driver = "📊 Dominado por <b>Estrategia clásica</b>"
    else:
        driver = "⚖️ <b>Equilibrado ML + Estrategia</b>"

    breakdown = f"IA {ml_pct}% {bar} Est. {strat_pct}%"
    return driver, breakdown


def format_prediction(result: dict) -> str:
    if not result.get("ok"):
        return f"Analisis no disponible: {result.get('reason', 'error')}."
    symbol = result.get("symbol", "?")
    s = result.get("signal", {})
    action = s.get("action", "HOLD")
    score = float(s.get("score", 0))
    strategy_score = float(s.get("strategy_score", 0))
    entry = result.get("entry_price")
    stop = result.get("stop_loss_price")
    target = result.get("take_profit_price")
    interval = _interval_label(result.get("interval", "1hour"))
    ml_prob = result.get("ml_prob_up")
    conf = confidence_level(score, action, ml_prob)
    reasons = s.get("reasons", [])

    if action == "HOLD":
        ml_str = f"{ml_prob:.2f}" if ml_prob is not None else "N/A"
        return (
            f"[{symbol}] Sin senal clara.\n"
            f"Timeframe: {interval} | Score: {score:.2f} | ML prob subida: {ml_str}\n"
            f"Razones: {', '.join(reasons) if reasons else 'N/A'}"
        )

    action_es = "COMPRAR (LONG)" if action == "BUY" else "VENDER (SHORT)"
    n_conditions = max(0, min(9, round(strategy_score * 9)))

    # Risk/Reward
    rr_ratio = 0.0
    if entry and stop and target and entry != stop:
        rr_ratio = abs(target - entry) / abs(entry - stop)

    # Motor dominante
    driver, breakdown = _signal_driver(strategy_score, ml_prob, action)

    lines = [
        f"⚡ <b>ALERTA DE TRADING: {symbol}</b> ⚡",
        f"<b>Accion:</b> {action_es}",
        f"<b>Precio de Entrada:</b> {entry:.4f}",
        f"<b>Take Profit (Ganancia):</b> {target:.4f}",
        f"<b>Stop Loss (Perdida max):</b> {stop:.4f}",
        f"<b>Risk/Reward:</b> {rr_ratio:.2f}x",
        f"<b>Timeframe:</b> {interval}",
        "",
        f"<b>🔍 Detalles Tecnicos:</b>",
        f"• Confianza global: {conf} (Score: {score:.2f})",
        f"• Condiciones de estrategia: {n_conditions}/9",
    ]
    if ml_prob is not None:
        ml_display = ml_prob if ml_prob <= 1.0 else ml_prob / 100.0
        lines.append(f"• ML Prob. subida: {ml_display:.1%}")
    if reasons:
        lines.append(f"• Señales detectadas: {', '.join(reasons)}")

    lines.append("")
    lines.append(f"<b>⚙️ Motor de señal:</b>")
    lines.append(f"  {driver}")
    if breakdown:
        lines.append(f"  {breakdown}")
        lines.append(f"  🟦 = IA/ML  🟩 = Estrategia")

    lines.append("")
    lines.append("🤖 <b>Payload JSON (Sistemas externos):</b>")
    lines.append(f"<code>{{\"action\": \"{action}\", \"symbol\": \"{symbol}\", \"entry\": {entry}, \"tp\": {target}, \"sl\": {stop}, \"interval\": \"{result.get('interval', '1hour')}\"}}</code>")
    lines.append("-------------------")

    return "\n".join(lines)


