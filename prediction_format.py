from __future__ import annotations


def confidence_level(score: float, action: str, ml_prob_up: float | None) -> str:
    if action == "HOLD":
        return "N/A"
    if action == "BUY" and ml_prob_up is not None and ml_prob_up >= 0.65:
        score = min(1.0, score + 0.1)
    elif action == "SELL" and ml_prob_up is not None and ml_prob_up <= 0.35:
        score = min(1.0, score + 0.1)
    if score >= 0.85:
        return "Alta"
    if score >= 0.7:
        return "Media-alta"
    if score >= 0.55:
        return "Media"
    return "Baja"


def _interval_label(interval: str) -> str:
    labels = {"1min": "1 min", "5min": "5 min", "15min": "15 min", "30min": "30 min",
              "1hour": "1 hora", "4hour": "4 h", "1day": "1 dia"}
    return labels.get(interval, interval)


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

    action_es = "COMPRAR" if action == "BUY" else "VENDER"
    n_conditions = max(0, min(6, round(strategy_score * 6)))
    lines = [
        f"--- SENAL {action_es} ---",
        f"Par: {symbol}",
        f"Condiciones estrategia: {n_conditions}/6",
        f"Accion: {action_es} en zona {entry:.2f} (precio actual de referencia)",
        f"Timeframe: {interval}",
        f"Objetivo (take profit): {target:.2f}" if target else "",
        f"Stop loss: {stop:.2f}" if stop else "",
        f"Confianza: {conf} (score={score:.2f})",
    ]
    if ml_prob is not None:
        lines.append(f"ML prob. subida: {ml_prob:.2f}")
    if reasons:
        lines.append(f"Razones: {', '.join(reasons)}")
    lines.append("-------------------")
    return "\n".join(l for l in lines if l)
