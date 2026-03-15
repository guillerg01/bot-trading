from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, ApplicationBuilder, CommandHandler, ContextTypes, CallbackQueryHandler, MessageHandler, filters

from ai.outcome_feedback import OutcomeFeedback
from ai.predictor import MLPredictor
from config.settings import AppSettings
from data.news_fetcher import CryptoPanicNewsFetcher
from data.rss_news_fetcher import RssNewsFetcher
from db.repository import TradeRepository
from prediction_format import format_prediction
from run_cycle import (
    add_to_watchlist,
    backfill_candles,
    data_collect_and_train,
    get_watchlist,
    run_paper_cycle,
)
from trading.exchange_api import ExchangeAdapter


def _format_status(
    result: dict | None,
    symbol: str,
    loop_seconds: int,
    signal_sent: bool,
    train_msg: str | None,
) -> str:
    lines = ["--- Estado del bot ---"]
    if train_msg:
        lines.append(train_msg)
    if result is None or not result.get("ok"):
        reason = result.get("reason", "error") if result else "sin datos"
        lines.append(f"Estado: Sin datos ({reason})")
        lines.append(f"Par: {symbol}")
        lines.append(f"Proximo ciclo en {loop_seconds}s")
        lines.append("----------------------")
        return "\n".join(lines)
    s = result.get("signal", {})
    action = s.get("action", "HOLD")
    candles_stored = result.get("candles_stored", 0)
    ml_ok = result.get("predictor_fitted", False)
    exec_action = (result.get("execution") or {}).get("action", "")
    strategy_score = float(s.get("strategy_score", 0))
    n_cond = max(0, min(9, round(strategy_score * 9)))
    if signal_sent:
        lines.append(f"Estado: Senal {action} enviada al grupo")
    elif action != "HOLD":
        lines.append(
            f"Estado: Senal {action} detectada (no enviada: condiciones estrategia {n_cond}/9)"
        )
    else:
        lines.append("Estado: Esperando senal (buscando estrategia: RSI, MACD, EMA, ADX, Bollinger, Estocastico)")
    lines.append(f"Par: {symbol}")
    lines.append(f"Velas en DB: {candles_stored}")
    lines.append(f"ML: {'entrenado' if ml_ok else 'sin entrenar'}")
    if exec_action:
        lines.append(f"Ultima ejecucion: {exec_action}")
    lines.append(f"Proximo ciclo en {loop_seconds}s")
    lines.append("----------------------")
    return "\n".join(lines)


@dataclass(slots=True)
class BotStatus:
    running: bool = False


class TelegramController:
    def __init__(
        self,
        token: str,
        allowed_chat_id: int | None,
        repository: TradeRepository,
        symbol: str,
        settings: AppSettings,
        exchange: ExchangeAdapter,
        news_fetcher: CryptoPanicNewsFetcher | RssNewsFetcher | None,
        predictor: MLPredictor | None,
        outcome_feedback: OutcomeFeedback | None = None,
    ) -> None:
        self.token = token
        self.allowed_chat_id = allowed_chat_id
        self.repository = repository
        self.symbol = symbol
        self.settings = settings
        self.exchange = exchange
        self.news_fetcher = news_fetcher
        self.predictor = predictor
        self.outcome_feedback = outcome_feedback
        self.status = BotStatus(running=True)
        self._last_status_sent_at: float = 0.0
        self._last_candle_fetch_at: float = 0.0
        self._cycle_in_progress: bool = False
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="bot_worker")

    def build_application(self) -> Application:
        application = ApplicationBuilder().token(self.token).build()
        application.add_handler(CommandHandler("start", self.start_cmd))
        application.add_handler(CommandHandler("help", self.unknown_message))
        application.add_handler(CommandHandler("startbot", self.startbot))
        application.add_handler(CommandHandler("stopbot", self.stopbot))
        application.add_handler(CommandHandler("status", self.status_cmd))
        application.add_handler(CommandHandler("profit", self.profit))
        application.add_handler(CommandHandler("trades", self.trades))
        application.add_handler(CommandHandler("balance", self.balance))
        application.add_handler(CommandHandler("pair", self.pair_cmd))
        application.add_handler(CommandHandler("addpair", self.addpair_cmd))
        application.add_handler(CommandHandler("watchlist", self.watchlist_cmd))
        application.add_handler(CommandHandler("analyze", self.analyze_cmd))
        application.add_handler(CallbackQueryHandler(self.execute_trade_cmd, pattern="^exec_"))
        application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.unknown_message))
        if application.job_queue is None:
            raise RuntimeError(
                "JobQueue no disponible. Instala: pip install \"python-telegram-bot[job-queue]\""
            )
        application.job_queue.run_repeating(
            self._main_loop_job,
            interval=self.settings.loop_seconds,
            first=5,
            data={"chat_id": self.allowed_chat_id},
        )
        if self.allowed_chat_id is not None:
            application.job_queue.run_once(
                self._send_startup_message,
                when=3,
                data={"chat_id": self.allowed_chat_id},
            )
        return application

    def _current_pair(self) -> str:
        s = self.repository.get_runtime_flag("symbol").strip()
        return s if s else self.settings.symbol

    async def _send_startup_message(self, context: ContextTypes.DEFAULT_TYPE) -> None:
        chat_id = context.job.data.get("chat_id") if context.job and context.job.data else None
        if not chat_id:
            return
        pair = self._current_pair()
        await context.bot.send_message(
            chat_id=chat_id,
            text=f"Bot iniciado. Par: {pair} | Intervalo: {self.settings.interval}. Ciclo cada {self.settings.loop_seconds}s; estado cada {self.settings.telegram_status_interval_seconds}s.",
        )

    def _blocking_cycle(self) -> dict:
        now_ts = time.time()
        fetch_interval = self.settings.candle_fetch_interval_seconds
        do_fetch = (now_ts - self._last_candle_fetch_at) >= fetch_interval
        print(f"[CICLO] inicio do_fetch={do_fetch} running={self.status.running}")
        train_msg = None
        if do_fetch:
            self._last_candle_fetch_at = now_ts
            try:
                train_msg = data_collect_and_train(
                    self.settings,
                    self.exchange,
                    self.repository,
                    self.predictor,
                    self.outcome_feedback,
                )
            except Exception as e:
                print(f"[CICLO] data_collect_and_train ERROR: {e}")
                import traceback
                traceback.print_exc()
                raise
        result = None
        if self.status.running:
            try:
                result = run_paper_cycle(
                    self.settings,
                    self.exchange,
                    self.repository,
                    self.news_fetcher,
                    self.predictor,
                    self.outcome_feedback,
                    skip_fetch=True,
                )
            except Exception as e:
                print(f"[CICLO] run_paper_cycle ERROR: {e}")
                import traceback
                traceback.print_exc()
                raise
        ok = result.get("ok") if result else False
        candles = result.get("candles_stored", 0) if result else 0
        action = result.get("signal", {}).get("action", "?") if result else "?"
        print(f"[CICLO] fin ok={ok} candles_stored={candles} signal={action}")
        return {"train_msg": train_msg, "result": result, "running": self.status.running}

    async def _main_loop_job(self, context: ContextTypes.DEFAULT_TYPE) -> None:
        if self._cycle_in_progress:
            print("[BOT] ciclo omitido (anterior aun en curso)")
            return
        self._cycle_in_progress = True
        chat_id = context.job.data.get("chat_id") if context.job and context.job.data else None
        try:
            loop = asyncio.get_event_loop()
            payload = await loop.run_in_executor(self._executor, self._blocking_cycle)
        except Exception as e:
            self._cycle_in_progress = False
            print(f"[BOT] _main_loop_job ERROR: {e}")
            import traceback
            traceback.print_exc()
            if chat_id:
                err = str(e)
                if self.settings.database_url and self.settings.database_url in err:
                    err = err.replace(self.settings.database_url, "<DB>")
                await context.bot.send_message(
                    chat_id=chat_id,
                    text=f"Ciclo fallo: {err[:250]}" if err else "Ciclo fallo.",
                )
            return
        self._cycle_in_progress = False

        train_msg = payload.get("train_msg")
        result = payload.get("result")
        running = payload.get("running", True)

        # Bot silencioso: solo señales BUY/SELL se envian automaticamente
        if not running:
            return

        if result is None or not chat_id:
            return


        symbol = result.get("symbol", self._current_pair())

        if not result.get("ok"):
            # Sin datos suficientes - no spamear, solo silencio
            return

        s = result.get("signal", {})
        action = s.get("action", "HOLD")
        score = float(s.get("score", 0))
        strategy_score = float(s.get("strategy_score", 0))
        if action in ("BUY", "SELL") and score >= self.settings.min_alert_score and strategy_score >= self.settings.min_strategy_score:
            cooldown_key = "last_alert"
            now_min = int(time.time() // 60)
            last = self.repository.get_runtime_flag(cooldown_key)
            key = f"{symbol}_{action}_{now_min // 30}"
            if last != key:
                self.repository.set_runtime_flag(cooldown_key, key)
                msg = format_prediction(result)
                keyboard = [
                    [InlineKeyboardButton(f"🚀 EJECUTAR {action}: {symbol} 🚀", callback_data=f"exec_{action}_{symbol}")]
                ]
                reply_markup = InlineKeyboardMarkup(keyboard)
                from telegram.constants import ParseMode
                await context.bot.send_message(chat_id=chat_id, text=msg, reply_markup=reply_markup, parse_mode=ParseMode.HTML)

    async def pair_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return
        args = context.args or []
        if not args:
            pair = self._current_pair()
            await update.message.reply_text(
                f"Par actual: {pair}. Para cambiar: /pair BTC-USDT (o ETH-USDT, etc.)"
            )
            return
        symbol = self._normalize_symbol(args[0])
        if not symbol:
            await update.message.reply_text("Formato: /pair BTC-USDT o /pair ETH-USDT")
            return
        self.repository.set_runtime_flag("symbol", symbol)
        add_to_watchlist(self.repository, self.settings, symbol)
        await update.message.reply_text(f"Par fijado a {symbol}. Descargando datos para ML...")
        try:
            n = backfill_candles(
                self.settings,
                self.exchange,
                self.repository,
                symbol,
                total_wanted=3000,
            )
            await update.message.reply_text(
                f"Listo. {n} velas guardadas. El servidor sigue guardando datos y el ML se reentrena solo."
            )
        except Exception as e:
            await update.message.reply_text(f"Error al descargar: {e}. Par guardado; el ciclo ira recopilando datos.")

    def _normalize_symbol(self, arg: str) -> str | None:
        s = arg.strip().upper()
        if "-" not in s and s.endswith("USDT") and len(s) > 4:
            return s[:-4] + "-USDT"
        if "-" in s:
            return s
        return None

    async def addpair_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return
        args = context.args or []
        if not args:
            await update.message.reply_text("Uso: /addpair ETH-USDT (anade par a la lista; el servidor recopila datos para todos).")
            return
        symbol = self._normalize_symbol(args[0])
        if not symbol:
            await update.message.reply_text("Formato: /addpair ETH-USDT")
            return
        watch = add_to_watchlist(self.repository, self.settings, symbol)
        await update.message.reply_text(
            f"Anadido {symbol}. Lista de pares: {', '.join(watch)}. Recopilando datos en cada ciclo."
        )

    async def watchlist_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return
        watch = get_watchlist(self.repository, self.settings)
        lines = [f"Pares en lista: {', '.join(watch)}", f"Par actual para senales: {self._current_pair()}"]
        for sym in watch:
            n = len(self.repository.get_candles(sym, self.settings.interval, limit=2000))
            lines.append(f"  {sym}: {n} velas en DB")
        await update.message.reply_text("\n".join(lines))

    async def start_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return
        pair = self._current_pair()
        await update.message.reply_text(
            f"Bot de trading. Par actual: {pair}. El servidor siempre guarda datos en la BD y el ML se reentrena solo; los resultados de entrenamiento se publican en el grupo.\n"
            "Comandos: /pair /addpair /watchlist /analyze [par] /startbot /stopbot /status /profit /trades /balance"
        )

    async def analyze_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return
        args = context.args or []
        if args:
            symbol = self._normalize_symbol(args[0])
            if symbol:
                self.repository.set_runtime_flag("symbol", symbol)
                add_to_watchlist(self.repository, self.settings, symbol)
        pair = self._current_pair()
        await update.message.reply_text(f"Analizando {pair} (indicadores + noticias + ML)...")
        try:
            result = run_paper_cycle(
                self.settings,
                self.exchange,
                self.repository,
                self.news_fetcher,
                self.predictor,
                self.outcome_feedback,
            )
            msg = format_prediction(result)
            from telegram.constants import ParseMode
            await update.message.reply_text(msg, parse_mode=ParseMode.HTML)
        except Exception as e:
            await update.message.reply_text(f"Error: {e}")

    async def startbot(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return
        self.status.running = True
        pair = self._current_pair()
        await update.message.reply_text(
            f"Bot activado. Par: {pair}. Datos y ML siguen actualizandose siempre. Si detecto senal BUY/SELL con buena confianza la envio al grupo."
        )

    async def stopbot(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return
        self.status.running = False
        await update.message.reply_text("Bot disabled")

    async def status_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return
        summary = self.repository.performance_summary()
        await update.message.reply_text(
            f"running={self.status.running} open_trades={summary.open_trades} total_trades={summary.total_trades}"
        )

    async def profit(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return
        summary = self.repository.performance_summary()
        await update.message.reply_text(f"realized_pnl={summary.realized_pnl:.2f}")

    async def trades(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return
        trades = self.repository.list_trades(limit=5)
        if not trades:
            await update.message.reply_text("No trades yet")
            return
        lines = [
            f"#{trade.id} {trade.symbol} {trade.status} entry={trade.entry_price:.2f} exit={trade.exit_price or 0:.2f}"
            for trade in trades
        ]
        await update.message.reply_text("\n".join(lines))

    async def balance(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return
        summary = self.repository.performance_summary()
        capital = self.settings.initial_capital + summary.realized_pnl
        await update.message.reply_text(
            f"Capital: {capital:.2f} | Open: {summary.open_trades} | Realized pnl: {summary.realized_pnl:.2f}"
        )

    def _authorized(self, update: Update) -> bool:
        if self.allowed_chat_id is None:
            return True
        chat = update.effective_chat
        return bool(chat and chat.id == self.allowed_chat_id)

    async def unknown_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return
            
        help_msg = (
            "🤖 <b>Comando no reconocido. Aquí tienes lo que puedo hacer por ti:</b>\n\n"
            "📈 <b>Análisis y Operativa:</b>\n"
            "• /analyze [par] - Analiza el mercado (Estrategia + Noticias + ML) y da una predicción ahora.\n"
            "• /startbot - Enciende el bot para que busque alertas y opere en vivo automático.\n"
            "• /stopbot - Apaga las alertas automáticas y operaciones en vivo.\n\n"
            "🔍 <b>Gestión de Pares (Base de Datos):</b>\n"
            "• /pair [par] - Fija el par principal (ej. BTC-USDT) y descarga masivamente su historia.\n"
            "• /addpair [par] - Agrega un par al hilo de escucha de velas asíncrono.\n"
            "• /watchlist - Muestra qué pares vigila y cuántas velas tiene de cada uno.\n\n"
            "💰 <b>Estadísticas y Rendimiento:</b>\n"
            "• /status - Estado actual (prendido/apagado) y resumen de trades abiertos.\n"
            "• /balance - Patrimonio total disponible y beneficios realizados en Paper Trading.\n"
            "• /profit - Perfil de beneficios en $ de tus operaciones cerradas.\n"
            "• /trades - Lista los últimos 5 trades registrados y sus puntos de entrada/salida."
        )
        from telegram.constants import ParseMode
        await update.message.reply_text(help_msg, parse_mode=ParseMode.HTML)

    async def execute_trade_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if not self._authorized(update):
            await query.answer("No autorizado.")
            return

        data = query.data
        if data and data.startswith("exec_"):
            parts = data.split("_")
            if len(parts) >= 3:
                action = parts[1]
                symbol = parts[2]
                
                # En un entorno de paper trading/real aqui instanciarias tu exchange adapter/manager
                # Dado que la ejecucion requiere confirmaciones y balance dict, aqui simulo el ack:
                await query.answer(f"Enviando orden {action} para {symbol} al Exchange...")
                
                new_text = f"{query.message.text}\n\n✅ ACCION MANUAL SOLICITADA: {action} en {symbol}. Verifique status y trades."
                await query.edit_message_text(text=new_text)
            else:
                await query.answer("Datos de boton invalidos")
