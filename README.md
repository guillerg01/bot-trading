# 🤖 Bot de Trading con IA y Alertas Telegram

Bot de trading algorítmico que combina **estrategias técnicas clásicas** con un **modelo de Machine Learning** para generar señales de compra/venta en criptomonedas. Las señales se envían automáticamente a un grupo de Telegram con todos los detalles necesarios para ejecutarlas manualmente o en sistemas externos.

---

## ¿Qué hace exactamente?

El bot **monitorea el mercado de forma continua** (cada 30 segundos) y, cuando detecta una oportunidad de trading con suficiente confianza, envía una alerta al grupo de Telegram. No opera dinero real por sí solo — emite señales estructuradas para que el trader las evalúe y ejecute.

### Flujo completo por ciclo:

```
[ Exchange API ] → Velas OHLCV → [ Base de Datos PostgreSQL ]
                                          ↓
                               [ Estrategia Técnica ]   [ Modelo ML ]
                                      ↓                      ↓
                               Score de estrategia    Probabilidad de subida
                                          ↓
                                 [ Combinar scores ]
                                          ↓
                              ¿Señal BUY/SELL suficientemente fuerte?
                                     Sí ↓           No → Silencio
                              [ Telegram: Alerta completa ]
```

---

## 📊 Motor de Estrategia Técnica

Analiza las últimas velas del par usando indicadores clásicos y **detecta el régimen de mercado** (tendencial vs lateral) para aplicar la estrategia adecuada:

### Régimen Tendencial (ADX > 25):
- Cruce de MACD (bullish/bearish cross)
- EMA20 por encima/debajo de EMA50
- Precio sobre/bajo EMA20
- Pico de volumen como confirmación

### Régimen Lateral (ADX < 20):
- RSI sobrevendido/sobrecomprado (mean reversion)
- Precio tocando banda inferior/superior de Bollinger
- Estocástico sobrevendido/sobrecomprado

### Indicadores calculados:
| Indicador | Uso |
|-----------|-----|
| EMA 20 / 50 | Tendencia de precio |
| RSI 14 | Momentum y filtros de sobrecompra/sobreventa |
| MACD (12,26,9) | Cruces de momentum |
| Bandas de Bollinger (20,2) | Niveles de extensión del precio |
| Estocástico (14,3) | Confirmación de reversiones |
| ADX 14 | Fuerza del trend → elige modo de estrategia |
| ATR 14 | Volatilidad → calcula Stop Loss dinámico |
| Volumen / Volumen medio 20 | Confirmación de señales |

---

## 🤖 Motor de Machine Learning

El modelo ML aprende del **historial de velas en la base de datos** para predecir si el precio va a subir en las próximas N velas.

### Arquitectura:
- **Modelo**: GradientBoostingClassifier (scikit-learn) o XGBoost si está instalado
- **Features** (18 variables por vela): RSI, EMA20/50, MACD, volumen relativo, ATR%, posición en Bollinger, Estocástico K/D, ADX, ROC, consecutivos al alza/baja, distancia de máximos/mínimos, retornos a 1 y 5 velas
- **Etiquetado**: Triple Barrier Method — clasifica cada vela histórica como ganadora/perdedora según si el precio alcanzó el TP o SL antes del tiempo límite
- **Validación**: Walk-Forward Cross Validation con `TimeSeriesSplit` para evitar lookahead bias
- **Optimización**: `RandomizedSearchCV` busca los mejores hiperparámetros en cada reentrenamiento
- **Reentrenamiento**: Cada 30 minutos usando hasta 8,000 velas históricas
- **Persistencia**: El modelo se guarda en PostgreSQL y se recupera al reiniciar

### Cómo afecta al score final:
- ML prob subida > 58% → bonus +8% al score de compra
- ML prob subida > 52% → bonus +4% al score de compra
- ML prob subida < 42% → bonus +8% al score de venta
- La señal se bloquea si ML contradice fuertemente la estrategia

---

## 📬 Alertas Telegram

El bot **solo envía mensajes cuando hay una señal real** (BUY o SELL). No hay status periódico ni notificaciones automáticas de otro tipo.

### Formato de una alerta:

```
⚡ ALERTA DE TRADING: BTC-USDT ⚡
Accion: COMPRAR (LONG)
Precio de Entrada: 83201.5000
Take Profit (Ganancia): 85200.0000
Stop Loss (Perdida max): 82300.0000
Risk/Reward: 2.17x
Timeframe: 2 min

🔍 Detalles Tecnicos:
• Confianza global: 🟡 Media-alta (Score: 0.74)
• Condiciones de estrategia: 6/9
• ML Prob. subida: 71.3%
• Señales detectadas: MACD bullish cross, EMA20 above EMA50, Volume spike

⚙️ Motor de señal:
  🤖 Dominado por IA/ML
  IA 71% 🟦🟦🟦🟦🟦🟦🟦🟩🟩🟩 Est. 29%
  🟦 = IA/ML  🟩 = Estrategia

🤖 Payload JSON (Sistemas externos):
{"action": "BUY", "symbol": "BTC-USDT", "entry": 83201.5, "tp": 85200.0, "sl": 82300.0, "interval": "2minutes"}
```

Junto a la alerta aparece un **botón inline** para confirmar ejecución manual directamente desde Telegram.

---

## ⚙️ Gestión de Riesgo

- **Stop Loss dinámico (Trailing Stop)**: basado en ATR, se ajusta automáticamente conforme el precio se mueve a favor del trade
- **Take Profit**: calculado con multiplicador ATR escalado por timeframe
- **Risk/Reward mínimo**: mostrado en cada señal para que el trader evalúe
- **Capital en riesgo por trade**: 2% del capital disponible (configurable)
- **Cooldown post-pérdida**: 60 minutos sin abrir nuevos trades tras un stop loss
- **Límite operaciones simultáneas**: máximo 3 trades abiertos
- **Límite de pérdida diaria**: si se pierde >5% del capital en el día, se para de operar

---

## 💬 Comandos Telegram

| Comando | Descripción |
|---------|-------------|
| `/help` | Lista todos los comandos disponibles |
| `/analyze [par]` | Fuerza un análisis inmediato y muestra la predicción actual |
| `/startbot` | Activa el ciclo automático de búsqueda de señales |
| `/stopbot` | Pausa el bot (no envía señales automáticas) |
| `/status` | Estado actual: par, ciclo, trades abiertos |
| `/balance` | Capital disponible y PnL realizado (paper trading) |
| `/profit` | Desglose de ganancias/pérdidas |
| `/trades` | Últimos 5 trades registrados |
| `/pair BTC-USDT` | Cambia el par principal y descarga su historial |
| `/addpair ETH-USDT` | Agrega un par adicional a la watchlist |
| `/watchlist` | Pares monitoreados y cantidad de velas en BD |

---

## 🗄️ Base de Datos (PostgreSQL)

Tablas principales:

| Tabla | Contenido |
|-------|-----------|
| `candles` | Historial OHLCV de cada par/intervalo |
| `paper_trades` | Trades simulados con PnL calculado |
| `signal_events` | Registro de cada señal generada con todos sus indicadores |
| `ml_state` | Modelo ML serializado (se carga al arrancar) |
| `runtime_flags` | Estado persistente del bot (símbolo activo, cooldowns, timestamps) |

---

## 🚀 Modos de ejecución

```bash
# Modo principal: bot en Telegram
python main.py telegram

# Análisis de una sola señal técnica (sin ML, sin DB)
python main.py signal

# Análisis completo (técnico + ML + noticias, un ciclo)
python main.py signal-full

# Backtest con datos históricos de la API
python main.py backtest

# Backtest walk-forward con ML (5 folds por defecto)
python main.py ml-walkforward-backtest --folds 5

# Un ciclo de paper trading (debug)
python main.py paper-cycle

# 3 ciclos de prueba consecutivos (debug)
python main.py test

# Inicializar la base de datos
python main.py init-db
```

---

## 🔧 Configuración (.env)

```env
# Par y temporalidad
BOT_SYMBOL=BTC-USDT
BOT_INTERVAL=2minutes
BOT_LOOP_SECONDS=30         # Frecuencia del ciclo principal

# Risk Management
INITIAL_CAPITAL=1000
RISK_PER_TRADE=0.02         # 2% del capital por trade
STOP_LOSS_PCT=0.01
TAKE_PROFIT_PCT=0.03
MAX_OPEN_TRADES=3
MAX_DAILY_LOSS_PCT=0.05
COOLDOWN_AFTER_LOSS_MINUTES=60

# Base de datos
DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/tradingbot

# Exchange (coinex / bybit / kucoin)
MARKET_PROVIDER=coinex

# Telegram
TELEGRAM_BOT_TOKEN=...
TELEGRAM_ALLOWED_CHAT_ID=...

# ML
ML_RETRAIN_INTERVAL_SECONDS=1800  # Reentrenar cada 30 min
MAX_CANDLES_FOR_ML_TRAINING=8000  # Velas usadas en training
MAX_CANDLES_BACKFILL=30000        # Historial máximo a descargar
```

---

## 📦 Dependencias principales

```
python-telegram-bot[job-queue]  # Bot de Telegram con scheduler
scikit-learn                    # Modelo ML
xgboost                         # Alternativa GPU para ML
SQLAlchemy + psycopg            # ORM y driver PostgreSQL
APScheduler                     # Scheduler de ciclos asincrónicos
psutil                          # Gestión de procesos en Windows
```

---

## 📐 Arquitectura de módulos

```
bot/            → TelegramController: comandos, ciclos, alertas
ai/             → MLPredictor + OutcomeFeedback (aprendizaje continuo)
strategy/       → evaluate_signal(): indicadores + régimen de mercado
                  risk.py: trailing stop, sizing de posición
data/           → Fetchers de exchanges y noticias (CryptoPanic / RSS)
db/             → TradeRepository: toda la persistencia
trading/        → PaperOrderManager: simulación de órdenes + trailing
backtesting/    → BacktestEngine + WalkForward
config/         → AppSettings desde .env
run_cycle.py    → Orquesta fetch, training y paper cycle
main.py         → Punto de entrada y CLI
```
