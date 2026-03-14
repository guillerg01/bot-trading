# Bot Trading MVP

MVP en Python para validar una estrategia cuantitativa simple con datos de KuCoin, paper trading, backtesting y control por Telegram, usando PostgreSQL como base principal.

## Alcance actual

- Data engine con candles publicas de KuCoin.
- Strategy engine basado en EMA 20/50, RSI, MACD y volumen relativo.
- Risk management con posicion maxima, stop loss y take profit.
- Paper trading con ledger local usando SQLAlchemy.
- Backtesting usando la misma logica de estrategia y riesgo.
- Bot de Telegram para consultar estado, profit y ultimas operaciones.

## Stack

- Python 3.11+
- Requests
- SQLAlchemy
- PostgreSQL + psycopg
- python-telegram-bot
- KuCoin public API

## Inicio rapido

1. Crear entorno virtual.
2. Instalar dependencias:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
```

3. Copiar variables de entorno:

```bash
copy .env.example .env
```

4. Levantar PostgreSQL local:

```bash
docker compose up -d
```

5. Inicializar tablas en PostgreSQL:

```bash
python main.py init-db
```

6. Obtener una senal actual:

```bash
python main.py signal
```

7. Ejecutar un backtest rapido:

```bash
python main.py backtest
```

8. Ejecutar un ciclo de paper trading:

```bash
python main.py paper-cycle
```

9. Iniciar Telegram si ya configuraste token y chat id:

```bash
python main.py telegram
```

## Modos disponibles

- init-db: crea tablas en PostgreSQL.
- signal: descarga candles y evalua la estrategia.
- backtest: corre el motor historico y calcula metricas.
- paper-cycle: evalua la senal actual y actualiza el ledger de paper trading.
- telegram: expone comandos de lectura y control basico.

## Siguiente fase natural

- Cambiar Postgres local a Supabase Postgres en produccion.
- Ejecutar un loop continuo con scheduler.
- Anadir noticias y sentimiento como capa v2.
- Incorporar exchange adapter con ordenes reales solo despues de paper trading estable.
