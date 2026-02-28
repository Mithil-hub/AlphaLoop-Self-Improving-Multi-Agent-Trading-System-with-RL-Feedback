# AI Hedge Fund — Multi-Agent LLM Trading System with RL Reward Modeling

> ⚠️ **Educational purposes only.** This system does not execute real trades. Not financial advice.

A multi-agent AI system that simulates hedge fund decision-making using **17 specialized LLM agents**, each modeled after a legendary investor's philosophy. Extended with a **Reinforcement Learning reward layer** (composite reward function + trade memory store + LoRA fine-tuning pipeline) to improve agent decision quality over time.

Built with LangChain, LangGraph, FastAPI, and support for OpenAI, Anthropic (Claude), Groq, DeepSeek, Gemini, and local Ollama models.

---

## System Architecture

```
Financial Data (AAPL, MSFT, NVDA, TSLA, GOOGL, ...)
        │
        ▼
┌─────────────────────────────────────────────────┐
│           Signal Generation Layer (11 agents)   │
│                                                 │
│  Damodaran  │  Graham   │  Ackman  │  Buffett   │
│  Munger     │  Burry    │  Lynch   │  Fisher    │
│  Wood       │  Druckenmiller │  Jhunjhunwala    │
└──────────────────────┬──────────────────────────┘
                       │ bullish / bearish / neutral
                       ▼
┌─────────────────────────────────────────────────┐
│         Analysis Layer (4 agents)               │
│  Valuation │ Sentiment │ Fundamentals │ Technicals│
└──────────────────────┬──────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────┐
│  Risk Manager → Portfolio Manager → Orders      │
└──────────────────────┬──────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────┐
│      RL Reward Layer (Extended by Mithilesh)    │
│                                                 │
│  TradeMemoryStore (SQLite) — episode logging    │
│  CompositeReward — directional + Sharpe +       │
│                    drawdown + turnover          │
│  export_training_data.py — SFT dataset export  │
│  LoRA adapter — fine-tune LLM on trade episodes│
└─────────────────────────────────────────────────┘
```

---

## Agents

### Investor Philosophy Agents (Signal Generators)
| Agent | Philosophy |
|---|---|
| Aswath Damodaran | Story + numbers, disciplined DCF valuation |
| Ben Graham | Deep value, margin of safety, hidden gems |
| Bill Ackman | Activist investor, bold concentrated positions |
| Cathie Wood | Disruptive innovation, high-growth multi-year bets |
| Charlie Munger | Wonderful businesses at fair prices |
| Michael Burry | Contrarian, deep value, asymmetric shorts |
| Peter Lynch | Everyday "ten-baggers", GARP investing |
| Phil Fisher | Scuttlebutt research, quality growth companies |
| Rakesh Jhunjhunwala | Indian macro + growth, high-conviction bets |
| Stanley Druckenmiller | Global macro, asymmetric risk/reward |
| Warren Buffett | Economic moats, long-term compounding |

### System Agents
| Agent | Role |
|---|---|
| Valuation Agent | Intrinsic value calculation, margin of safety signals |
| Sentiment Agent | Market sentiment scoring, news + social signals |
| Fundamentals Agent | Revenue, margins, balance sheet analysis |
| Technicals Agent | Momentum, moving averages, RSI, trend signals |
| Risk Manager | Position sizing, drawdown limits, VaR |
| Portfolio Manager | Final decision synthesis, order generation |

---

## RL Reward Layer (Extended Features)

The core multi-agent system is extended with a reinforcement learning feedback loop to improve agent quality over time:

### Composite Reward Function (`src/rl/reward_functions.py`)
```
Composite Reward = 0.50 × Directional + 0.25 × Sharpe + 0.15 × Drawdown + 0.10 × Turnover
```

| Component | Description |
|---|---|
| Directional (50%) | +reward if signal direction matches actual return; scaled by return magnitude |
| Sharpe Contribution (25%) | Rolling Sharpe ratio of portfolio returns (annualized, RF=4.34%) |
| Drawdown Penalty (15%) | Penalizes peak-to-trough drawdown (capped at -1.0) |
| Turnover Penalty (10%) | -0.05 for hold↔trade transitions, -0.10 for buy↔sell flips |

### Trade Memory Store (`src/memory/trade_memory.py`)
- SQLite-backed episode store logging every agent decision
- Stores: agent_id, ticker, date, signal, confidence, reasoning, state snapshot, outcome return, reward, reflection
- Supports per-agent recent history retrieval for in-context memory injection

### Training Data Export (`export_training_data.py`)
- Exports verified trade episodes as prompt/completion pairs for SFT fine-tuning
- Filters for `|reward| > 0.01` to keep only meaningful signal episodes
- Output: `data/training_episodes.json` — ready for LoRA/PEFT fine-tuning

### LoRA Adapter (`src/rl/load_adapter.py`)
- Loads fine-tuned LoRA adapter on top of `meta-llama/Llama-3.1-8B-Instruct`
- `generate_signal()` — runs inference with the fine-tuned agent

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent orchestration | LangGraph, LangChain |
| LLM providers | OpenAI, Anthropic (Claude), Groq, DeepSeek, Gemini, Ollama |
| Backend API | FastAPI, SQLAlchemy, Alembic |
| RL / Memory | SQLite, NumPy, custom reward functions |
| Fine-tuning | PEFT (LoRA), Hugging Face Transformers |
| Frontend | React (via `app/frontend`) |
| Package manager | Poetry |

---

## Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/Mithil-hub/ai-hedge-fund-rl.git
cd ai-hedge-fund-rl
poetry install
```

### 2. Set Up API Keys
```bash
cp .env.example .env
# Edit .env and add your keys
```

Required — at least one LLM key:
```
OPENAI_API_KEY=...
GROQ_API_KEY=...
ANTHROPIC_API_KEY=...
DEEPSEEK_API_KEY=...
```

Optional (free for AAPL, GOOGL, MSFT, NVDA, TSLA):
```
FINANCIAL_DATASETS_API_KEY=...
```

### 3. Run Multi-Agent System
```bash
poetry run python src/main.py --ticker AAPL,MSFT,NVDA --show-reasoning
```

### 4. Run Backtester
```bash
poetry run python src/backtester.py --ticker AAPL,MSFT,NVDA \
    --start-date 2024-01-01 --end-date 2024-06-01
```

### 5. Run with Local LLMs (Ollama)
```bash
poetry run python src/main.py --ticker AAPL,MSFT,NVDA --ollama
```

### 6. Launch Web App
```bash
cd app && ./run.sh   # Mac/Linux
cd app && run.bat    # Windows
```

### 7. Test RL Components
```bash
# Test composite reward function
python test_reward.py

# Test trade memory store
python test_memory.py

# Export training episodes for fine-tuning
python export_training_data.py
```

---

## File Structure

```
├── src/
│   ├── main.py                    # CLI entry point
│   ├── backtester.py             # Backtesting engine
│   ├── agents/                   # 17 agent implementations
│   ├── memory/
│   │   └── trade_memory.py       # SQLite episode store
│   └── rl/
│       ├── reward_functions.py   # Composite reward (directional + Sharpe + drawdown)
│       └── load_adapter.py       # LoRA adapter loader for fine-tuned LLM agents
├── app/
│   ├── frontend/                 # React web interface
│   └── backend/                  # FastAPI backend
├── data/
│   └── trade_memory.db           # SQLite trade episode database
├── export_training_data.py       # Export SFT training data from episodes
├── fix_reward.py                 # Reward module setup script
├── test_reward.py                # Reward function tests
├── test_memory.py                # Memory store tests
├── pyproject.toml                # Poetry dependencies
├── .env.example                  # API key template
└── .gitignore
```

---

## Work in Progress

This project is actively being developed. Planned additions:

- [ ] PPO/DQN policy training loop on top of reward function
- [ ] Per-agent LoRA fine-tuning from `training_episodes.json`
- [ ] Online reward feedback — agent reflects after each incorrect trade
- [ ] Multi-ticker portfolio optimization via centralized policy manager
- [ ] Performance benchmarking vs. SPY buy-and-hold baseline

---

## Disclaimer

This project is for **educational and research purposes only**. It does not execute real trades, provide investment advice, or guarantee any returns. The creator assumes no liability for financial decisions made using this software. Always consult a qualified financial advisor before making investment decisions.

---

## License

MIT License — see LICENSE file for details.
