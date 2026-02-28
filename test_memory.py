# test_memory.py
from src.memory.trade_memory import TradeMemoryStore, TradeEpisode, make_episode_id, format_memory_context

store = TradeMemoryStore()

# Save a fake episode
ep = TradeEpisode(
    episode_id=make_episode_id("fundamentals_analyst_agent", "AAPL", "2024-06-01"),
    agent_id="fundamentals_analyst_agent",
    ticker="AAPL",
    date="2024-06-01",
    signal="bullish",
    confidence=75.0,
    reasoning='{"test": "reasoning"}',
    state_snapshot='{"pe_ratio": 25.0}',
)
store.save_episode(ep)
print("Saved episode:", ep.episode_id)

# Read it back
recent = store.get_recent("fundamentals_analyst_agent", n=5)
print(f"Recent episodes: {len(recent)}")
for e in recent:
    print(f"  {e.ticker} | {e.date} | {e.signal} | reward={e.reward}")

# Format memory context
context = format_memory_context(recent, [], "AAPL")
print("\nMemory context:")
print(context)