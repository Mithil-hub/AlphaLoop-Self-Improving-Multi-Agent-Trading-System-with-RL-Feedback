import sqlite3
import json
import csv

conn = sqlite3.connect('data/trade_memory.db')
rows = conn.execute('''
    SELECT 
        agent_id, ticker, date, signal, confidence,
        reasoning, state_snapshot, outcome_return,
        outcome_correct, reward, reflection
    FROM episodes
    WHERE reward IS NOT NULL
    AND reasoning IS NOT NULL
    AND ABS(reward) > 0.01
    ORDER BY date ASC
''').fetchall()

output = []
for r in rows:
    agent_id, ticker, date, signal, confidence, reasoning, \
    state_snapshot, outcome_return, outcome_correct, reward, reflection = r

    try:
        reasoning_dict = json.loads(reasoning) if reasoning else {}
    except:
        reasoning_dict = {"raw": reasoning}

    try:
        state_dict = json.loads(state_snapshot) if state_snapshot else {}
    except:
        state_dict = {}

    prompt = f"""You are {agent_id}, a financial analyst.
Ticker: {ticker}
Date: {date}
Market state: {json.dumps(state_dict, indent=2)}
Past reflection: {reflection or 'None yet.'}

Analyze the above and provide your trading signal (bullish/bearish/neutral) with confidence and reasoning."""

    completion = f"""Signal: {signal}
Confidence: {confidence:.1f}%
Reasoning: {json.dumps(reasoning_dict, indent=2)}"""

    output.append({
        "prompt": prompt,
        "completion": completion,
        "reward": float(reward),
        "agent_id": agent_id,
        "ticker": ticker,
        "date": date,
        "signal": signal,
        "outcome_correct": bool(outcome_correct),
    })

with open('data/training_episodes.json', 'w', encoding='utf-8') as f:
    json.dump(output, f, indent=2)

print(f"Exported {len(output)} training episodes")
print(f"Reward distribution:")
rewards = [o['reward'] for o in output]
print(f"  Positive: {sum(1 for r in rewards if r > 0)}")
print(f"  Negative: {sum(1 for r in rewards if r < 0)}")
print(f"  Mean: {sum(rewards)/len(rewards):.4f}")
print(f"  Max: {max(rewards):.4f}")
print(f"  Min: {min(rewards):.4f}")