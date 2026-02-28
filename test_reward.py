from src.rl.reward_functions import compute_composite_reward

r1 = compute_composite_reward("bearish", 0.02, [0.001, -0.002, 0.003], 100000, 99000)
r2 = compute_composite_reward("bullish", 0.02, [0.001, 0.002, 0.003], 100000, 100500)
print(f"Bearish on up day: {r1}")
print(f"Bullish on up day: {r2}")
