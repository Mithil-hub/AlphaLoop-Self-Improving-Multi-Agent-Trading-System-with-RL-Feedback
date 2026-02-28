import os

# Write reward_functions.py
reward_content = """import numpy as np


def compute_directional_reward(signal, actual_return):
    if signal == "neutral":
        return 0.0
    correct = (
        (signal == "bullish" and actual_return > 0) or
        (signal == "bearish" and actual_return < 0)
    )
    magnitude = min(abs(actual_return) * 20, 1.0)
    return round(magnitude if correct else -magnitude, 4)


def compute_sharpe_contribution(returns_list):
    if len(returns_list) < 2:
        return 0.0
    r = np.array(returns_list, dtype=float)
    daily_rf = 0.0434 / 252
    excess = r - daily_rf
    std = excess.std()
    if std < 1e-8:
        return 0.0
    sharpe = (excess.mean() / std) * np.sqrt(252)
    return round(float(np.clip(sharpe / 3.0, -1.0, 1.0)), 4)


def compute_drawdown_penalty(peak_value, current_value):
    if peak_value <= 0:
        return 0.0
    drawdown = (peak_value - current_value) / peak_value
    return round(-min(drawdown * 2.0, 1.0), 4)


def compute_turnover_penalty(current_action, prev_action):
    if current_action == prev_action:
        return 0.0
    if current_action == "hold" or prev_action == "hold":
        return -0.05
    return -0.10


def compute_composite_reward(
    signal,
    actual_return,
    portfolio_returns,
    peak_value,
    current_value,
    current_action="hold",
    prev_action="hold",
    weights=(0.50, 0.25, 0.15, 0.10),
):
    directional = compute_directional_reward(signal, actual_return)
    sharpe = compute_sharpe_contribution(portfolio_returns)
    drawdown = compute_drawdown_penalty(peak_value, current_value)
    turnover = compute_turnover_penalty(current_action, prev_action)
    composite = (
        weights[0] * directional +
        weights[1] * sharpe +
        weights[2] * drawdown +
        weights[3] * turnover
    )
    return round(float(np.clip(composite, -1.0, 1.0)), 4)
"""

os.makedirs("src/rl", exist_ok=True)
with open("src/rl/__init__.py", "w", encoding="utf-8") as f:
    f.write("")
with open("src/rl/reward_functions.py", "w", encoding="utf-8") as f:
    f.write(reward_content)
print("reward_functions.py written")

# Write test file
test_content = """from src.rl.reward_functions import compute_composite_reward

r1 = compute_composite_reward("bearish", 0.02, [0.001, -0.002, 0.003], 100000, 99000)
r2 = compute_composite_reward("bullish", 0.02, [0.001, 0.002, 0.003], 100000, 100500)
print(f"Bearish on up day: {r1}")
print(f"Bullish on up day: {r2}")
"""

with open("test_reward.py", "w", encoding="utf-8") as f:
    f.write(test_content)
print("test_reward.py written")

with open("src/rl/__init__.py", "w", encoding="utf-8") as f:
    f.write("")
print("rl __init__.py cleaned")


adapter_code = """from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

def load_finetuned_agent(adapter_path: str, base_model: str = "meta-llama/Llama-3.1-8B-Instruct"):
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer

def generate_signal(model, tokenizer, prompt: str, max_new_tokens: int = 200) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.3,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return response.strip()
"""

with open("src/rl/load_adapter.py", "w", encoding="utf-8") as f:
    f.write(adapter_code)
print("load_adapter.py written")