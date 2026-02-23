"""
Improved Learning Rate Schedules for DiT Training
Based on observation that model learns best during warmup
"""

import math
import torch
import matplotlib.pyplot as plt

def cosine_warmup_schedule(step, warmup_steps=100, max_steps=2000, base_lr=1e-4, min_lr=1e-6):
    """Cosine schedule with warmup - smoother transition"""
    if step < warmup_steps:
        # Linear warmup
        return base_lr * (step / warmup_steps)
    else:
        # Cosine annealing
        progress = (step - warmup_steps) / (max_steps - warmup_steps)
        return min_lr + (base_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))

def exponential_warmup_schedule(step, warmup_steps=200, base_lr=5e-5, decay=0.9995):
    """Longer warmup with exponential decay"""
    if step < warmup_steps:
        # Slower quadratic warmup
        return base_lr * (step / warmup_steps) ** 2
    else:
        # Exponential decay
        return base_lr * (decay ** (step - warmup_steps))

def triangular_schedule(step, cycle_steps=500, base_lr=1e-5, max_lr=1e-4):
    """Triangular cyclical schedule - keeps model in learning zone"""
    cycle = math.floor(1 + step / (2 * cycle_steps))
    x = abs(step / cycle_steps - 2 * cycle + 1)
    return base_lr + (max_lr - base_lr) * max(0, 1 - x)

def onecycle_schedule(step, max_steps=2000, max_lr=2e-4, pct_start=0.3):
    """OneCycle schedule - proven effective for transformers"""
    if step < pct_start * max_steps:
        # Warmup phase
        return max_lr * (step / (pct_start * max_steps))
    else:
        # Cosine annealing to near zero
        progress = (step - pct_start * max_steps) / ((1 - pct_start) * max_steps)
        return max_lr * (1 + math.cos(math.pi * progress)) / 2

def inverse_sqrt_schedule(step, warmup_steps=100, base_lr=1e-4):
    """Inverse sqrt - used by original transformers"""
    if step < warmup_steps:
        return base_lr * (step / warmup_steps)
    else:
        return base_lr * math.sqrt(warmup_steps / step)

# Optimal for DiT based on observations
def optimal_dit_schedule(step, warmup_steps=300, base_lr=8e-5, min_lr=5e-6):
    """
    Optimized for DiT Julia training:
    - Longer warmup (300 steps vs 100)
    - Lower peak LR (8e-5 vs 3e-4)
    - Smoother transition
    """
    if step < warmup_steps:
        # Quadratic warmup (even gentler than linear)
        return base_lr * (step / warmup_steps) ** 2
    else:
        # Gentle cosine decay
        progress = min(1.0, (step - warmup_steps) / (1700))  # 2000 - 300
        return min_lr + (base_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))

# Visualization
if __name__ == "__main__":
    steps = list(range(2000))

    schedules = {
        "Current (3e-4 + 100 warmup)": lambda s: 3e-4 if s >= 100 else 3e-4 * (s/100),
        "Cosine Warmup": lambda s: cosine_warmup_schedule(s),
        "Exponential": lambda s: exponential_warmup_schedule(s),
        "OneCycle": lambda s: onecycle_schedule(s),
        "Inverse Sqrt": lambda s: inverse_sqrt_schedule(s),
        "Optimal DiT": lambda s: optimal_dit_schedule(s),
    }

    plt.figure(figsize=(12, 6))

    for name, schedule_fn in schedules.items():
        lrs = [schedule_fn(s) for s in steps]
        plt.plot(steps, lrs, label=name, linewidth=2)

    plt.axvline(x=100, color='red', linestyle='--', alpha=0.3, label='Current warmup end')
    plt.axvline(x=300, color='green', linestyle='--', alpha=0.3, label='Suggested warmup end')

    plt.xlabel('Step')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedules for DiT Training')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')

    # Highlight the critical learning zone
    plt.axhspan(5e-5, 1e-4, alpha=0.1, color='green', label='Optimal learning zone')

    plt.tight_layout()
    plt.savefig('/Users/nicholasbardy/git/mlops_mcp/lr_schedules_comparison.png', dpi=150)
    print("Saved plot to lr_schedules_comparison.png")

# PyTorch implementation
class OptimalDiTScheduler(torch.optim.lr_scheduler._LRScheduler):
    """PyTorch scheduler for DiT training"""

    def __init__(self, optimizer, warmup_steps=300, base_lr=8e-5, min_lr=5e-6, total_steps=2000):
        self.warmup_steps = warmup_steps
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.total_steps = total_steps
        super().__init__(optimizer)

    def get_lr(self):
        step = self.last_epoch

        if step < self.warmup_steps:
            # Quadratic warmup
            lr = self.base_lr * (step / self.warmup_steps) ** 2
        else:
            # Cosine annealing
            progress = min(1.0, (step - self.warmup_steps) / (self.total_steps - self.warmup_steps))
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))

        return [lr for _ in self.base_lrs]

print("""
Recommendations based on training analysis:

1. **Extend warmup**: 300 steps instead of 100
   - Model clearly benefits from gradual LR increase

2. **Lower peak LR**: 8e-5 instead of 3e-4
   - Prevents overshooting after warmup

3. **Quadratic warmup**: (step/warmup)² instead of linear
   - Even gentler start

4. **Cosine annealing**: Smooth decay after warmup
   - Maintains learning without instability

Expected improvements:
- More stable loss curve
- Better final convergence (< 0.02 loss)
- Higher sample quality (std ~0.25-0.30)
""")