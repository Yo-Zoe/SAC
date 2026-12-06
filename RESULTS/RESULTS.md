# Experimental Results

The experiments in Sections 1–3 were run on `HalfCheetah-v5` for 100k environment steps.

Unless otherwise stated, all compared variants use the same network architecture and training hyperparameters.

---

## 1. Single-Q vs Double-Q

Standard SAC uses two critics and the smaller Q estimate when computing the target:

```math
\min(Q_1,Q_2)
```

To study this design choice, I compared the standard Double-Q implementation with a Single-Q variant.

### Evaluation Return

![Single-Q vs Double-Q return](photo/Q_eval_return_mean.png)

Double-Q performs better overall across the three training seeds.

Single-Q is still able to learn, but its learning curves are generally worse and less consistent.

### Critic Values

![Single-Q vs Double-Q critic](photo/Q_critic_q1.png)

Single-Q tends to produce larger Q-values, especially later in training.

However, these larger critic values do not correspond to higher evaluation returns.

This is consistent with the motivation for clipped Double-Q learning: a single critic is more vulnerable to optimistic value estimates, while using the minimum of two critics provides a more conservative target.

This experiment does not directly compare the predicted Q-values against Monte-Carlo returns, so it should not be interpreted as a direct measurement of Q-value bias.

### Observation

In this experiment:

- Double-Q gives better policy performance.
- Single-Q tends to produce larger critic estimates.
- Higher critic values do not necessarily imply a better policy.

This supports keeping the standard Double-Q design in SAC.

---

## 2. Fixed Alpha vs Automatic Alpha

SAC uses the temperature parameter $\alpha$ to control the weight of entropy regularization.

I compared:

- fixed $\alpha = 0.2$
- automatically learned $\alpha$, initialized at $0.2$

HalfCheetah has a 6-dimensional action space, so the target entropy is

```math
\mathcal{H}_{\text{target}}=-6
```

### Evaluation Return

![Fixed vs automatic alpha return](photo/alpha_eval_return_mean.png)

Automatic alpha gives more consistent learning across the three seeds.

The fixed-alpha runs show noticeably larger variation. Some seeds eventually reach reasonable performance, while one run remains much worse throughout training.

### Alpha

![Alpha](photo/alpha.png)

For the fixed-alpha runs,

```math
\alpha = 0.2
```

throughout training.

With automatic temperature tuning, alpha changes significantly during training.

It initially decreases from $0.2$, reaches a small value during the early stage, and then gradually increases again.

The preferred entropy weight is therefore not constant over the course of training.

### Policy Entropy

![Policy entropy](photo/entropy.png)

The difference is especially clear in policy entropy.

With automatic alpha, entropy quickly approaches

```math
\mathcal{H}(\pi)\approx -6
```

and remains close to the target.

With fixed $\alpha=0.2$, entropy stays much higher and varies considerably between seeds.

Automatic temperature tuning therefore successfully regulates the policy entropy instead of relying on one fixed entropy coefficient throughout training.

### Observation

Automatic alpha provides two clear benefits in this experiment:

- policy entropy stays close to the target value;
- training is more consistent across seeds.

The result also shows that automatic temperature tuning is not simply searching for one better constant value of alpha. The value changes during training as the policy changes.

---

## 3. Update-to-Data Ratio

The update-to-data ratio (UTD) controls how many gradient updates are performed for each new environment transition.

I compared:

- UTD = 1
- UTD = 2
- UTD = 3
- UTD = 5

Only `updates_per_step` was changed.

This comparison uses a single training seed and is intended as a qualitative study rather than a benchmark.

### Evaluation Return

![UTD evaluation return](photo/utd_eval_return.png)

Among the tested settings, UTD=2 gives the best learning curve.

Increasing UTD from 1 to 2 improves sample efficiency, especially during the early and middle stages of training.

However, further increasing the ratio to 3 or 5 does not provide additional improvement.

In particular, UTD=5 learns more slowly despite performing many more gradient updates per environment step.

This suggests that increasing the number of updates can improve data utilization only up to a point.

### Critic Values

![UTD critic Q1](photo/utd_q1.png)

The critic behavior changes significantly as UTD increases.

Higher UTD ratios produce increasingly large transient Q-value overshoots during the early stage of training.

The effect is especially strong for UTD=5.

The Q-values later return to a more similar range, so this is not permanent numerical divergence. However, the early training dynamics become much more aggressive as the replay data are reused more frequently.

This illustrates an important trade-off:

```math
\text{more updates}
\quad\Rightarrow\quad
\text{better data reuse}
```

but also

```math
\text{more updates}
\quad\Rightarrow\quad
\text{faster propagation of critic estimation errors}.
```

### Policy Entropy

![UTD policy entropy](photo/utd_entropy.png)

Despite the different UTD ratios, policy entropy eventually remains close to the target value of approximately $-6$.

This indicates that automatic temperature tuning continues to work normally even when the update frequency is increased.

The difference in performance therefore appears to be more closely related to critic and policy learning dynamics than to a failure of entropy regulation.

### Observation

For this experiment:

```math
\text{UTD}=1
\rightarrow
\text{UTD}=2
```

improves sample efficiency.

But increasing the ratio further does not continue this trend.

The best result among the tested values is UTD=2, while higher UTD ratios introduce stronger early Q-value overshoot without producing better returns.

This does not mean that UTD=2 is universally optimal for SAC. The result is specific to this environment and training configuration.

---

## 4. CS285 HW3 SAC Validation

I ran the CS285 HW3 SAC implementation on HalfCheetah-v4 and Hopper-v4 for 1 million environment steps per run. Each environment used three ReLU training seeds (1–3) and one tanh training seed (1), for eight completed runs. The actor and critics used two hidden layers with 256 units each, with automatic temperature tuning and a minimum over the two target critics. The activation comparison uses seed 1 for both variants and changes the hidden activation.

Training used Gym 0.25.2 and MuJoCo 2.2.0. Updates started after 5,000 steps with a replay batch size of 256. The evaluation logs contain five episodes every 50,000 steps.

### Training Return

The table reports each seed's mean episodic training return over the final 10% of steps, followed by the mean and sample standard deviation across seeds. Reference distance is measured in units of the reference standard deviation. The validation rubric calls differences up to one standard deviation aligned and differences above one and up to two broadly aligned.

| Environment | ReLU tail return (mean ± SD, 3 seeds) | CleanRL reference (mean ± SD) | Reference distance | Result |
| --- | ---: | ---: | ---: | --- |
| HalfCheetah-v4 | 11,276.62 ± 305.36 | 9,634.89 ± 1,423.73 | +1.15 SD | Broadly aligned |
| Hopper-v4 | 3,228.51 ± 88.50 | 2,310.46 ± 342.82 | +2.68 SD | Outside tolerance |

The CleanRL table labels these reference values as v2. Its accompanying benchmark and plotting commands use v4. The distances above use the tabulated values, whose environment version remains ambiguous. [CleanRL SAC results](https://docs.cleanrl.dev/rl-algorithms/sac/#experiment-results)

![HalfCheetah-v4 three-seed training return](photo/cs285-hw3/halfcheetah-v4-training.png)

![Hopper-v4 three-seed training return](photo/cs285-hw3/hopper-v4-training.png)

### ReLU vs Tanh

| Environment | ReLU, seed 1 | Tanh, seed 1 | Tanh − ReLU |
| --- | ---: | ---: | ---: |
| HalfCheetah-v4 | 11,537.40 | 7,451.63 | −4,085.77 |
| Hopper-v4 | 3,133.98 | 1,735.79 | −1,398.20 |

![HalfCheetah-v4 matched-seed activation comparison](photo/cs285-hw3/halfcheetah-v4-activation.png)

![Hopper-v4 matched-seed activation comparison](photo/cs285-hw3/hopper-v4-activation.png)

### Training Diagnostics

The late-training entropy medians clustered around the target of −6 for HalfCheetah and −3 for Hopper. Across the three ReLU seeds, the late temperature medians were 0.234–0.277 for HalfCheetah and 0.024–0.031 for Hopper. The diagnostics show the critic estimates and Bellman targets alongside the temperature, entropy, and actor and critic losses.

![HalfCheetah-v4 SAC training diagnostics](photo/cs285-hw3/halfcheetah-v4-diagnostics.png)

![Hopper-v4 SAC training diagnostics](photo/cs285-hw3/hopper-v4-diagnostics.png)

### Observation

HalfCheetah-v4 landed 1.15 reference standard deviations above the published mean, within the two-standard-deviation tolerance. Hopper-v4 landed 2.68 standard deviations above its reference, reflecting an overshoot relative to that tolerance. ReLU achieved the higher tail return in both seed-1 comparisons. The activation result covers one matched seed per environment.

### Data and Rollouts

- [Three-seed benchmark summary](data/cs285-hw3/benchmark-summary.csv) and [matched-seed activation summary](data/cs285-hw3/activation-seed1-summary.csv)
- [Training and evaluation returns by seed](data/cs285-hw3/returns/) and [original metric CSVs](data/cs285-hw3/raw_logs/)
- [HalfCheetah-v4 rollout](media/cs285-hw3/halfcheetah-v4.mp4) and [Hopper-v4 rollout](media/cs285-hw3/hopper-v4.mp4). Both use the final ReLU checkpoint from training seed 1 and the deterministic policy with environment seed 10001.

---

## Summary

The three HalfCheetah-v5 experiments highlight three important parts of SAC.

### Double-Q

Using two critics gives better and more reliable learning than the Single-Q variant.

Single-Q also tends to produce larger critic estimates without achieving better returns.

### Automatic Temperature Tuning

Automatic alpha keeps policy entropy close to the target value and gives more consistent learning than a fixed entropy coefficient.

### Update-to-Data Ratio

A moderate increase in UTD can improve sample efficiency, but simply increasing the number of updates does not guarantee better performance.

Higher UTD ratios also produce much stronger transient Q-value overshoot during early training.

This motivates the next step: studying REDQ, which is designed to support high UTD ratios while controlling Q-value estimation error.
