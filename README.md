# WG-RL-03 Deep_Value_Based

> Reinforcement-learning working group (Statera-Workshop) · Book: Vol30 Ch01 · Environments: CartPole, FrozenLake, MountainCar

DQN to Rainbow, distributional RL and combinations.

Model information in this README is generated from the working-group model list (Excel); each pseudocode block is copied from the header of its code file.

## Models

| ID | Algorithm | Parent → change | Code (one file per environment) | Status | WikiDocs | Book |
|---|---|---|---|---|---|---|
| E03 | DQN (NIPS 2013) | E01 → experience replay + minibatches | [CartPole](CartPole/E03_DQN_NIPS2013.py)<br>[FrozenLake](FrozenLake/E03_DQN_NIPS2013.py)<br>[MountainCar](MountainCar/E03_DQN_NIPS2013.py) | Done | E-15 | V30 01_01 |
| E04 | DQN (Nature 2015) | E03 → target network (hard update) | [CartPole](CartPole/E04_DQN_Nature2015.py)<br>[FrozenLake](FrozenLake/E04_DQN_Nature2015.py)<br>[MountainCar](MountainCar/E04_DQN_Nature2015.py) | Done | E-16, E(Gym)-01, L-01 | V30 01_01 |
| E05 | Double DQN | E04 → select with θ, evaluate with θ_targ | [MountainCar](MountainCar/E05_Double_DQN.py) | Done | E-17, E(Gym)-02 | V30 01_03 |
| E06 | Dueling DQN | E04 → V + A − mean(A) | [MountainCar](MountainCar/E06_Dueling_DQN.py) | Done | E-18, E(Gym)-04 | V30 01_04 |
| E07 | Prioritized Experience Replay | E04 → prioritized sampling + importance weights | [MountainCar](MountainCar/E07_PER.py) | Done | E-19, E(Gym)-03 | V30 01_05 |
| E08 | n-step DQN | E04 → n-step returns | [MountainCar](MountainCar/E08_n_step_DQN.py) | Done | E-20, E(Gym)-07 | V30 01_08 |
| E09 | Noisy Networks | E04 → NoisyLinear layers, no ε-greedy | [MountainCar](MountainCar/E09_Noisy_Net.py) | Done | E-21, E(Gym)-05 | V30 01_06 |
| E10 | C51 | E04 → categorical return distribution, projected target | [MountainCar](MountainCar/E10_C51.py) | Done | E-22.23, E(Gym)-06 | V30 01_07 |
| E11 | QR-DQN | E10 → learn quantile locations, quantile Huber loss | [MountainCar](MountainCar/E11_QR_DQN.py) | Done | E-22.24 | V30 01_07 |
| E12 | IQN | E11 → sampled quantile fractions as input | [MountainCar](MountainCar/E12_IQN.py) | Done | E-22.25 | V30 01_07 |
| E13 | FQF | E12 → learned quantile fractions | [MountainCar](MountainCar/E13_FQF.py) | Done | E-22.26 | V30 01_07 |
| E14 | Rainbow | E04 → Double + PER + Dueling + Noisy + C51 + n-step | [MountainCar](MountainCar/E14_Rainbow.py) | Done | E-29, E(Gym)-08 | V30 01_09 |
| E15 | DQN + n-step + PER | E04 → n-step returns + prioritized replay | [MountainCar](MountainCar/E15_DQN_n_step_PER.py) | Done |  | V30 01_09 |

13 of 13 models have code.

## Results (report seeds 10-14)

| Run | Seeds | Solved | Mean solved episode | Final 100-episode mean | Other metrics (mean) |
|---|---|---|---|---|---|
| C51_MountainCar | 5 | 5/5 | 1875 | -109.860 | - |
| DQN_NIPS2013_CartPole | 5 | 0/5 | - | 9.650 | - |
| DQN_NIPS2013_FrozenLake | 5 | 3/5 | 2794 | 0.170 | - |
| DQN_NIPS2013_MountainCar | 5 | 0/5 | - | -200.000 | - |
| DQN_Nature2015_CartPole | 5 | 0/5 | - | 197.064 | - |
| DQN_Nature2015_FrozenLake | 5 | 5/5 | 2956 | 0.946 | - |
| DQN_Nature2015_MountainCar | 5 | 2/5 | 1174 | -154.966 | - |
| DQN_n_step_PER_MountainCar | 5 | 3/5 | 842 | -150.414 | - |
| Double_DQN_MountainCar | 5 | 3/5 | 1473 | -147.054 | - |
| Dueling_DQN_MountainCar | 5 | 3/5 | 1499 | -155.440 | - |
| FQF_MountainCar | 5 | 0/5 | - | -198.310 | - |
| IQN_MountainCar | 5 | 1/5 | 1767 | -183.050 | - |
| Noisy_Net_MountainCar | 5 | 0/5 | - | -200.000 | - |
| PER_MountainCar | 5 | 1/5 | 1393 | -156.604 | - |
| QR_DQN_MountainCar | 5 | 0/5 | - | -200.000 | - |
| Rainbow_MountainCar | 5 | 4/5 | 658 | -121.560 | - |
| n_step_DQN_MountainCar | 5 | 2/5 | 1610 | -163.370 | - |

Source: results/summary.csv; curves: results/curves/

## How to run (Windows 10, Anaconda Prompt)

```
conda activate rl
cd WG-RL-03_Deep_Value_Based
python <Environment>\<ID>_<Algorithm>.py --seed 10
```

Each run writes `runs/<Algorithm>_<Environment>/seed<k>/` (`summary.json`, a CSV log, `curve.png`). A finished run is skipped when started again.

## Code conventions

- One file per algorithm and environment; no imports from other project modules.
- `# [PC] ...` comments inside `train()` are the matching pseudocode lines, in pseudocode order.
- Only `terminated` ends the bootstrap target; time-limit truncation (`truncated`) bootstraps. The seed is given at the first reset only.
- Judgment: 100-episode moving average of training returns >= the Gymnasium `reward_threshold` (FrozenLake uses `is_slippery=False`).
- The files are generated from shared blocks by `tools/build_single.py` in WG-RL-13; edit the generator, not the files.

## Pseudocode

One indentation level = 4 spaces; ◀ marks a line changed relative to the parent algorithm.

### E03 DQN (NIPS 2013)

Parent: E01 · Change: experience replay + minibatches

```text
Input  : Q-network Q(s, a; θ)
Parameters : learning rate α, discount γ, batch size |B|
Initialize replay memory D to capacity N   ◀
total_step ← 0
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Store (s_t, a_t, r_t, s_{t+1}, d_t) in D   ◀
        s_t ← s_{t+1}
        if it is time to update then   ◀
            for j = 1, (number of updates) do   ◀
                Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
                y ← r + γ (1 − d) max_a' Q(s', a'; θ)
                Reset gradient dθ ← 0
                Take a gradient descent step on (y − Q(s, a; θ))²
                Decay ε
            end for   ◀
        end if   ◀
    end for
end for
```

### E04 DQN (Nature 2015)

Parent: E03 · Change: target network (hard update)

```text
Input  : Q-network Q(s, a; θ)
Target : Q(s, a; θ_targ),  θ_targ ← θ   ◀
Parameters : learning rate α, discount γ, batch size |B|
Initialize replay memory D to capacity N
total_step ← 0,  policy_update_freq ← C   ◀
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Store (s_t, a_t, r_t, s_{t+1}, d_t) in D
        s_t ← s_{t+1}
        if it is time to update then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                y ← r + γ (1 − d) max_a' Q(s', a'; θ_targ)   ◀
                Reset gradient dθ ← 0
                Take a gradient descent step on (y − Q(s, a; θ))²
                if total_step mod C = 0 then   ◀
                    θ_targ ← θ   (hard target update)   ◀
                Decay ε
            end for
        end if
    end for
end for
```

### E05 Double DQN

Parent: E04 · Change: select with θ, evaluate with θ_targ

```text
Input  : Q-network Q(s, a; θ)
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : learning rate α, discount γ, batch size |B|
Initialize replay memory D to capacity N
total_step ← 0,  policy_update_freq ← C
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Store (s_t, a_t, r_t, s_{t+1}, d_t) in D
        s_t ← s_{t+1}
        if it is time to update then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                y ← r + γ (1 − d) Q(s', argmax_a' Q(s', a'; θ); θ_targ)   ◀
                Reset gradient dθ ← 0
                Take a gradient descent step on (y − Q(s, a; θ))²
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
                Decay ε
            end for
        end if
    end for
end for
```

### E06 Dueling DQN

Parent: E04 · Change: V + A − mean(A)

```text
Input  : Dueling Q-network Q(s, a; θ) = V(s; θ) + A(s, a; θ) − mean_a' A(s, a'; θ)   ◀
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : learning rate α, discount γ, batch size |B|
Initialize replay memory D to capacity N
total_step ← 0,  policy_update_freq ← C
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Store (s_t, a_t, r_t, s_{t+1}, d_t) in D
        s_t ← s_{t+1}
        if it is time to update then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                y ← r + γ (1 − d) max_a' Q(s', a'; θ_targ)
                Reset gradient dθ ← 0
                Take a gradient descent step on (y − Q(s, a; θ))² with ‖∇θ‖ ≤ 10   (gradient clipping)   ◀
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
                Decay ε
            end for
        end if
    end for
end for
```

### E07 Prioritized Experience Replay

Parent: E04 · Change: prioritized sampling + importance weights

```text
Input  : Q-network Q(s, a; θ)
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : α, γ, |B|, priority exponent α_p, IS exponent β_0, ε_p   ◀
Initialize prioritized replay memory D to capacity N (sum tree),  p_max ← 1   ◀
total_step ← 0,  policy_update_freq ← C
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Store (s_t, a_t, r_t, s_{t+1}, d_t) in D with priority p_max   ◀
        s_t ← s_{t+1}
        β ← β_0 + (1 − β_0) · min(total_step / num_steps, 1)   ◀
        if it is time to update then
            for j = 1, (number of updates) do
                Sample a minibatch B from D with P(j) = p_j^α / Σ_i p_i^α   ◀
                w_j ← (N · P(j))^(−β) / max_i w_i   (importance-sampling weights)   ◀
                y ← r + γ (1 − d) max_a' Q(s', a'; θ_targ)
                Reset gradient dθ ← 0
                Take a gradient descent step on (1/|B|) Σ_j w_j (y_j − Q(s_j, a_j; θ))²   ◀
                p_j ← ℓ_j + ε_p   (ℓ_j : element-wise loss)   ◀
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
                Decay ε
            end for
        end if
    end for
end for
```

### E08 n-step DQN

Parent: E04 · Change: n-step returns

```text
Input  : Q-network Q(s, a; θ)
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : α, γ, |B|, n   ◀
Initialize replay memory D to capacity N
total_step ← 0,  policy_update_freq ← C
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
Initialize an n-step deque of length n   ◀
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Push (s_t, a_t, r_t, s_{t+1}, d_t) into the n-step deque; when it is full or the episode ends   ◀
            store (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k) in D,  G_t = Σ_{i<k} γ^i r_{t+i},  k ≤ n   (flush at episode end)
        s_t ← s_{t+1}
        if it is time to update then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                y ← G + γ^k (1 − d) max_a' Q(s_{+k}, a'; θ_targ)   ◀
                Reset gradient dθ ← 0
                Take a gradient descent step on (y − Q(s, a; θ))²
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
                Decay ε
            end for
        end if
    end for
end for
```

### E09 Noisy Networks

Parent: E04 · Change: NoisyLinear layers, no ε-greedy

```text
Input  : Noisy Q-network Q(s, a, ξ; θ),  θ = (μ, σ),  ξ : factorized Gaussian noise   ◀
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : learning rate α, discount γ, batch size |B|
Initialize replay memory D to capacity N
total_step ← 0,  policy_update_freq ← C
trial_step ← T
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        a_t ← argmax_a Q(s_t, a, ξ; θ)   (exploration by noise, no ε-greedy)   ◀
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Store (s_t, a_t, r_t, s_{t+1}, d_t) in D
        s_t ← s_{t+1}
        if it is time to update then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                y ← r + γ (1 − d) max_a' Q(s', a'; θ_targ)
                Reset gradient dθ ← 0
                Take a gradient descent step on (y − Q(s, a; θ))²
                Resample the noise ξ of Q(·; θ) and Q(·; θ_targ)   ◀
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
            end for
        end if
    end for
end for
```

### E10 C51

Parent: E04 · Change: categorical return distribution, projected target

```text
Input  : distributional network p_i(s, a; θ) on the support z_i = V_min + i Δz,  i = 0 … N_atoms − 1   ◀
    Q(s, a; θ) = Σ_i z_i p_i(s, a; θ)
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : α, γ, |B|, V_min, V_max, N_atoms,  Δz = (V_max − V_min) / (N_atoms − 1)   ◀
Initialize replay memory D to capacity N
total_step ← 0,  policy_update_freq ← C
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Store (s_t, a_t, r_t, s_{t+1}, d_t) in D
        s_t ← s_{t+1}
        if it is time to update then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                Project the target distribution onto the support   ◀
                    a* ← argmax_a Q(s', a; θ_targ)
                    T z_i ← clip(r + γ (1 − d) z_i, V_min, V_max),  b_i ← (T z_i − V_min) / Δz,  l ← ⌊b_i⌋,  u ← ⌈b_i⌉
                    m_l += p_i(s', a*; θ_targ) (u − b_i),  m_u += p_i(s', a*; θ_targ) (b_i − l)
                Reset gradient dθ ← 0
                Take a gradient descent step on the cross-entropy − Σ_i m_i log p_i(s, a; θ)   ◀
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
                Decay ε
            end for
        end if
    end for
end for
```

### E11 QR-DQN

Parent: E10 · Change: learn quantile locations, quantile Huber loss

```text
Input  : quantile network Z_i(s, a; θ) at fixed fractions τ̂_i = (2i − 1) / 2N, i = 1 … N;  Q(s, a) = mean_i Z_i(s, a)   ◀
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : learning rate α, discount γ, batch size |B|, number of quantiles N, Huber threshold κ   ◀
Initialize replay memory D to capacity N
total_step ← 0,  policy_update_freq ← C
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Store (s_t, a_t, r_t, s_{t+1}, d_t) in D
        s_t ← s_{t+1}
        if it is time to update then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                a* ← argmax_a Q(s', a; θ_targ),   y_j ← r + γ (1 − d) Z_j(s', a*; θ_targ) for j = 1 … N   ◀
                Reset gradient dθ ← 0
                Take a gradient descent step on the quantile Huber loss Σ_i mean_j [ |τ̂_i − 1{y_j − Z_i < 0}| · L_κ(y_j − Z_i) / κ ]   ◀
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
                Decay ε
            end for
        end if
    end for
end for
```

### E12 IQN

Parent: E11 · Change: sampled quantile fractions as input

```text
Input  : implicit quantile network Z_τ(s, a; θ), τ ~ U(0, 1) embedded by ReLU(Σ_k cos(π k τ) w_k + b);  Q(s, a) = mean over K sampled τ   ◀
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : α, γ, |B|, online fractions N, target fractions N', action-selection fractions K, κ   ◀
Initialize replay memory D to capacity N
total_step ← 0,  policy_update_freq ← C
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Store (s_t, a_t, r_t, s_{t+1}, d_t) in D
        s_t ← s_{t+1}
        if it is time to update then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                Sample τ_i (i ≤ N) and τ'_j (j ≤ N');  a* ← argmax_a Q(s', a; θ_targ),   y_j ← r + γ (1 − d) Z_{τ'_j}(s', a*; θ_targ)   ◀
                Reset gradient dθ ← 0
                Take a gradient descent step on the quantile Huber loss Σ_i mean_j [ |τ_i − 1{y_j − Z_i < 0}| · L_κ(y_j − Z_i) / κ ]   ◀
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
                Decay ε
            end for
        end if
    end for
end for
```

### E13 FQF

Parent: E12 · Change: learned quantile fractions

```text
Input  : quantile network Z_τ(s, a; θ) + fraction proposal network P(s; ω): 0 = τ_0 < τ_1 < … < τ_N = 1,  τ̂_i = (τ_i + τ_{i+1}) / 2;   ◀
    Q(s, a) = Σ_i (τ_{i+1} − τ_i) Z_{τ̂_i}(s, a)
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : α, γ, |B|, number of fractions N, κ, fraction learning rate α_ω, entropy weight   ◀
Initialize replay memory D to capacity N
total_step ← 0,  policy_update_freq ← C
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Store (s_t, a_t, r_t, s_{t+1}, d_t) in D
        s_t ← s_{t+1}
        if it is time to update then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                Fractions τ̂ from P(s'; ω);  a* ← argmax_a Q(s', a; θ_targ),   y_j ← r + γ (1 − d) Z_{τ̂_j}(s', a*; θ_targ)   ◀
                Reset gradient dθ ← 0
                Take a gradient descent step on the quantile Huber loss Σ_i mean_j [ |τ̂_i − 1{y_j − Z_i < 0}| · L_κ(y_j − Z_i) / κ ]   (fractions τ̂_i from P(s; ω))   ◀
                Update ω by the 1-Wasserstein gradient ∂W₁/∂τ_i = 2 Z_{τ_i} − Z_{τ̂_i} − Z_{τ̂_{i−1}}  minus an entropy bonus   ◀
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
                Decay ε
            end for
        end if
    end for
end for
```

### E14 Rainbow

Parent: E04 · Change: Double + PER + Dueling + Noisy + C51 + n-step

```text
Input  : Dueling + Noisy + distributional network p_i(s, a, ξ; θ) on the support z_i   ◀
    Q(s, a; θ) = Σ_i z_i p_i(s, a; θ),  p_i = softmax_i(V_i + A_{a,i} − mean_a' A_{a',i})
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : α, γ, |B|, α_p, β_0, ε_p (PER), V_min, V_max, N_atoms (C51), n (n-step)   ◀
Initialize prioritized replay memory D to capacity N (sum tree),  p_max ← 1   ◀
total_step ← 0,  policy_update_freq ← C
trial_step ← T
Initialize an n-step deque of length n   ◀
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        a_t ← argmax_a Q(s_t, a, ξ; θ)   (exploration by noise, no ε-greedy)   ◀
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Push into the n-step deque; store (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k) in D with priority p_max   ◀
        s_t ← s_{t+1}
        β ← β_0 + (1 − β_0) · min(total_step / num_steps, 1)   ◀
        if it is time to update then
            for j = 1, (number of updates) do
                Sample a minibatch B from D with P(j) = p_j^α / Σ_i p_i^α   ◀
                w_j ← (N · P(j))^(−β) / max_i w_i   (importance-sampling weights)   ◀
                Project the target distribution with γ^k   (Double: a* ← argmax_a Q(s_{+k}, a; θ))   ◀
                    T z_i ← clip(G + γ^k (1 − d) z_i, V_min, V_max), then distribute p_i(s_{+k}, a*; θ_targ) to m_l, m_u
                Reset gradient dθ ← 0
                Take a gradient descent step on (1/|B|) Σ_j w_j ℓ_j,  ℓ_j = − Σ_i m_i log p_i(s_j, a_j; θ),  ‖∇θ‖ ≤ 10   ◀
                p_j ← ℓ_j + ε_p   (ℓ_j : element-wise loss)   ◀
                Resample the noise ξ of Q(·; θ) and Q(·; θ_targ)   ◀
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
            end for
        end if
    end for
end for
```

### E15 DQN + n-step + PER

Parent: E04 · Change: n-step returns + prioritized replay

```text
Input  : Q-network Q(s, a; θ)
Target : Q(s, a; θ_targ),  θ_targ ← θ
Parameters : α, γ, |B|, n, α_p, β_0, ε_p   ◀
Initialize prioritized replay memory D to capacity N (sum tree),  p_max ← 1   ◀
total_step ← 0,  policy_update_freq ← C
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
Initialize an n-step deque of length n   ◀
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Push into the n-step deque; store (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k) in D with priority p_max   ◀
        s_t ← s_{t+1}
        β ← β_0 + (1 − β_0) · min(total_step / num_steps, 1)   ◀
        if it is time to update then
            for j = 1, (number of updates) do
                Sample a minibatch B from D with P(j) = p_j^α / Σ_i p_i^α   ◀
                w_j ← (N · P(j))^(−β) / max_i w_i   (importance-sampling weights)   ◀
                y ← G + γ^k (1 − d) max_a' Q(s_{+k}, a'; θ_targ)   ◀
                Reset gradient dθ ← 0
                Take a gradient descent step on (1/|B|) Σ_j w_j (y_j − Q(s_j, a_j; θ))²   ◀
                p_j ← ℓ_j + ε_p   (ℓ_j : element-wise loss)   ◀
                if total_step mod C = 0 then
                    θ_targ ← θ   (hard target update)
                Decay ε
            end for
        end if
    end for
end for
```

## Sources

- Table of contents: WikiDocs 7888 (Deep Learning Bible, reinforcement learning)
- Model list: RL_Model_List.xlsx

## License

MIT (see LICENSE).
