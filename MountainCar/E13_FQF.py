# -*- coding: utf-8 -*-
"""E13. FQF  ·  MountainCar   (단일 파일: 다른 모듈을 import하지 않음)

계보     : IQN  →  FQF
바뀐 것   : 분위수 위치도 학습
게임     : MountainCar-v0 
실행     : python MountainCar/E13_FQF.py --seed 10          (결과: runs/FQF_MountainCar/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — FQF   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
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
"""

import argparse
import csv
import itertools
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


NAME = "FQF_MountainCar"
ENV_ID = "MountainCar-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=500000, warmup=2000, hidden=128, lr=0.0005,
    gamma=0.99, batch_size=128, buffer_size=100000, target_update=500,
    eps_start=1.0, eps_end=0.05, eps_decay_steps=100000, eval_interval=10000,
    eval_episodes=10, kappa=1.0, n_quant=32, lr_fraction=2.5e-05,
    entropy_weight=0.001,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer):
    """cuda를 요청했는데 없으면 조용히 CPU로 바꾸지 않고 멈춘다."""
    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device=cuda was requested but CUDA is not available")
    return torch.device(prefer)


def is_success(terminated, reward):
    """MountainCar·Acrobot·Taxi: 목표 도달 = terminated."""
    return bool(terminated)


class ObsEncoder(nn.Module):
    """연속 관측 → observation_space의 low/high로 [-1, 1] 정규화. 범위가 ±∞인 차원은 그대로 둔다."""

    def __init__(self, space):
        super().__init__()
        low = torch.as_tensor(space.low, dtype=torch.float32)
        high = torch.as_tensor(space.high, dtype=torch.float32)
        finite = torch.isfinite(low) & torch.isfinite(high)
        self.register_buffer("center", torch.where(finite, (high + low) / 2, torch.zeros_like(low)))
        self.register_buffer("scale", torch.where(finite, (high - low) / 2, torch.ones_like(low)))
        self.out_dim = int(space.shape[0])

    def forward(self, x):
        return (x.float() - self.center) / self.scale


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
        self.threshold = gym.spec(ENV_ID).reward_threshold
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)


# ======================================================================
# Replay memory D  (terminated만 종료로 저장, disc = γ^k = bootstrap 할인)
# ======================================================================
class ReplayBuffer:
    def __init__(self, obs_space, act_shape, act_dtype, size, gamma, seed):
        obs_shape, obs_dtype = obs_space.shape, np.float32
        self.obs = np.zeros((size, *obs_shape), dtype=obs_dtype)
        self.next_obs = np.zeros((size, *obs_shape), dtype=obs_dtype)
        self.act = np.zeros((size, *act_shape), dtype=act_dtype)
        self.rew = np.zeros(size, dtype=np.float32)
        self.done = np.zeros(size, dtype=np.float32)
        self.disc = np.full(size, gamma, dtype=np.float32)
        self.demo = np.zeros(size, dtype=bool)
        self.max_size, self.ptr, self.size, self.n_demo = size, 0, 0, 0
        self.rng = np.random.default_rng(seed)

    def store(self, obs, act, rew, next_obs, done, disc, demo=False):
        if demo:                                  # 시연은 앞쪽 [0, n_demo)에 영구 보관
            i = self.n_demo
            self.n_demo += 1
            self.ptr = self.n_demo
        else:
            i = self.ptr
            self.ptr = self.ptr + 1 if self.ptr + 1 < self.max_size else self.n_demo
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.done[i], self.disc[i], self.demo[i] = next_obs, done, disc, demo
        self.size = min(self.size + 1, self.max_size)
        self._on_store(i)

    def _on_store(self, i):
        pass

    def _batch(self, idx):
        return dict(obs=self.obs[idx], act=self.act[idx], rew=self.rew[idx], next_obs=self.next_obs[idx],
                    done=self.done[idx], disc=self.disc[idx], demo=self.demo[idx], idx=idx,
                    weights=np.ones(len(idx), dtype=np.float32))

    def sample(self, batch_size, beta=None):
        return self._batch(self.rng.integers(0, self.size, size=batch_size))

    def __len__(self):
        return self.size


# ======================================================================
# 분위수 신경망 (의사코드 Input)
# ======================================================================
class QuantileNet(nn.Module):
    def __init__(self, obs_space, n_actions, hidden, n_quant, n_cos=64):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        self.n_actions, self.n_quant = n_actions, n_quant
        self.feature = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.ReLU())
        self.register_buffer("k", torch.arange(1, n_cos + 1, dtype=torch.float32))
        self.tau_embed = nn.Sequential(nn.Linear(n_cos, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions))

    def features(self, x):
        return self.feature(self.enc(x))

    def forward(self, x, taus, f=None):
        """taus (batch, M) → (batch, M, 행동). τ는 cos(π k τ)로 embedding."""
        f = self.features(x) if f is None else f
        e = self.tau_embed(torch.cos(np.pi * taus[..., None] * self.k))
        return self.head(f[:, None, :] * e)


class FractionProposal(nn.Module):
    """특징 → 0 = τ_0 < τ_1 < … < τ_N = 1, τ̂_i = (τ_i + τ_{i+1}) / 2, 엔트로피."""

    def __init__(self, hidden, n):
        super().__init__()
        self.lin = nn.Linear(hidden, n)

    def forward(self, f):
        p = F.softmax(self.lin(f), dim=-1)
        taus = torch.cat([torch.zeros_like(p[:, :1]), p.cumsum(-1)], dim=-1)
        tau_hat = (taus[:, :-1] + taus[:, 1:]) / 2
        return taus, tau_hat, -(p * torch.log(p + 1e-8)).sum(-1)


def quantile_huber(z, y, taus, kappa):
    """z (B, N) 예측 분위수, y (B, N') 목표 표본, taus (B, N) → 표본별 quantile Huber loss (B)."""
    u = y[:, None, :] - z[:, :, None]
    huber = torch.where(u.abs() <= kappa, 0.5 * u ** 2, kappa * (u.abs() - 0.5 * kappa))
    return ((taus[:, :, None] - (u.detach() < 0).float()).abs() * huber / kappa).sum(1).mean(1)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    n_actions = env.action_space.n

    # [PC] Input  : quantile network Z_τ(s, a; θ) + fraction proposal network P(s; ω): 0 = τ_0 < τ_1 < … < τ_N = 1,  τ̂_i = (τ_i + τ_{i+1}) / 2;
    N, kappa = cfg["n_quant"], cfg["kappa"]
    net = QuantileNet(env.observation_space, n_actions, cfg["hidden"], N).to(device)
    prop = FractionProposal(cfg["hidden"], N).to(device)
    opt_frac = optim.RMSprop(prop.parameters(), lr=cfg["lr_fraction"], alpha=0.95, eps=1e-5)
    # [PC] Target : Q(s, a; θ_targ),  θ_targ ← θ
    targ = QuantileNet(env.observation_space, n_actions, cfg["hidden"], N).to(device)
    targ.load_state_dict(net.state_dict())
    # [PC] Parameters : α, γ, |B|, number of fractions N, κ, fraction learning rate α_ω, entropy weight
    optimizer = optim.Adam(net.parameters(), lr=cfg["lr"])
    gamma, batch_size, warmup = cfg["gamma"], cfg["batch_size"], cfg["warmup"]

    def q_of(model, x):
        f = model.features(x)
        taus, tau_hat, _ = prop(f.detach())
        return ((taus[:, 1:] - taus[:, :-1])[..., None] * model(x, tau_hat, f)).sum(1)

    # [PC] Initialize replay memory D to capacity N
    memory = ReplayBuffer(env.observation_space, (), np.int64, cfg["buffer_size"], gamma, seed)
    # [PC] total_step ← 0,  policy_update_freq ← C
    total_step, update_cnt = 0, 0
    policy_update_freq = cfg["target_update"]
    # [PC] trial_step ← T
    T = env.spec.max_episode_steps
    # [PC] Set ε_max, ε_min and the ε decay schedule
    eps_start, eps_end, eps_decay = cfg["eps_start"], cfg["eps_end"], cfg["eps_decay_steps"]
    epsilon = eps_start

    @torch.no_grad()
    def act_greedy(s_obs):
        return int(q_of(net, to_t([s_obs], device)).argmax(1).item())

    next_eval = cfg["eval_interval"]
    # [PC] for episode = 1, M do
    for episode in itertools.count(1):
        if total_step >= total_steps:
            break
        # [PC] done ← False
        done, ep_return, ep_len = False, 0.0, 0
        # [PC] Reset the environment and observe s_1   (seed only at the first episode)
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        # [PC] for t = 1, T do   (or while not done)
        for t in range(1, T + 1):
            # [PC] With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)
            if total_step < warmup or random.random() < epsilon:
                a = env.action_space.sample()
            else:
                a = act_greedy(s)
            # [PC] Execute a_t in the environment
            s2, r, terminated, truncated, _ = env.step(a)
            # [PC] Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
            d = float(terminated)
            done = terminated or truncated
            total_step += 1
            ep_return += float(r)
            ep_len += 1
            # [PC] Store (s_t, a_t, r_t, s_{t+1}, d_t) in D
            memory.store(s, a, float(r), s2, d, gamma)
            # [PC] s_t ← s_{t+1}
            s = s2
            # [PC] if it is time to update then
            if len(memory) >= batch_size and total_step >= warmup:
                # [PC] for j = 1, (number of updates) do
                for _ in range(1):
                    # [PC] Sample a random minibatch B = {(s, a, r, s', d)} from D
                    batch = memory.sample(batch_size)
                    sb, s2b = to_t(batch["obs"], device), to_t(batch["next_obs"], device)
                    ab = to_t(batch["act"], device, torch.long)
                    rb, db, discb = to_t(batch["rew"], device), to_t(batch["done"], device), to_t(batch["disc"], device)
                    B = len(ab)
                    idx = torch.arange(B, device=device)
                    # [PC] Fractions τ̂ from P(s'; ω);  a* ← argmax_a Q(s', a; θ_targ),   y_j ← r + γ (1 − d) Z_{τ̂_j}(s', a*; θ_targ)
                    with torch.no_grad():
                        a_star = q_of(targ, s2b).argmax(1)
                        _, tau_hat2, _ = prop(net.features(s2b))
                        z_next = targ(s2b, tau_hat2)[idx, :, a_star]
                        y = rb[:, None] + (discb * (1 - db))[:, None] * z_next
                    f = net.features(sb)
                    taus_all, taus, entropy = prop(f.detach())
                    z = net(sb, taus.detach(), f)[idx, :, ab]
                    loss = quantile_huber(z, y, taus.detach(), kappa).mean()
                    # [PC] Reset gradient dθ ← 0
                    optimizer.zero_grad()
                    # [PC] Take a gradient descent step on the quantile Huber loss Σ_i mean_j [ |τ̂_i − 1{y_j − Z_i < 0}| · L_κ(y_j − Z_i) / κ ]   (fractions τ̂_i from P(s; ω))
                    loss.backward()
                    optimizer.step()
                    # [PC] Update ω by the 1-Wasserstein gradient ∂W₁/∂τ_i = 2 Z_{τ_i} − Z_{τ̂_i} − Z_{τ̂_{i−1}}  minus an entropy bonus
                    with torch.no_grad():
                        fd = net.features(sb)
                        z_edge = net(sb, taus_all[:, 1:-1].detach(), fd)[idx, :, ab]
                        z_hat = net(sb, taus.detach(), fd)[idx, :, ab]
                        grad_w1 = 2 * z_edge - z_hat[:, :-1] - z_hat[:, 1:]
                    frac_loss = (grad_w1 * taus_all[:, 1:-1]).sum(1).mean() - cfg["entropy_weight"] * entropy.mean()
                    opt_frac.zero_grad()
                    frac_loss.backward()
                    opt_frac.step()
                    update_cnt += 1
                    # [PC] if total_step mod C = 0 then
                    if update_cnt % policy_update_freq == 0:
                        # [PC] θ_targ ← θ   (hard target update)
                        targ.load_state_dict(net.state_dict())
                    # [PC] Decay ε
                    epsilon = eps_start + min(total_step / eps_decay, 1.0) * (eps_end - eps_start)
            if done or total_step >= total_steps:
                break
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        if total_step >= next_eval:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
            next_eval += cfg["eval_interval"]
    env.close()
    torch.save(net.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)

