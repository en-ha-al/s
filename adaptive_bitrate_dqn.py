# adaptive_bitrate_dqn.py
"""
Adaptive Bitrate Streaming using a simple DQN agent.
بيئة مُبسطة تحاكي تغيير عرض النطاق (bandwidth) مع خطوات زمنية،
الوكيل يختار من مجموعة مستويات bitrate (كم قيمة بيت في الثانية).
المكافأة مصممة لموازنة الجودة مقابل التقطيع (rebuffer) وتقلب الجودة.
"""

import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import os

# -------------------------
# 1) إعداد البيئة (Env)
# -------------------------
class BandwidthEnv:
    """
    بيئة محاكاة:
    - كل خطوة تمثل "وحدة زمنية" (مثلاً ثانية).
    - الشبكة (bandwidth) تتغير وفق نموذج عشوائي بسيط (AR or random walk).
    - الوكيل يختار أحد مستويات الـ bitrate: e.g. [300, 700, 1500, 2500] kbps
    - إذا bitrate > bandwidth => يحصل rebuffer (تقطيع)؛ نحسب rebuffer_time
    - الحالة التي يراها الوكيل: [current_bandwidth_normalized, last_bitrate_index]
    """
    def __init__(self, bitrates_kbps=[300, 700, 1500, 2500], trace_length=500):
        self.bitrates = np.array(bitrates_kbps)  # kbps
        self.n_actions = len(self.bitrates)
        self.trace_length = trace_length
        self.reset_trace()
        self.time = 0
        self.last_action = 0  # index
        self.buffer = 1.0  # نموذج مبسط: مقدار الفيديو المخزون (s)
        self.max_buffer = 4.0

    def reset_trace(self):
        # أنشئ أثرًا (trace) لعرض النطاق: نموذج random walk + سيل من الضجيج
        T = self.trace_length
        bw = np.zeros(T)
        bw[0] = np.random.uniform(500, 2000)  # kbps
        for t in range(1, T):
            change = np.random.normal(0, 200)
            bw[t] = max(100, bw[t-1] + change)
        self.bandwidth_trace = bw

    def reset(self):
        self.reset_trace()
        self.time = 0
        self.last_action = 0
        self.buffer = 1.0
        return self._get_state()

    def _get_state(self):
        # نطبع bandwidth الحالي مُطبعًا بين 0 و1 و index آخر اختيار
        bw = self.bandwidth_trace[self.time]
        bw_norm = np.tanh(bw / 2000.0)  # نطاق تقريبًا 0..1
        last_b = self.last_action / (self.n_actions - 1)
        return np.array([bw_norm, last_b], dtype=np.float32)

    def step(self, action):
        """
        action: index من 0..n_actions-1
        نرجع: next_state, reward, done, info
        """
        bw = self.bandwidth_trace[self.time]  # kbps
        chosen_bitrate = self.bitrates[action]
        # إذا اخترنا bitrate أعلى من bandwidth -> يؤدي إلى rebuffer
        # نحسب "معدل استهلاك الوقت" (simplified): time_to_download = chunk_size / effective_throughput
        # نفترض كل خطوة نرغب في إرسال "1 وحدة" فيديو (مثلاً 1s)، حجم_chunk = bitrate * 1s
        chunk_size_kbits = chosen_bitrate * 1.0  # kilobits for 1s of video
        # effective throughput: نعتبر 0.9 * bw لتضمين overhead
        effective_throughput = 0.9 * bw
        if effective_throughput <= 0:
            download_time = 10.0
        else:
            download_time = chunk_size_kbits / effective_throughput  # seconds

        rebuffer_time = max(0.0, download_time - self.buffer)
        # تحديث البافر: buffer = max(0, buffer - download_time) + played(1s), simplified:
        # نقوم بزيادة البافر بالوحدة التي نحمّلها إذا انتهى التحميل قبل نهاية الثانية
        # هنا نموذج مبسط: بعد تحميل chunk نضيف 1s إلى buffer, ثم ننقص 1s للعب الفيديو
        # نستخدم تبسيط: buffer = buffer - download_time + 1
        self.buffer = max(0.0, self.buffer - download_time) + 1.0
        self.buffer = min(self.buffer, self.max_buffer)

        # حساب مكافأة QoE (مبسّطة):
        # - جودة = f(bitrate) (نأخذ log)
        # - عقوبة على rebuffer
        # - عقوبة على التغير المفاجئ في الجودة (switch)
        quality = np.log(chosen_bitrate + 1.0)
        rebuf_penalty = 4.0 * rebuffer_time  # معلمة
        switch_penalty = 1.0 * abs(np.log(self.bitrates[action] + 1.0) - np.log(self.bitrates[self.last_action] + 1.0))

        reward = quality - rebuf_penalty - switch_penalty

        self.last_action = action
        self.time += 1
        done = (self.time >= self.trace_length)
        next_state = self._get_state() if not done else None
        info = {'bandwidth': bw, 'chosen_bitrate': chosen_bitrate, 'rebuffer': rebuffer_time}
        return next_state, reward, done, info

# -------------------------
# 2) نموذج DQN بسيط
# -------------------------
class DQNNet(nn.Module):
    def __init__(self, state_dim=2, action_dim=4, hidden=64):
        super(DQNNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim)
        )
    def forward(self, x):
        return self.net(x)

class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.cap = capacity
        self.buf = deque(maxlen=capacity)

    def push(self, s,a,r,ns,done):
        self.buf.append((s,a,r,ns,done))

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s,a,r,ns,d = zip(*batch)
        return np.array(s), np.array(a), np.array(r), np.array(ns), np.array(d)

    def __len__(self):
        return len(self.buf)

# -------------------------
# 3) مدرّب DQN
# -------------------------
class DQNAgent:
    def __init__(self, state_dim, action_dim, device='cpu'):
        self.device = device
        self.policy_net = DQNNet(state_dim, action_dim).to(device)
        self.target_net = DQNNet(state_dim, action_dim).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optim = optim.Adam(self.policy_net.parameters(), lr=1e-3)
        self.replay = ReplayBuffer(20000)
        self.gamma = 0.99
        self.batch_size = 64
        self.epsilon_start = 1.0
        self.epsilon_final = 0.05
        self.epsilon_decay = 5000
        self.steps_done = 0
        self.update_target_every = 500

    def select_action(self, state):
        eps = self.epsilon_final + (self.epsilon_start - self.epsilon_final) * \
              np.exp(-1. * self.steps_done / self.epsilon_decay)
        self.steps_done += 1
        if random.random() < eps:
            return random.randrange(self.policy_net.net[-1].out_features)
        else:
            state_v = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
            with torch.no_grad():
                qvals = self.policy_net(state_v)
                action = torch.argmax(qvals, dim=1).item()
            return action

    def store_transition(self, s,a,r,ns,done):
        self.replay.push(s,a,r,ns,done)

    def train_step(self):
        if len(self.replay) < self.batch_size:
            return
        s,a,r,ns,done = self.replay.sample(self.batch_size)
        s_v = torch.tensor(s, dtype=torch.float32).to(self.device)
        a_v = torch.tensor(a, dtype=torch.long).to(self.device)
        r_v = torch.tensor(r, dtype=torch.float32).to(self.device)
        non_final_mask = torch.tensor([not d for d in done], dtype=torch.bool).to(self.device)
        ns_v = torch.tensor(np.array([x if x is not None else np.zeros_like(s[0]) for x in ns]), dtype=torch.float32).to(self.device)

        q_values = self.policy_net(s_v).gather(1, a_v.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            q_next = torch.zeros(self.batch_size).to(self.device)
            q_next[non_final_mask] = self.target_net(ns_v[non_final_mask]).max(1)[0]
        expected = r_v + self.gamma * q_next
        loss = nn.MSELoss()(q_values, expected)

        self.optim.zero_grad()
        loss.backward()
        self.optim.step()

        # تحديث target net دوري
        if self.steps_done % self.update_target_every == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

# -------------------------
# 4) تدريب ومقارنة بالخط الأساسي
# -------------------------
def run_training(episodes=200, trace_len=200):
    env = BandwidthEnv(trace_length=trace_len)
    agent = DQNAgent(state_dim=2, action_dim=env.n_actions, device='cpu')
    rewards_history = []
    for ep in range(episodes):
        s = env.reset()
        total_r = 0.0
        done = False
        while not done:
            a = agent.select_action(s)
            ns, r, done, info = env.step(a)
            agent.store_transition(s, a, r, ns, done)
            agent.train_step()
            s = ns if ns is not None else s
            total_r += r
        rewards_history.append(total_r)
        if (ep+1) % 20 == 0:
            print(f"Episode {ep+1}/{episodes}, Total Reward: {total_r:.2f}, Eps: {max(agent.epsilon_final, agent.epsilon_start*np.exp(-agent.steps_done/agent.epsilon_decay)):.3f}")
    return agent, rewards_history, env

def evaluate_agent(agent, env, episodes=10):
    results = []
    for ep in range(episodes):
        s = env.reset()
        done = False
        ep_reward = 0.0
        total_rebuffer = 0.0
        chosen_bitrates = []
        while not done:
            a = agent.select_action(s)
            ns, r, done, info = env.step(a)
            ep_reward += r
            total_rebuffer += info['rebuffer']
            chosen_bitrates.append(info['chosen_bitrate'])
            s = ns if ns is not None else s
        results.append({'reward': ep_reward, 'rebuffer': total_rebuffer, 'bitrates': chosen_bitrates})
    return results

def evaluate_baseline(env, episodes=10):
    # Baseline: ثابت أعلى جودة ممكنة that is below average bandwidth, or simple heuristic:
    # Heuristic: if bandwidth > 1800 => choose highest, if > 1000 choose medium, else low
    results = []
    for ep in range(episodes):
        s = env.reset()
        done = False
        ep_reward = 0.0
        total_rebuffer = 0.0
        chosen_bitrates = []
        while not done:
            bw = env.bandwidth_trace[env.time]  # current bw
            if bw > 2000:
                a = env.n_actions - 1
            elif bw > 1200:
                a = 2
            elif bw > 600:
                a = 1
            else:
                a = 0
            ns, r, done, info = env.step(a)
            ep_reward += r
            total_rebuffer += info['rebuffer']
            chosen_bitrates.append(info['chosen_bitrate'])
        results.append({'reward': ep_reward, 'rebuffer': total_rebuffer, 'bitrates': chosen_bitrates})
    return results

# -------------------------
# 5) تنفيذ التدريب والمقارنة
# -------------------------
def main():
    episodes = 300
    trace_len = 300
    print("Starting training...")
    agent, rewards_hist, env = run_training(episodes=episodes, trace_len=trace_len)
    print("Training done. Evaluating agent...")
    agent_eval = evaluate_agent(agent, env, episodes=20)
    baseline_eval = evaluate_baseline(env, episodes=20)

    # حساب مجاميع
    agent_rewards = [x['reward'] for x in agent_eval]
    base_rewards = [x['reward'] for x in baseline_eval]
    agent_rebuf = [x['rebuffer'] for x in agent_eval]
    base_rebuf = [x['rebuffer'] for x in baseline_eval]

    print(f"Agent avg reward: {np.mean(agent_rewards):.2f}, avg rebuffer: {np.mean(agent_rebuf):.2f}")
    print(f"Baseline avg reward: {np.mean(base_rewards):.2f}, avg rebuffer: {np.mean(base_rebuf):.2f}")

    # رسم النتائج
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(rewards_hist, label='Training episode reward')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward per Episode')
    plt.legend()
    plt.subplot(1,2,2)
    plt.boxplot([agent_rewards, base_rewards], labels=['Agent', 'Baseline'])
    plt.ylabel('Eval Reward')
    plt.title('Evaluation Rewards')
    plt.tight_layout()
    outdir = "results_ab"
    os.makedirs(outdir, exist_ok=True)
    plt.savefig(os.path.join(outdir, "training_and_eval.png"))
    print(f"Plot saved to {os.path.join(outdir, 'training_and_eval.png')}")

if __name__ == "__main__":
    main()
