"""
=============================================================
  Stock Trading DQN Agent
  Course Assignment: Reinforcement Learning
=============================================================

PURPOSE:
  Train a Deep Q-Network (DQN) agent to make Buy, Sell, or
  Hold decisions on Apple (AAPL) stock using real historical
  price data downloaded from Yahoo Finance.

REQUIREMENTS:
  pip install yfinance gymnasium torch numpy matplotlib pandas scikit-learn

RUN:
  python trading_agent.py
=============================================================
"""

# ── Standard library ──────────────────────────────────────
import random
import warnings
warnings.filterwarnings("ignore")
from collections import deque

# ── Third-party libraries ─────────────────────────────────
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler


# ─────────────────────────────────────────────────────────
# 1. HYPERPARAMETERS
# ─────────────────────────────────────────────────────────
TICKER          = "AAPL"          # Stock to trade
START_DATE      = "2018-01-01"    # Historical data start
END_DATE        = "2023-12-31"    # Historical data end
INITIAL_BALANCE = 10_000.0        # Starting cash ($10,000)
EPISODES        = 50              # Training episodes (full passes over data)
BATCH_SIZE      = 64              # Samples per training step
GAMMA           = 0.95            # Discount factor for future rewards
LR              = 1e-3            # Learning rate
MEMORY_SIZE     = 5_000           # Replay buffer size
EPS_START       = 1.0             # Starting exploration rate
EPS_END         = 0.01            # Minimum exploration rate
EPS_DECAY       = 0.995           # Exploration decay per episode
TARGET_UPDATE   = 5               # Episodes between target network syncs
WINDOW_SIZE     = 10              # Days of price history the agent sees


# ─────────────────────────────────────────────────────────
# 2. DATA PIPELINE
#    Downloads and preprocesses real stock data from Yahoo Finance.
#    Creates technical indicators as features for the agent.
# ─────────────────────────────────────────────────────────
def download_and_prepare_data(ticker, start, end):
    """
    Download stock data and engineer features:
      - Close, Open, High, Low, Volume (raw OHLCV)
      - MA5, MA20     : 5-day and 20-day moving averages
      - Daily Return  : % change from previous day
      - Volatility    : 5-day rolling standard deviation
    """
    print(f"\n[DATA] Downloading {ticker} data from Yahoo Finance...")
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)

    if df.empty:
        raise ValueError("No data downloaded. Check your internet connection.")

    # Flatten multi-level columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # ── Feature Engineering ───────────────────────────────
    df["MA5"]        = df["Close"].rolling(window=5).mean()
    df["MA20"]       = df["Close"].rolling(window=20).mean()
    df["DailyReturn"] = df["Close"].pct_change()
    df["Volatility"] = df["DailyReturn"].rolling(window=5).std()

    # Drop rows with NaN (caused by rolling windows)
    df.dropna(inplace=True)
    df.reset_index(inplace=True)

    print(f"[DATA] Downloaded {len(df)} trading days ({start} to {end})")
    print(f"[DATA] Features: {list(df.columns)}")
    print(f"[DATA] Date range: {df['Date'].iloc[0].date()} → {df['Date'].iloc[-1].date()}\n")

    return df


def normalize_data(df):
    """Scale all numeric features to [0, 1] range for neural network stability."""
    feature_cols = ["Close", "Open", "High", "Low", "Volume",
                    "MA5", "MA20", "DailyReturn", "Volatility"]
    scaler = MinMaxScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    return df, scaler, feature_cols


# ─────────────────────────────────────────────────────────
# 3. TRADING ENVIRONMENT
#    A custom RL environment that simulates stock trading.
#
#    STATE  : Last WINDOW_SIZE days of price features + 
#             current portfolio value + shares held
#    ACTIONS: 0 = Hold, 1 = Buy, 2 = Sell
#    REWARD : Change in total portfolio value after action
# ─────────────────────────────────────────────────────────
class TradingEnvironment:
    def __init__(self, df, feature_cols, initial_balance=INITIAL_BALANCE):
        self.df              = df
        self.feature_cols    = feature_cols
        self.initial_balance = initial_balance
        self.n_features      = len(feature_cols)
        # State size = (window * features) + balance + shares_held
        self.state_size      = WINDOW_SIZE * self.n_features + 2
        self.action_size     = 3   # 0=Hold, 1=Buy, 2=Sell
        self.reset()

    def reset(self):
        """Reset environment to beginning of data."""
        self.current_step    = WINDOW_SIZE
        self.balance         = self.initial_balance
        self.shares_held     = 0
        self.total_value     = self.initial_balance
        self.buy_price       = 0.0
        return self._get_state()

    def _get_state(self):
        """
        Build the state vector:
          - Flattened price features for last WINDOW_SIZE days
          - Normalized current balance
          - Shares held (normalized)
        """
        window = self.df[self.feature_cols].iloc[
            self.current_step - WINDOW_SIZE : self.current_step
        ].values.flatten()

        balance_norm = self.balance / self.initial_balance
        shares_norm  = self.shares_held / 100.0

        return np.concatenate([window, [balance_norm, shares_norm]])

    def _get_actual_price(self):
        """Get the actual (un-normalized) close price at current step."""
        return float(self.df["ActualClose"].iloc[self.current_step])

    def step(self, action):
        """
        Execute action and return (next_state, reward, done).
        Actions: 0=Hold, 1=Buy all affordable shares, 2=Sell all shares
        """
        current_price = self._get_actual_price()
        prev_value    = self.balance + self.shares_held * current_price

        # ── Execute action ────────────────────────────────
        if action == 1:   # BUY
            if self.balance >= current_price:
                shares_to_buy    = int(self.balance // current_price)
                self.shares_held += shares_to_buy
                self.balance     -= shares_to_buy * current_price
                self.buy_price    = current_price

        elif action == 2:  # SELL
            if self.shares_held > 0:
                self.balance    += self.shares_held * current_price
                self.shares_held = 0

        # Move to next day
        self.current_step += 1
        done = self.current_step >= len(self.df) - 1

        # ── Calculate reward ──────────────────────────────
        next_price      = self._get_actual_price()
        self.total_value = self.balance + self.shares_held * next_price
        reward          = (self.total_value - prev_value) / self.initial_balance

        return self._get_state(), reward, done


# ─────────────────────────────────────────────────────────
# 4. REPLAY MEMORY
# ─────────────────────────────────────────────────────────
class ReplayMemory:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


# ─────────────────────────────────────────────────────────
# 5. Q-NETWORK
#    Maps state → Q-values for [Hold, Buy, Sell]
# ─────────────────────────────────────────────────────────
class QNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super(QNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_size)
        )

    def forward(self, x):
        return self.network(x)


# ─────────────────────────────────────────────────────────
# 6. DQN AGENT
# ─────────────────────────────────────────────────────────
class DQNAgent:
    ACTION_NAMES = {0: "HOLD", 1: "BUY ", 2: "SELL"}

    def __init__(self, state_size, action_size):
        self.state_size  = state_size
        self.action_size = action_size
        self.epsilon     = EPS_START
        self.device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[INFO] Using device: {self.device}")

        self.online_net = QNetwork(state_size, action_size).to(self.device)
        self.target_net = QNetwork(state_size, action_size).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=LR)
        self.criterion = nn.SmoothL1Loss()   # Huber loss — more stable than MSE
        self.memory    = ReplayMemory(MEMORY_SIZE)

    def select_action(self, state):
        """Epsilon-greedy: explore randomly or exploit learned Q-values."""
        if random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.online_net(state_t).argmax().item()

    def remember(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)

    def train_step(self):
        if len(self.memory) < BATCH_SIZE:
            return None

        batch                                    = self.memory.sample(BATCH_SIZE)
        states, actions, rewards, next_states, dones = zip(*batch)

        states      = torch.FloatTensor(np.array(states)).to(self.device)
        actions     = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards     = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones       = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        current_q  = self.online_net(states).gather(1, actions)
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(1, keepdim=True)[0]
            target_q   = rewards + GAMMA * max_next_q * (1 - dones)

        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), 1.0)
        self.optimizer.step()
        return loss.item()

    def update_target_network(self):
        self.target_net.load_state_dict(self.online_net.state_dict())

    def decay_epsilon(self):
        self.epsilon = max(EPS_END, self.epsilon * EPS_DECAY)

    def save(self, path="trading_dqn.pth"):
        torch.save(self.online_net.state_dict(), path)
        print(f"[INFO] Model saved → {path}")

    def load(self, path="trading_dqn.pth"):
        self.online_net.load_state_dict(
            torch.load(path, map_location=self.device, weights_only=True)
        )
        print(f"[INFO] Model loaded ← {path}")


# ─────────────────────────────────────────────────────────
# 7. PLOTTING FUNCTIONS
# ─────────────────────────────────────────────────────────
def plot_training(episode_returns, filename="training_progress.png"):
    """Plot portfolio value over training episodes."""
    plt.figure(figsize=(10, 5))
    plt.plot(episode_returns, alpha=0.4, color="steelblue", label="Episode Return")
    if len(episode_returns) >= 5:
        avg = [np.mean(episode_returns[max(0, i-5):i+1]) for i in range(len(episode_returns))]
        plt.plot(avg, color="darkorange", linewidth=2, label="5-ep Average")
    plt.axhline(y=0, color="red", linestyle="--", alpha=0.5, label="Break Even")
    plt.xlabel("Episode")
    plt.ylabel("Portfolio Return (%)")
    plt.title(f"{TICKER} Trading DQN Agent — Training Progress")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"[PLOT] Saved → {filename}")


def plot_trades(df, buy_steps, sell_steps, final_value, filename="trade_activity.png"):
    """Plot stock price with buy/sell markers on the last episode."""
    fig, ax = plt.subplots(figsize=(14, 6))

    dates  = df["Date"].values
    prices = df["ActualClose"].values

    ax.plot(dates, prices, color="gray", linewidth=1, alpha=0.8, label="AAPL Close Price")

    if buy_steps:
        buy_dates  = [dates[s] for s in buy_steps if s < len(dates)]
        buy_prices = [prices[s] for s in buy_steps if s < len(prices)]
        ax.scatter(buy_dates, buy_prices, color="green", marker="^",
                   s=80, zorder=5, label="BUY")

    if sell_steps:
        sell_dates  = [dates[s] for s in sell_steps if s < len(dates)]
        sell_prices = [prices[s] for s in sell_steps if s < len(prices)]
        ax.scatter(sell_dates, sell_prices, color="red", marker="v",
                   s=80, zorder=5, label="SELL")

    ax.set_title(f"{TICKER} — Agent Trade Activity (Final Portfolio: ${final_value:,.2f})", fontsize=13)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"[PLOT] Saved → {filename}")


def plot_portfolio(portfolio_values, dates, filename="portfolio_value.png"):
    """Plot portfolio value over time during the final evaluation episode."""
    plt.figure(figsize=(12, 5))
    plt.plot(dates[:len(portfolio_values)], portfolio_values,
             color="purple", linewidth=1.5, label="Portfolio Value")
    plt.axhline(y=INITIAL_BALANCE, color="gray", linestyle="--",
                alpha=0.7, label=f"Initial ${INITIAL_BALANCE:,.0f}")
    plt.fill_between(dates[:len(portfolio_values)], INITIAL_BALANCE,
                     portfolio_values,
                     where=[v >= INITIAL_BALANCE for v in portfolio_values],
                     alpha=0.2, color="green", label="Profit")
    plt.fill_between(dates[:len(portfolio_values)], INITIAL_BALANCE,
                     portfolio_values,
                     where=[v < INITIAL_BALANCE for v in portfolio_values],
                     alpha=0.2, color="red", label="Loss")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value (USD)")
    plt.title(f"{TICKER} — Portfolio Value Over Time")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"[PLOT] Saved → {filename}")


# ─────────────────────────────────────────────────────────
# 8. TRAINING LOOP
# ─────────────────────────────────────────────────────────
def train(env, agent):
    print("=" * 60)
    print("  Stock Trading DQN Agent — Training Started")
    print("=" * 60)
    print(f"  Stock        : {TICKER}")
    print(f"  Episodes     : {EPISODES}")
    print(f"  Initial Cash : ${INITIAL_BALANCE:,.0f}")
    print(f"  Window Size  : {WINDOW_SIZE} days")
    print("=" * 60 + "\n")

    episode_returns = []

    for episode in range(1, EPISODES + 1):
        state = env.reset()
        total_reward = 0

        while True:
            action               = agent.select_action(state)
            next_state, reward, done = env.step(action)
            agent.remember(state, action, reward, next_state, float(done))
            agent.train_step()
            state        = next_state
            total_reward += reward
            if done:
                break

        agent.decay_epsilon()
        episode_returns.append(total_reward * 100)

        if episode % TARGET_UPDATE == 0:
            agent.update_target_network()

        final_val   = env.total_value
        pct_return  = ((final_val - INITIAL_BALANCE) / INITIAL_BALANCE) * 100
        print(f"  Episode {episode:3d}/{EPISODES} | "
              f"Portfolio: ${final_val:9,.2f} | "
              f"Return: {pct_return:+6.2f}% | "
              f"Epsilon: {agent.epsilon:.3f}")

    return episode_returns


# ─────────────────────────────────────────────────────────
# 9. EVALUATION — Run one full episode with no exploration
# ─────────────────────────────────────────────────────────
def evaluate(env, agent, df):
    """Run agent with epsilon=0 and record all trades."""
    agent.epsilon = 0.0
    state         = env.reset()
    buy_steps, sell_steps = [], []
    portfolio_values      = []

    print("\n" + "=" * 60)
    print("  EVALUATION — Agent Trading (No Exploration)")
    print("=" * 60)

    action_counts = {0: 0, 1: 0, 2: 0}

    while True:
        action               = agent.select_action(state)
        action_counts[action] += 1
        next_state, reward, done = env.step(action)

        step = env.current_step - 1
        if action == 1:
            buy_steps.append(step)
        elif action == 2:
            sell_steps.append(step)

        portfolio_values.append(env.total_value)
        state = next_state

        if done:
            break

    final_value = env.total_value
    pct_return  = ((final_value - INITIAL_BALANCE) / INITIAL_BALANCE) * 100

    print(f"\n  ── Final Results ──────────────────────────")
    print(f"  Initial Balance : ${INITIAL_BALANCE:>10,.2f}")
    print(f"  Final Value     : ${final_value:>10,.2f}")
    print(f"  Total Return    : {pct_return:>+10.2f}%")
    print(f"  BUY  actions    : {action_counts[1]:>5}")
    print(f"  SELL actions    : {action_counts[2]:>5}")
    print(f"  HOLD actions    : {action_counts[0]:>5}")
    print(f"  ───────────────────────────────────────────\n")

    dates = df["Date"].values
    plot_trades(df, buy_steps, sell_steps, final_value)
    plot_portfolio(portfolio_values, dates)

    return final_value, pct_return


# ─────────────────────────────────────────────────────────
# 10. MAIN — Entry point
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":

    # ── Step A: Download and prepare data ─────────────────
    df, scaler, feature_cols = None, None, None
    raw_df = download_and_prepare_data(TICKER, START_DATE, END_DATE)

    # Keep actual close price for trade plotting (before scaling)
    raw_df["ActualClose"] = raw_df["Close"].copy()

    # Normalize features
    scaled_df, scaler, feature_cols = normalize_data(raw_df.copy())

    # Add ActualClose back (unscaled) for plotting
    scaled_df["ActualClose"] = raw_df["ActualClose"].values
    scaled_df["Date"]        = raw_df["Date"].values

    # ── Step B: Create environment and agent ──────────────
    env   = TradingEnvironment(scaled_df, feature_cols)
    agent = DQNAgent(env.state_size, env.action_size)

    # ── Step C: Train ─────────────────────────────────────
    episode_returns = train(env, agent)

    # ── Step D: Save model ────────────────────────────────
    agent.save()

    # ── Step E: Plot training progress ────────────────────
    plot_training(episode_returns)

    # ── Step F: Evaluate trained agent ────────────────────
    final_value, pct_return = evaluate(env, agent, scaled_df)

    print("\n[DONE] Training complete! Check these files in your folder:")
    print("  • trading_dqn.pth        — saved model weights")
    print("  • training_progress.png  — learning curve")
    print("  • trade_activity.png     — buy/sell markers on price chart")
    print("  • portfolio_value.png    — portfolio value over time")
    print("\nTake screenshots of all charts and this terminal for your report!\n")
