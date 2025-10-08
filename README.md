# Deep Q-Learning Agent for Cryptocurrency Trading

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-red)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A Deep Reinforcement Learning trading bot for cryptocurrency markets using Deep Q-Learning (DQN) to create optimal trading policies. This project applies state-of-the-art reinforcement learning techniques to real-world BTC/USDT market data, achieving a **61.1% success rate** with MLP architecture.

## 🎯 Overview

This project explores the application of Deep Q-Learning to cryptocurrency trading, inspired by Xiang Gao's research on "Deep reinforcement learning for time series: playing idealized trading games". While the original research used synthetic procedurally generated data, this implementation uses **real market data** from the BTC/USDT trading pair to evaluate the practical effectiveness of DQN in cryptocurrency trading.

### Key Features

- **Real-world application**: Uses actual BTC/USDT market data instead of synthetic data
- **Deep Q-Learning implementation**: State-of-the-art reinforcement learning algorithm
- **Multiple architectures**: Support for MLP and LSTM neural network architectures
- **Live trading mode**: Integration with Binance API for real-time trading
- **Performance metrics**: Comprehensive evaluation with 61.1% success rate
- **Statistical testing**: Wilcoxon hypothesis test to compare strategies
- **Complete visualizations**: Training, testing, and strategy analysis plots

## 🧠 How It Works

The agent learns optimal trading strategies by:

1. **Observing** the market state (price movements, volume, indicators)
2. **Taking actions** (buy, sell, or hold)
3. **Receiving rewards** based on trading outcomes
4. **Learning** optimal policies through the Q-learning algorithm

The Deep Q-Network approximates the Q-function, which estimates the expected future rewards for each action in a given state.

### Action Space

The agent can take three discrete actions:
- **0 - Sell (Cash)**: Sell BTC and obtain USDT
- **1 - Buy (Long)**: Purchase BTC with available USDT
- **2 - Hold**: Maintain current position

### State Representation

The agent observes market conditions through:
- Historical price data (OHLCV - Open, High, Low, Close, Volume)
- 40 previous candlesticks for temporal context
- Portfolio state (holdings, cash, position)

### Reward Function

Rewards are calculated based on:
- Price differences between timesteps
- Transaction costs (0.1% trading fee)
- Buy operation penalty (COST_BUY)

## 📊 Results

- **Success Rate**: 61.1% (using MLP architecture)
- **Market Pair**: BTC/USDT
- **Data Source**: Real cryptocurrency market data (Binance)
- **Benchmark**: Compared against Xiang Gao's research methodology
- **Strategy Comparison**: Bot vs Buy-and-Hold using Wilcoxon test

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- PyTorch 1.9+
- Binance account (for live mode)
- NVIDIA GPU (optional, but recommended for training)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/MarcDP92/deep-q-learning-agent.git
cd deep-q-learning-agent
```

2. Create and activate a virtual environment (optional but recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Configuration

#### API Keys Setup (Required for Live Mode)

1. Create a `config.py` file in the root directory:
```python
# config.py
API_KEY = 'your_binance_api_key_here'
API_SECRET = 'your_binance_api_secret_here'
```

2. **IMPORTANT**: Never commit `config.py` to the repository. It's already in `.gitignore`.

3. Get your Binance API keys from: [Binance API Management](https://www.binance.com/en/my/settings/api-management)

#### Model Parameters

Edit the `settings.py` file to adjust model parameters:

```python
# Model architecture
MODEL_ARCH = 'MLP'  # Options: 'MLP', 'LSTM'

# Training hyperparameters
NUM_EPISODES_TRAIN = 3
LEARNING_RATE = 0.00203021
BATCH_SIZE = 32

# Reinforcement Learning parameters
GAMMA = 0.8  # Discount factor
EPSILON_START = 1  # Initial exploration
EPSILON_END = 0.01
EPSILON_DECAY = 0.000085

# Environment settings
INITIAL_MONEY = 1000  # Initial capital
TRADE_FEE = 0.001  # Trading fee (0.1%)
```

### Usage

#### Training the Agent

```bash
python app.py
```

By default, the script will train a new model with the parameters defined in `settings.py`. Make sure to configure:

```python
LOAD_MODEL = False  # Train from scratch
SAVE_MODEL = True   # Save trained model
LIVE_MODE = False   # Disable live mode
```

#### Evaluating a Pretrained Model

```python
LOAD_MODEL = True   # Load existing model
SAVE_MODEL = False
LIVE_MODE = False
```

#### Live Trading Mode

⚠️ **WARNING**: Live mode executes real operations on Binance. Use at your own risk.

```python
LIVE_MODE = True
LOAD_MODEL = True
```

Configure Binance credentials in `tools/data_handler.py`.

## 📁 Project Structure

```
deep-q-learning-agent/
├── qlearning/              # Deep Q-Learning modules
│   ├── agent.py           # DQN agent that selects actions
│   ├── environment.py     # Trading environment and reward calculation
│   ├── model.py           # MLP and LSTM architectures
│   ├── replay_memory.py   # Experience replay buffer
│   ├── experience.py      # Experience structure (namedtuple)
│   ├── greedy_strategy.py # Epsilon-greedy strategy
│   ├── qvalues.py         # Q-values calculation
│   └── tensor_processing.py # Tensor processing utilities
├── tools/                 # Utilities and helpers
│   ├── data_handler.py    # Data loading and processing
│   ├── console_displayer.py # Logging and display
│   ├── visualizer.py      # Plot generation
│   └── metrics.py         # Metrics tracking
├── files/                 # Data directory
│   ├── train.csv          # Training data (1k rows)
│   ├── train_large.csv    # Extended training data (7k rows)
│   ├── test.csv           # Test data
│   ├── test_up.csv        # Test data (bull market)
│   ├── test_down.csv      # Test data (bear market)
│   └── result/            # Saved trained models
├── app.py                 # Main script
├── settings.py            # Global configuration
├── requirements.txt       # Python dependencies
├── docker-compose.yml     # Docker configuration
├── Dockerfile             # Docker image
└── README.md              # This file
```

## 🔬 Methodology

### Neural Network Architectures

#### MLP (Multi-Layer Perceptron)
- **Input layer**: State representation (41 features)
- **Hidden layers**: 4 fully connected layers with 16 units each
- **Activation**: ReLU in hidden layers
- **Output layer**: 3 Q-values (one per action)

#### LSTM (Long Short-Term Memory)
- **LSTM layer**: Processes temporal sequences with hidden size of 50
- **Hidden layers**: 4 fully connected layers with 16 units
- **Output layer**: 3 Q-values

### Deep Q-Learning Algorithm

1. **Experience Replay**: Stores experiences (s, a, r, s') in replay memory
2. **Target Network**: Target network updated every `TARGET_UPDATE` episodes
3. **Epsilon-Greedy**: Balance between exploration and exploitation with exponential decay
4. **Bellman Equation**: Q-value update: Q(s,a) = r + γ·max(Q(s',a'))

### Data Preprocessing

- **Normalization**: Feature scaling of all states
- **Temporal window**: 40 previous candlesticks added to each state
- **OHLCV data**: Open, High, Low, Close, Volume from Binance API

## 📈 Visualizations

The project generates multiple plots to analyze performance:

- **Training metrics**: MSE loss, rewards per episode, available capital
- **Test metrics**: Actions taken, capital evolution, Q-values
- **Strategy comparison**: Bot vs Buy-and-Hold with Wilcoxon test
- **Datasets**: Visualization of train and test data

Enable/disable visualizations in `settings.py`:
```python
PLOT_DATASETS = True
PLOT_TRAINING_SUMMARY = True
PLOT_TEST_SUMMARY = True
PLOT_HYPOTHESIS_TEST = True
```

## 🛠️ Technologies Used

- **PyTorch**: Deep learning framework
- **NumPy**: Numerical computation
- **Pandas**: Data manipulation and analysis
- **Matplotlib**: Visualization
- **scikit-learn**: Metrics and preprocessing
- **python-binance**: Binance API integration
- **Docker**: Containerization

## 🐳 Docker

Run the project in a Docker container:

```bash
docker-compose up --build
```

## 📚 References

This project is inspired by:

**Xiang Gao**. "Deep reinforcement learning for time series: playing idealized trading games"

### Key differences from the original research:
- Uses **real cryptocurrency market data** instead of synthetic data
- Applied to **BTC/USDT trading pair**
- Focused on **practical trading scenarios**
- Includes **live trading mode** with Binance API
- Implements **statistical hypothesis testing** for validation

## 🤝 Contributing

Contributions are welcome! For major changes:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Disclaimer

**This project is for educational and research purposes only.** Cryptocurrency trading involves substantial risk of loss. This bot should NOT be used for actual trading without proper risk management and thorough testing. Past performance does not guarantee future results.

**IMPORTANT**: The author is not responsible for any financial losses resulting from the use of this software. Use it at your own risk.

## 👤 Author

**Marc Dabad Planas**

- GitHub: [@MarcDP92](https://github.com/MarcDP92)

## 🙏 Acknowledgments

- Xiang Gao for the foundational research on DQN for trading
- La Salle Barcelona University for providing the space and opportunity to develop this project
- Jordi Peralta for being an excellent tutor and guide for this project

## 🔧 Troubleshooting

### Error: "CUDA out of memory"
```python
# In app.py, change device to CPU
device = 'cpu'
```

### Error connecting to Binance API
- Verify your API credentials in `tools/data_handler.py`
- Ensure trading permissions are enabled
- Check IP restrictions if necessary

### Inconsistent results
- Fix the seed in `settings.py`: `SEED = 42`
- Ensure `set_seeds()` runs before training

## 📧 Contact

For questions, suggestions, or collaboration opportunities, please open an issue on GitHub.

---

⭐ If you find this project useful, consider giving it a star on GitHub!