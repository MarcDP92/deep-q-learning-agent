# LIVE
LIVE_MODE = True

# MODEL TRAINING SETTINGS
INPUT_SIZE = 41  # Instance's size
OUTPUT_SIZE = 3  # Number of actions
BATCH_SIZE = 32  # Batch of experiences to feed into Policy Network
LEARNING_RATE = 0.00203021  # Learning rate for Gradient Descent of Policy Network
NUM_EPISODES_TRAIN = 3  # Number of epochs for the Agent's training
MODEL_ARCH = 'MLP'  # OPTIONS {MLP, LSTM}
DATA_PATH = 'files/'
TRAIN_FILENAME = 'train_large.csv'  # OPTIONS {train.csv, train_large.csv}
TEST_FILENAME = 'test.csv'  # OPTIONS {test.csv, test_up.csv, test_down.csv}
SEED = 42  # Seed for all pytorch's parameters

# REINFORCEMENT LEARNING
GAMMA = 0.8  # Discount rate for future rewards
COST_BUY = 33  # Cost to reward calculation for Buy action
EPSILON_START = 1  # Initial value of epsilon (Greedy Strategy)
EPSILON_END = 0.01  # Minimum value of epsilon (Greedy Strategy)
EPSILON_DECAY = 0.000085  # Decay rate for each step (Greedy Strategy)
TARGET_UPDATE = 1  # When we update the target network weights
MEMORY_SIZE = 10000  # Size of replay memory (number of experiences)

# HYPOTHESIS
ALFA = 0.05

# MLP SETTINGS
UNITS_PER_LAYER = 16

# LSTM SETTINGS
HIDDEN_SIZE_LSTM = 50

# TEST SETTINGS
NUM_EPISODES_TEST = 1  # Number of rounds the Agent has for the test data

# DATA SETTINGS
NUM_PREV_KLINES = 40

# ENVIRONMENT SETTINGS
TRADE_FEE = 0.00100  # Fee of the trading platform (%)
INITIAL_MONEY = 1000  # How much money has the bot initially
MONEY_LIMIT = 10  # When is lower than this value we stop the agent

# VIZ DATA
PLOT_DATASETS = True  # Train and test
PLOT_TRAINING_SUMMARY = True  # Training metrics
PLOT_TEST_SUMMARY = True  # Evaluation metrics
PLOT_HYPOTHESIS_TEST = True  # Wilcoxon test metrics

# PRINT DATA ON CONSOLE
PRINT_STEP_TRAINING = False
PRINT_TRAINING_SUMMARY = True

# IO MODEL
LOAD_MODEL = True  # Load pretrained model
SAVE_MODEL = False  # Save trained model
PATH_MODEL = 'files/result/'  # Path to store file
FILENAME_MODEL = f'{NUM_EPISODES_TRAIN}_episodes_{MODEL_ARCH}.pt'  # Filename
