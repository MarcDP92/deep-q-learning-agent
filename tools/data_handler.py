import requests
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import wilcoxon
import tools.console_displayer as displayer

from binance.client import Client
from binance.exceptions import BinanceAPIException, BinanceOrderException

from settings import (
    NUM_PREV_KLINES
)

from config import (
    API_KEY,
    API_SECRET
)


def execute_order(symbol, side):
    try:
        client = Client(API_KEY, API_SECRET)

        if side == 'BUY':
            usdt = client.get_asset_balance(asset='USDT')
            qty_usdt = float(usdt['free'])

            order = client.create_order(
                symbol=symbol,
                side=Client.SIDE_BUY,
                type=Client.ORDER_TYPE_MARKET,
                quoteOrderQty=qty_usdt
            )
        else:
            btc = client.get_asset_balance(asset='BTC')
            qty_btc = float(btc['free'])

            order = client.create_order(
                symbol=symbol,
                side=Client.SIDE_SELL,
                type=Client.ORDER_TYPE_MARKET,
                quantity=qty_btc
            )
        displayer.log(order)
    except BinanceAPIException as e:
        displayer.log(e)
    except BinanceOrderException as e:
        displayer.log(e)
    except Exception as e:
        displayer.log(e)


def fetch_data(symbol, interval, limit, start_time_millis=None):
    """
    It takes in a symbol, interval, limit, and start time in
    milliseconds, and returns a dataframe of the data.
    """
    if start_time_millis is None:
        r = requests.get(f'https://api3.binance.com/api/v3/klines?'
                         f'symbol={symbol}&interval={interval}'
                         f'&limit={limit}')
    else:
        r = requests.get(f'https://api3.binance.com/api/v3/klines?'
                         f'symbol={symbol}&interval={interval}'
                         f'&limit={limit}'
                         f'&startTime={start_time_millis}')
    data = r.json()
    data = pd.DataFrame(data)
    data.columns = ['Open time', 'Open', 'High', 'Low', 'Close',
                    'Volume', 'Close time', 'Quote asset volume',
                    'Number of trades', 'Taker buy base asset volume',
                    'Taker buy quote asset volume', 'Ignore.']
    return data


def fetch_last_data(rows):
    symbol = 'BTCUSDT'
    interval = '1h'
    limit = str(rows)
    data = fetch_data(symbol, interval, limit)
    return data


def df_to_csv(data, symbol, interval, n_rows):
    """
    It takes a dataframe, a symbol, an interval and
    the number of rows as arguments and saves
    the dataframe as a csv file in the files folder.
    """
    data.to_csv(f'../files/{symbol}_{interval}_{n_rows}.csv')
    print('File generated successfuly')


def filter_useful_data(data):
    # data = data[['Open', 'High', 'Low']].astype(float)
    data = data[['Open']].astype(float)
    return data


def add_prev_klines(data):
    """
    It takes a dataframe, adds the previous klines to it,
    and then drops the first instances.
    """
    for i in range(1, NUM_PREV_KLINES+1):
        data[f'Open_m_{i}'] = data['Open'].shift(periods=i, axis=0)
    data.drop(index=range(0, NUM_PREV_KLINES), inplace=True)

    # Setting temporal order (past to present)
    all_col = list(data.columns)
    rev_col = all_col[::-1]
    data = data[rev_col]

    return data


def train_test_split(data, test_size):
    test_len = int(len(data)*test_size)
    data_train = data[:test_len]
    data_test = data[test_len:-1]
    return data_train, data_test


def scale_data(data_train, data_test):
    sc = MinMaxScaler()
    data_train = sc.fit_transform(data_train)
    data_test = sc.transform(data_test)
    return data_train, data_test


def scale_state(state):
    """
    The function takes in a state and normalizes it.
    """
    norm = np.mean(state)
    state = (state/norm - 1.0) * 100
    return state


def scale_all_states(states):
    for i in range(0, len(states)):
        states[i] = scale_state(states[i])
    return states


def get_moving_average(data, window_size):
    i = 0
    ma = []

    while i < len(data) - window_size + 1:

        # Calculate the average of current window
        window_average = round(np.sum(data[i:i+window_size]) / window_size, 2)

        # Store the average of current
        # window in moving average list
        ma.append(window_average)

        # Shift window to right by one position
        i += 1

    while len(ma) < len(data):
        ma.insert(0, 0.0)

    return ma


def split_qvalues(qvalues):
    qvalues0 = []
    qvalues1 = []
    qvalues2 = []
    for qvalues_step in qvalues:
        qvalues0.append(qvalues_step[0])
        qvalues1.append(qvalues_step[1])
        qvalues2.append(qvalues_step[2])
    return qvalues0, qvalues1, qvalues2


def from_actions_to_buy_sell(actions, prices):
    buy_sell = pd.DataFrame(columns=['timestep', 'action', 'price'])
    buy_sell.loc[0, 'timestep'] = 0
    buy_sell.loc[0, 'action'] = actions[0]
    buy_sell.loc[0, 'price'] = prices[0]
    for i in range(1, len(actions)):
        buy_sell.loc[i, 'timestep'] = i
        if actions[i] == 1:
            buy_sell.loc[i, 'action'] = 1
        elif actions[i] == 0 and actions[i-1] != 0:
            buy_sell.loc[i, 'action'] = 2
        else:
            buy_sell.loc[i, 'action'] = 0
        buy_sell.loc[i, 'price'] = prices[i]
    return buy_sell


def get_operations(buy_sell):
    success_ops = 0
    total_ops = 0
    price_buy = -1
    price_sell = -1
    for i in range(0, len(buy_sell)):
        if buy_sell.loc[i, 'action'] == 1:
            price_buy = buy_sell.loc[i, 'price']
        if buy_sell.loc[i, 'action'] == 2:
            price_sell = buy_sell.loc[i, 'price']
            if price_buy < price_sell:
                success_ops += 1
            total_ops += 1
    return success_ops, total_ops


def get_strategy(prices, initial_money):
    """
    It takes a list of prices and an initial amount of money, and returns
    a list of the amount of money you would have at each point in time if
    you invested in the stock at the beginning and sold it at the end.
    """
    # Adding the initial money
    strategy = []
    strategy.append(initial_money)
    current_money = initial_money

    # The previous price is the first one
    prev_price = prices[0]

    for i in range(1, len(prices)):
        # Calculating the difference of prices
        current_price = prices[i]
        diff = current_price - prev_price
        diff_perc = diff / prev_price

        # Updating the current money available
        prev_price = current_price
        current_money += current_money * diff_perc
        strategy.append(current_money)

    return strategy


def hypothesis_test(x, y):
    """
    It takes two lists of numbers, and returns
    the p-value of the Wilcoxon signed-rank test.
    """
    y = y[0:len(x)]
    w, p = wilcoxon(x, y, alternative='greater')
    displayer.hypothesis(p)

# To generate a new csv file
# if __name__ == '__main__':
    # symbol = 'BTCUSDT'
    # interval = '1h'
    # limit = '1000'
    # start_time = '1646089200000'
    # data = fetch_data(symbol, interval, limit, start_time)
    # n_rows = len(data)
    # df_to_csv(data, symbol, interval, n_rows)
    # New Data
    # data = pd.read_csv('../files/historical.csv')
    # index_start = data[data['Open time'] == 1606780800000].index.values[0]
    # index_end = index_start + 6999
    # data = data.loc[index_start:index_end,:]
    # n_rows = len(data)
    # df_to_csv(data, 'BTCUSDT', '1h', str(n_rows))
