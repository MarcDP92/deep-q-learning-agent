import matplotlib.pyplot as plt
import tools.data_handler as dater


class Visualizer():

    def plot_datasets(self, train, test):
        '''
        Plots the data used in train and test.
        '''
        plt.figure(figsize=(16, 10), num='Datasets')
        plt.suptitle('Train vs Test')
        plt.subplot(2, 1, 1)
        self.plot_metric(train, 'Price Train')
        plt.subplot(2, 1, 2)
        self.plot_metric(test, 'Price Test')
        plt.savefig('files/result/datasets.png')
        plt.show()

    def plot_metric(self, values, name):
        '''
        Plots a single metric.
        '''
        plt.title(f'{name}')
        plt.ylabel(f'{name}')
        if 'MSE' in name:
            plt.yscale('log')
        plt.plot(range(1, len(values)+1), values, '-')

    def plot_results_test(self, prices, money, name1, name2, ax1, actions):
        '''
        Plots the result of test in terms of money and actions.
        '''

        # Getting num of values in money
        t = range(0, len(money))
        prices = prices[0:len(money)]

        # Plot prices
        color = 'tab:blue'
        ax1.set_xlabel('')
        ax1.set_ylabel(f'{name1}', color=color)
        ax1.plot(t, prices, color=color)
        ax1.tick_params(axis='y', labelcolor=color)

        # Plot longs and shorts
        long_actions = actions[actions['action'] == 1]
        space_filler = long_actions['price'].mean() * 0.016
        ax1.scatter(long_actions['timestep'],
                    long_actions['price'] + space_filler,
                    c='green', marker=7)
        short_actions = actions[actions['action'] == 2]
        ax1.scatter(short_actions['timestep'],
                    short_actions['price'] + space_filler,
                    c='red', marker=7)

        # Plot money in twin x axis
        ax2 = ax1.twinx()

        color = 'tab:green'
        ax2.set_ylabel(f'{name2}', color=color)
        ax2.plot(t, money, color=color)
        ax2.tick_params(axis='y', labelcolor=color)

        ax1.set_title(f'{name1} and {name2}')

    def plot_metric_twin(self, values1, values2, name1, name2, ax1):
        '''
        Plots 2 variables in the same axes, but in different scale.
        '''
        t = range(0, len(values1))

        color = 'tab:blue'
        ax1.set_xlabel('')
        ax1.set_ylabel(f'{name1}', color=color)
        ax1.plot(t, values1, color=color)
        ax1.tick_params(axis='y', labelcolor=color)

        ax2 = ax1.twinx()

        color = 'tab:green'
        ax2.set_ylabel(f'{name2}', color=color)
        ax2.plot(t, values2, color=color)
        ax2.tick_params(axis='y', labelcolor=color)

        ax1.set_title(f'{name1} and {name2}')

    def plot_metrics_train(self, mse, mse_all, accum_rewards, money):
        '''
        Plots all train metrics.
        '''
        plt.figure(figsize=(16, 10), num='Train Summary')
        plt.suptitle('Train Summary')
        plt.subplot(3, 1, 1)
        self.plot_metric(mse, 'MSE Episode')
        plt.subplot(3, 1, 2)
        self.plot_metric(mse_all, 'MSE All Steps')
        plt.subplot(3, 1, 3)
        ax1 = plt.subplot(3, 1, 3).axes
        self.plot_metric_twin(accum_rewards, money, 'Rewards', 'Money', ax1)
        plt.savefig('files/result/training_summary.png')
        plt.show()

    def plot_metrics_test(self, actions, price, money, qvalues, rewards):
        '''
        Plots all test metrics.
        '''
        q0, q1, q2 = dater.split_qvalues(qvalues)
        plt.figure(figsize=(16, 10), num='Test Summary')
        plt.suptitle('Test Summary')
        plt.subplot(3, 1, 1)
        ax1 = plt.subplot(3, 1, 1).axes
        self.plot_results_test(price, money, 'Price', 'Money', ax1, actions)
        plt.subplot(3, 1, 2)
        ax1 = plt.subplot(3, 1, 2).axes
        self.plot_results_test(price, rewards, 'Price',
                               'Rewards', ax1, actions)
        plt.subplot(3, 1, 3)
        self.plot_metric(q0, 'Qvalues')
        self.plot_metric(q1, 'Qvalues')
        self.plot_metric(q2, 'Qvalues')
        plt.legend(['Cash', 'Buy', 'Hold'])
        plt.savefig('files/result/test_summary.png')
        plt.show()

    def plot_hypothesis_test(self, money, buy_hold):
        '''
        Plots all the info regarding the Wilcoxon test.
        '''
        plt.figure(figsize=(16, 10), num='Hypothesis Test')
        plt.suptitle('Hypothesis Test')
        plt.subplot(3, 2, 1)
        plt.title('Bot Strategy')
        plt.ylabel('Frequency')
        plt.hist(money, bins=20)
        plt.subplot(3, 2, 2)
        plt.title('Buy & Hold Strategy')
        plt.ylabel('Frequency')
        plt.hist(buy_hold, bins=20)
        plt.subplot(3, 2, 3)
        plt.boxplot(money, vert=False)
        plt.subplot(3, 2, 4)
        plt.boxplot(buy_hold, vert=False)
        plt.subplot(3, 1, 3)
        self.plot_metric(buy_hold, 'Money')
        self.plot_metric(money, 'Money')
        plt.title('Strategies')
        plt.legend(['Buy & Hold', 'Bot'])
        plt.savefig('files/result/hypothesis.png')
        plt.show()
