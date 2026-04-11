import torch
import torch.nn as nn
import torch.utils.data as data
import numpy as np
import pandas as pd
import os
from datetime import datetime
import time
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader
from collections import Counter

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class FNN(nn.Module):
    '''
    Feedforward neural network formulated specificially for the 
    IMDB review dataset
    '''
    def __init__(self, hidden_sizes, 
                 input_size, 
                 lr, 
                 dataset, 
                 num_epochs=100,
                 dropout=False, 
                 dropout_rate=0.5, 
                 weight_decay=0.0, 
                 kfolds=0,
                 batch_size = 100,
                 seed=96):
        super(FNN, self).__init__()

        if dropout:
            self.model = nn.Sequential(
                nn.Linear(input_size, hidden_sizes[0]),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(hidden_sizes[0], hidden_sizes[1]),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(hidden_sizes[1], 2)
            )
        else:
            self.model = nn.Sequential(
                nn.Linear(input_size, hidden_sizes[0]),
                nn.ReLU(),
                nn.Linear(hidden_sizes[0], hidden_sizes[1]),
                nn.ReLU(),
                nn.Linear(hidden_sizes[1], 2)
            )

        self.loss_fn = nn.CrossEntropyLoss()
        self.num_epochs = num_epochs
        self.kfolds=kfolds
        self.batch_size = batch_size
        self.rand = torch.manual_seed(seed)
        self.X_all, self.y_all = dataset

        tensor_ds = data.TensorDataset(
            torch.tensor(self.X_all, dtype=torch.float32),
            torch.tensor(self.y_all, dtype=torch.long)
        )
        self.optim = torch.optim.Adam(self.model.parameters(),
                                      lr=lr,
                                      weight_decay=weight_decay)

        self.train_data = data.DataLoader(tensor_ds, batch_size=batch_size, shuffle=True)

    def forward(self, x):
        return self.model(x)

    def save_n_print_results(self, results, file_path):
        '''
        Save results dict to dataframe, log to csv, print results.
        '''
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        if isinstance(results, dict):
            results = [results]
        df = pd.concat([pd.DataFrame(r) for r in results if r is not None], ignore_index=True)
        df.to_csv(file_path, mode='a', header=not os.path.exists(file_path), index=False)
        print(df.to_string(index=False))
        print("\n---------------------- Complete! ----------------------\n")

    def fit(self, trainloader=None):

        #redirect to K_fold_cv() when the trainloader has not be initialized and passed
        if trainloader is None:
            if self.kfolds > 0:
                return self.k_fold_cv()
            trainloader = self.train_data

        log_epochs = 10
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        #results dictionary to send to save_n_print_results()
        train_results = {'timestamp': [],
                         'epoch': [],
                         'avg_loss': [],
                         'last_batch_loss': [],
                         'train_accuracy': [],
                         'fit_time': []
                         }

        start = time.time()
        train_acc = 0
        for epoch in range(self.num_epochs):
            epoch_loss = 0
            correct = 0
            total = 0

            for (X_train, y_train) in trainloader:

                self.zero_grad()
                pred = self.forward(X_train)
                loss = self.loss_fn(pred, y_train)
                loss.backward()
                self.optim.step()

                epoch_loss += loss.item()
                correct += self.threshold_sum(pred.data, y_train)
                total += y_train.size(0)

            train_acc = 100.0 * (correct / total)

            if epoch % log_epochs == 0:
                avg_loss = epoch_loss / len(trainloader)
                last_loss = loss.item()
                fit_time = time.time() - start

                train_results['timestamp'].append(timestamp)
                train_results['epoch'].append(epoch)
                train_results['avg_loss'].append(avg_loss)
                train_results['last_batch_loss'].append(last_loss)
                train_results['train_accuracy'].append(train_acc)
                train_results['fit_time'].append(fit_time)

        total_fit_time = time.time() - start
        if (self.kfolds > 0):
            log_path = './logs/train_results_kfolds_1.csv' 
        else:
            log_path =  './logs/train_results_1.csv'

        self.save_n_print_results(train_results, log_path)
        #3 returns variables to stay consist with k_fold_cv()
        return total_fit_time, train_acc, None

    def threshold_sum(self, output, labels):
        '''
        Classifies the predictions based on argmax between
        the two output neurons.
        Returns the total number of correct predictions
        '''
        correct_predictions = 0
        preds = torch.max(output,1)[1]
        for i in range(len(preds)):
            if preds[i] == labels[i]:
                correct_predictions+= 1

        return correct_predictions 


    def test_model(self, X_test=None, y_test=None, hyperparams=None, testloader=None, train_acc=None):
        '''
        Evaluates model based on predictions made on the test data
        returns the test accuracy
        '''
        total_correct = 0
        total = 0
        self.eval()

        with torch.no_grad():
            if testloader is not None:
                for i, batch in enumerate(testloader, 0):
                    X_test, y_test = batch
                    outputs = self.forward(X_test)
                    
                    total_correct += self.threshold_sum(outputs.data, y_test)
                    total += y_test.size(0)

            else:
                X_test = torch.tensor(X_test, dtype=torch.float32)
                y_test = torch.tensor(y_test, dtype=torch.long)
                outputs = self.forward(X_test)
                total_correct += self.threshold_sum(outputs.data, y_test)
                total += y_test.size(0)


        self.train()
        accuracy = 100.0 * (total_correct / total)

        test_results = {'timestamp': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')], 'test_accuracy': [accuracy]}
        if train_acc is not None:
            test_results['train_accuracy'] = [train_acc]
        if hyperparams is not None:
            test_results.update({k: [v] for k, v in hyperparams.items()})
        self.save_n_print_results(test_results, './logs/test_results_1.csv')
        return accuracy  



    def reset_weights(self, m):
        '''
        implemenation taken from ML article on k-fold cv written by
        GH user: lucasew
        '''
        for layer in m.children():
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()


    def sampling_with_replacement(self, n_bags):
        '''
        bagging helper function
        split the full dataset into n bags
        '''
        full_ds = data.TensorDataset(
            torch.tensor(self.X_all, dtype=torch.float32),
            torch.tensor(self.y_all, dtype=torch.long)
        )

        n = len(full_ds)
        bag_loaders = []
        for _ in range(n_bags):
            sampler = torch.utils.data.RandomSampler(full_ds, replacement=True, num_samples=n)
            loader = data.DataLoader(full_ds, batch_size=self.batch_size, sampler=sampler)
            bag_loaders.append(loader)

        return bag_loaders

    def majority_vote(self, labels_2d):
        '''
        taken from midterm project
        majority vote between a 2d array of 
        labels
        '''
        results = []
        for row in labels_2d:
            freq = Counter(row)
            result = freq.most_common(1)[0][0]
            results.append(result)
        return np.array(results)

    def bagging(self, n_bags, X_test, y_test):
        '''
        trains multiple models using 
        bootstrapped-sampled dataloaders then gets
        the predictions from each model and 
        uses majority vote to decide the the accuracy 
        '''
        bag_loaders = self.sampling_with_replacement(n_bags)

        X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
        y_test_np = np.array(y_test)

        all_preds = []
        train_accs = []

        start = time.time()
        for i, bag_loader in enumerate(bag_loaders):

            self.apply(self.reset_weights)
            _, bag_train_acc, _ = self.fit(bag_loader)
            train_accs.append(bag_train_acc)
            self.eval()

            with torch.no_grad():
                preds = self.forward(X_test_tensor).argmax(dim=1).numpy()
            self.train()
            all_preds.append(preds)

        all_preds = np.array(all_preds)
        final_preds = self.majority_vote(all_preds.T)
        total_time = time.time() - start

        avg_train_acc = sum(train_accs) / len(train_accs)

        #count correct predictions
        correct = 0
        for j in range(len(final_preds)):
            if final_preds[j] == y_test_np[j]:
                correct += 1
        test_accuracy = 100.0 * (correct / len(y_test_np))

        results = {
            'timestamp': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
            'n_bags': [n_bags],
            'avg_train_accuracy': [avg_train_acc],
            'test_accuracy': [test_accuracy],
            'total_time': [total_time],
        }
        self.save_n_print_results(results, './logs/bagging_results.csv')


        return test_accuracy, avg_train_acc, total_time

    def k_fold_cv(self):
        '''
        K-Fold Cross Validation with Sklearn and Pytorch 
        logic from github user "chrisianversloot"s article
        HOW TO USE K-FOLD VAILDATION  WITH PYTORCH 
        '''
        full_ds = data.TensorDataset(
            torch.tensor(self.X_all, dtype=torch.float32),
            torch.tensor(self.y_all, dtype=torch.long)
        )

        batch_size = self.batch_size

        kfold = KFold(n_splits=self.kfolds, shuffle=True)
        fold_results = {'fold': [],
                        'train_accuracy': [],
                        'test_accuracy': [],
                        }

        start = time.time()
        for fold, (train_ids, test_ids) in enumerate(kfold.split(range(len(full_ds)))):

            self.apply(self.reset_weights)
            train_subsampler = torch.utils.data.SubsetRandomSampler(train_ids)
            test_subsampler = torch.utils.data.SubsetRandomSampler(test_ids)

            trainloader = data.DataLoader(full_ds, batch_size=batch_size,
                                          sampler=train_subsampler)
            testloader   = data.DataLoader(full_ds, batch_size=batch_size,
                                          sampler=test_subsampler)

            self.fit(trainloader)       #fit called with trainloader passed

            # evaluate train and val accuracy after fitting
            train_correct = 0
            train_total = 0
            test_correct= 0
            test_total = 0
            self.eval()

            with torch.no_grad():
                for X_train, y_train in trainloader:
                    output = self.forward(X_train)
                    train_correct += self.threshold_sum(output.data, y_train)
                    train_total += y_train.size(0)
                for X_test, y_test in testloader:
                    output = self.forward(X_test)
                    test_correct += self.threshold_sum(output.data, y_test)
                    test_total += y_test.size(0)
            self.train()


            train_acc = 100.0 * (train_correct / train_total)
            test_acc = 100.0 * (test_correct / test_total)

            fold_results['fold'].append(fold + 1)
            fold_results['train_accuracy'].append(train_acc)
            fold_results['test_accuracy'].append(test_acc)

        final_time = time.time() - start

        self.save_n_print_results(fold_results, './logs/kfold_results_final.csv')
        avg_train_acc = sum(fold_results['train_accuracy']) / len(fold_results['train_accuracy'])
        avg_test_acc  = sum(fold_results['test_accuracy'])  / len(fold_results['test_accuracy'])

        return final_time, avg_train_acc, avg_test_acc









