import os
import pandas as pd
from datetime import datetime
from sklearn.model_selection import ParameterGrid
from imdb_loader import IMDBLoader
from fnn import FNN

def main():
    basepath = 'dataset'

    loader = IMDBLoader(basepath=basepath)
    loader.get_imdb()

    #run logistic reg to get the training cost for report comparision
    loader.logistic_reg(loader.X_train_text, loader.X_test_text)

    #dictionary of hyperparamters which dictated the parameter space that would be searched
    hyperparams = {
        'hidden_sizes': [[8,8], [16,16]],
        'lr': [0.01, 0.001],
        'num_epochs': [100],
        'dropout': [False],
        'dropout_rate': [0.0],
        'weight_decay': [0.001],
        'kfolds': [0,5],
        'batch_size' : [64,128],
        'n_bags': [0, 5],
    }

    grid_results = []

    #perform grid search to find optimal hyperparameter based on predefined param space
    search_iter = 1
    for params in ParameterGrid(hyperparams):

        fnn = FNN(
            input_size=loader.X_train.shape[1],
            hidden_sizes=params['hidden_sizes'],
            lr=params['lr'],
            dataset=(loader.X_train, loader.y_train),
            num_epochs=params['num_epochs'],
            dropout=params['dropout'],
            dropout_rate=params['dropout_rate'],
            weight_decay=params['weight_decay'],
            kfolds=params['kfolds'],
            batch_size=params['batch_size'],
        )

        if params['n_bags'] > 0:
            test_acc, train_acc, fit_time = fnn.bagging(params['n_bags'], loader.X_test, loader.y_test)
        else:
            fit_time, train_acc, test_acc = fnn.fit()
            if params['kfolds'] == 0:
                test_acc = fnn.test_model(loader.X_test, loader.y_test, hyperparams=params)


        grid_results.append({
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'hidden_sizes': str(params['hidden_sizes']),
            'lr': params['lr'],
            'num_epochs': params['num_epochs'],
            'dropout': params['dropout'],
            'dropout_rate': params['dropout_rate'],
            'weight_decay': params['weight_decay'],
            'kfolds': params['kfolds'],
            'n_bags': params['n_bags'],
            'batch_size': params['batch_size'],
            'fit_time': fit_time,
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
        })

        search_iter += 1

    #save results to csv
    df = pd.DataFrame(grid_results).sort_values('test_accuracy', ascending=False)
    fp = './logs/fnn_baseline_results.csv'
    os.makedirs('./logs', exist_ok=True)
    df.to_csv(fp, mode='a', header=not os.path.exists(fp), index=False)

if __name__ == '__main__':
    main()
