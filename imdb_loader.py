import numpy as np
import pyprind
import pandas as pd
import os
import re
import sys
import time
from datetime import datetime
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from nltk.stem.porter import PorterStemmer


class IMDBLoader(object):
    def __init__(self, basepath, seed=96):
        self.basepath = basepath
        self.rand = np.random.seed(seed)
        self.porter = PorterStemmer()
        self.X_train = []
        self.y_train = []
        self.X_test = []
        self.y_test = []


    def raw_to_csv(self):
        labels = {'pos' : 1, 'neg' : 0}
        pbar = pyprind.ProgBar(50000, stream=sys.stdout)
        
        rows = []
        for s in ('test', 'train'):
            for l in ('pos', 'neg'):
                path = os.path.join(f'{self.basepath}/aclImdb', s, l)
                for file in sorted(os.listdir(path)):
                    with open(os.path.join(path, file),
                              'r', encoding='utf-8') as infile:
                        txt = infile.read()
                    rows.append([txt, labels[l]])
                    pbar.update()

        #init dataframe rows/cols
        self.df = pd.DataFrame(rows, columns=['review', 'sentiment'])
        #shuffle reviews
        self.df = self.df.reindex(np.random.permutation(self.df.index))
        self.df.to_csv(f'{self.basepath}/movie_data.csv', 
                  index=False, encoding='utf-8')
        self.df = pd.read_csv(f'{self.basepath}/movie_data.csv', encoding='utf-8')
        self.df = self.df.rename(columns={"0" : "review", "1" : "sentiment"})
        self.df.head(3)
    
    def preprocessor(self, text):
        text = re.sub(r'<[^>]*>', '', text)
        emoticons = re.findall(r'(?::|;|=)(?:-)?(?:\)|\(|D|P)', text)
        text = (re.sub(r'[\W]+', ' ', text.lower()) +
                        ' '.join(emoticons).replace('-', ''))
        return text
        
    def tokenizer(self,text):
        return text.split()
        
    def tokenizer_porter(self, text):
        return [self.porter.stem(word) for word in text.split()]
        
    def save_n_print_results(self, results, file_path):
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        if isinstance(results, dict):
            results = [results]
        df = pd.concat([pd.DataFrame(r) for r in results if r is not None], ignore_index=True)
        df.to_csv(file_path, mode='a', header=not os.path.exists(file_path), index=False)

    # build a model
    def logistic_reg(self, X_train_text, X_test_text):
        nltk.download('stopwords')
        stop = list(stopwords.words('english'))
        [w for w in self.tokenizer_porter('a runner likes'
                                         ' running and runs a lot')
                                         if w not in stop]

        tfidf = TfidfVectorizer(strip_accents=None,
                               lowercase=False,
                               preprocessor=None)

        small_param_grid = [
                {
                    'vect__ngram_range': [(1,1)],
                    'vect__stop_words': [None],
                    'vect__tokenizer': [self.tokenizer, self.tokenizer_porter],
                    'clf__penalty': ['l2'],
                    'clf__C': [1.0, 10.0]

                },
                {
                    'vect__ngram_range': [(1,1)],
                    'vect__stop_words': [stop, None],
                    'vect__tokenizer': [self.tokenizer],
                    'vect__use_idf': [False],
                    'vect__norm': [None],
                    'clf__penalty': ['l2'],
                    'clf__C': [1.0, 10.0]
                },
                ]

        lr_tfidf = Pipeline([
            ('vect', tfidf),
            ('clf', LogisticRegression(solver='liblinear'))
            ])

        gs_lr_tfidf = GridSearchCV(lr_tfidf, small_param_grid,
                                   scoring='accuracy', cv=5,
                                   verbose=2, n_jobs=1)

        gs_lr_tfidf.fit(X_train_text, self.y_train)
        best_params = gs_lr_tfidf.best_params_
        print(f'Best parameter set: {best_params}')
        print(f'CV Accuracy: {gs_lr_tfidf.best_score_:.3f}\n')

        self.fit_best(best_params, X_train_text, X_test_text)

    def fit_best(self, best_params, X_train_text, X_test_text):
        '''
        helper function used to save calculate and store the training time
        for the best logistic regression classification configuration for 
        the IMDB dataset.
        '''
        best_tfidf = TfidfVectorizer(
            strip_accents=None,
            lowercase=False,
            preprocessor=None,
            ngram_range=best_params['vect__ngram_range'],
            stop_words=best_params['vect__stop_words'],
            tokenizer=best_params['vect__tokenizer'],
            use_idf=best_params.get('vect__use_idf', True),
            norm=best_params.get('vect__norm', 'l2'),
        )
        best_log_reg = LogisticRegression(
            solver='liblinear',
            penalty=best_params['clf__penalty'],
            C=best_params['clf__C'],
        )
        best_pipe = Pipeline([
            ('vect', best_tfidf),
            ('clf', best_log_reg),
        ])

        #store time
        start = time.time()
        best_pipe.fit(X_train_text, self.y_train)
        fit_time = time.time() - start

        train_acc = best_pipe.score(X_train_text, self.y_train)
        test_acc = best_pipe.score(X_test_text, self.y_test)

        print(f'Train Accuracy: {train_acc:.3f} | Test Accuracy: {test_acc:.3f}')
        print(f'Fit time: {fit_time:.4f}s')

        results = {
            'timestamp':      [datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
            'ngram_range':    [best_params['vect__ngram_range']],
            'stop_words':     [str(best_params['vect__stop_words'])],
            'tokenizer':      [best_params['vect__tokenizer'].__name__],
            'use_idf':        [best_params.get('vect__use_idf', True)],
            'norm':           [best_params.get('vect__norm', 'l2')],
            'penalty':        [best_params['clf__penalty']],
            'C':              [best_params['clf__C']],
            'fit_time':       [fit_time],
            'train_accuracy': [train_acc],
            'test_accuracy':  [test_acc],
        }
        self.save_n_print_results(results, './logs/logistic_reg_results.csv')
        

    def get_imdb(self):
        '''
        IMDB review dataset getter
        save training and test data to the IMDBLoader instance
        '''
        if not os.path.exists(f'{self.basepath}/movie_data.csv'):
            self.raw_to_csv()
        else:
            self.df = pd.read_csv(f'{self.basepath}/movie_data.csv', encoding='utf-8')

        # process into aformat ML models can use
        #self.preprocessor(self.df.loc[0, 'review'][-50:])
        #self.preprocessor("</a>This :) is :( a test :-)!")
        self.df['review'] = self.df['review'].apply(self.preprocessor)
        self.X_train_text = self.df['review'].values[:40000]
        self.y_train = self.df['sentiment'].values[:40000]
        self.X_test_text = self.df['review'].values[40000:]
        self.y_test = self.df['sentiment'].values[40000:]

        tfidf = TfidfVectorizer(max_features=10000)
        self.X_train = tfidf.fit_transform(self.X_train_text).toarray()
        self.X_test = tfidf.transform(self.X_test_text).toarray()

        
        

