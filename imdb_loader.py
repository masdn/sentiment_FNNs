import numpy as np
import pyprind
import pandas as pd
import os
import re
import sys
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from nltk.stem.porter import PorterStemmer

class IMDBLoader(object):
    def __init__(self, basepath, seed=96):
        self.basepath = basepath

        self.rand = np.random.seed(seed)
        self.porter = PorterStemmer()

    def raw_to_csv(self):
        '''
        Hard-coded IMDB parser from textbook
        '''
        labels = {'pos' : 1, 'neg' : 0}
        pbar = pyprind.ProgBar(50000, stream=sys.stdout)
        df = pd.DataFrame()
        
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
        print(self.df.shape)
        self.df.head(3)

        '''
        def fn():
            count = CountVectorizer()
            docs = np.array(['The sun is shining',
                             'The weather is sweet',
                             'The sun is shining, the weather is sweet,'
                             'and one and one is two'])
            
            bag = count.fit_transform(docs)
            
            print(count.vocabulary_)
            print(bag.toarray())
            tfidf = TfidfTransformer(use_idf=True,
                                    norm='l2',
                                    smooth_idf=True)
            np.set_printoptions(precision=2)
            print(tfidf.fit_transform(count.fit_transform(docs)).toarray())
            df.loc[0, 'review'][-50:]
        '''
    
    def preprocessor(self, text):
        text = re.sub(r'<[^>]*>', '', text)
        emoticons = re.findall(r'(?::|;|=)(?:-)?(?:\)|\(|D|P)', text)
        text = (re.sub(r'[\W]+', ' ', text.lower()) +
                        ' '.join(emoticons).replace('-', ''))
        return text
        
    #%% processing documents into tokens
    def tokenizer(self,text):
        return text.split()
        
        
    def tokenizer_porter(self, text):
        return [self.porter.stem(word) for word in text.split()]
        
        # build a model
    def logistic_reg(self): 
        nltk.download('stopwords')
        stop = list(stopwords.words('english'))
        [w for w in self.tokenizer_porter('a runner likes'
                                         ' running and runs a lot')
                                         if w not in stop]
        from sklearn.model_selection import GridSearchCV
        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LogisticRegression
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        tfidf = TfidfVectorizer(strip_accents=None,
                               lowercase=False,
                               preprocessor=None)
        #%%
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
        #%%
        
        gs_lr_tfidf = GridSearchCV(lr_tfidf, small_param_grid,
                                   scoring='accuracy', cv=5,
                                   verbose=2, n_jobs=1)
        
        gs_lr_tfidf.fit(self.X_train, self.y_train)
        print(f'Best parameter set: {gs_lr_tfidf.best_params_}')
        
        #%%
        print(f'CV Accurarcy: {gs_lr_tfidf.best_score_:.3f}\n')
        clf = gs_lr_tfidf.best_estimator_
        print(f'Test Accurarcy: {clf.score(self.X_test, self.y_test):.3f}')
        
        #%%
        # predict 
    def get_imdb(self):
        self.raw_to_csv()

        # process into aformat ML models can use
        #self.preprocessor(self.df.loc[0, 'review'][-50:])
        #self.preprocessor("</a>This :) is :( a test :-)!")
        self.df['review'] = self.df['review'].apply(self.preprocessor)
        self.X_train = self.df.loc[:25000, 'review'].values
        self.y_train = self.df.loc[:25000, 'sentiment'].values
        self.X_test = self.df.loc[25000:, 'review'].values
        self.y_test = self.df.loc[25000:, 'sentiment'].values

        self.logistic_reg()
        
        

def main():
    test = IMDBLoader(basepath='dataset')
    test.get_imdb()

if __name__ == '__main__':
    main()
