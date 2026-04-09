import torch 
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class FNN(object):
    def __init__(self,dataset):
        self.dataset = dataset



