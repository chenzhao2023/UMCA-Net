import numpy as np
import os
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler


class Multi_view_data(Dataset):

    def __init__(self, data_folder, view_list, target_len=1000, train=True):

        super(Multi_view_data, self).__init__()
        self.data_folder = data_folder
        self.train = train
        self.view_num = len(view_list)
        self.target_len = target_len
        self.X = dict()

        if train:
            j = 0
            for i in view_list:
                self.X[j] = normalize(np.loadtxt(os.path.join(data_folder, str(i)+"_tr.csv"), delimiter=','))
                j += 1
            y = np.loadtxt(os.path.join(self.data_folder, "labels_tr.csv"), delimiter=',')
        else:
            j = 0
            for i in view_list:
                self.X[j] = normalize(np.loadtxt(os.path.join(self.data_folder, str(i)+"_te.csv"), delimiter=','))
                j += 1
            y = np.loadtxt(os.path.join(self.data_folder, "labels_te.csv"), delimiter=',')

        if np.min(y) == 1:
            y = y - 1
        tmp = np.zeros(y.shape[0])
        y = np.reshape(y, np.shape(tmp))
        self.y = y

    def __getitem__(self, index):
            data = []
            target_len = self.target_len            
            for v_num in range(len(self.X)):
                # 1. Get the original data (e.g., length might be 503 or 1000)
                x = self.X[v_num][index]
                if x.shape[0] != target_len:
                    pad_width = target_len - len(x)
                    x = np.pad(x, (0, pad_width), mode='constant', constant_values=0)
                
                # 3. Add a dimension to become (1, 1000) to adapt to Transformer, and convert to float32
                data.append(x[np.newaxis, :].astype(np.float32))
                
            target = self.y[index]
            return data, target

    def __len__(self):
        return len(self.X[0])


def normalize(x, min=0):
    if min == 0:
        scaler = MinMaxScaler((0, 1))
    else:
        scaler = MinMaxScaler((-1, 1))
    norm_x = scaler.fit_transform(x)
    return norm_x
