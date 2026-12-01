from LRMultivariable import GD_Optimizer
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from csv import reader


def main():
    ...


    
def initData():
    #Open the csv file and convert it to numpy array
    with open('dataset.csv','r') as file:
        file = reader(file)

        pureData = np.array(list(file)) 

    data = pureData[1:,:]    #Removing headers


    def standDate(date_value): #standarize dates function
        
        s = str(date_value).strip()
        if '/' in s:
            return pd.to_datetime(s)
        
        elif '-' in s and not s.replace('.', '', 1).isdigit():
            return pd.to_datetime(s)
        
        else:
            return pd.to_datetime(float(s), unit='D', origin='1899-12-30')

    for d in range(len(data)):
        date = standDate(data[d,0])
        data[d,0] = date.month




initData()


