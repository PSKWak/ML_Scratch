import pandas as pd
from matplotlib import pyplot as plt

data =pd.read_csv('clean_weather.csv')
print(data.head())
print(data.describe())


import matplotlib.pyplot as plt
data.plot(kind='scatter', x='tmax', y='tmax_tomorrow')
plt.plot([30,120],[30,120],'red')
plt.show()


from sklearn.linear_model import LinearRegression

lr =LinearRegression()
x= data.tmax.values.reshape(-1,1)
y =data.tmax_tomorrow
lr.fit(x,y)

