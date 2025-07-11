from tensorflow.keras.import models
from tensorflow.keras.import layers
model = models.Sequential()
model.add(layers.Dense(30, activation='relu', input_shape,),

model.add(layers.Dense(20, activation='relu')
mpdel.add(layers.Dense(10, activation='softmax'),)

p =layers.Input(shape=(30,))
a1 =layers.Dense(10, activation='relu')(p)