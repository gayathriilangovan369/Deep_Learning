# -*- coding: utf-8 -*-
"""
Created on Thu Nov 26 10:00:22 2026

@author: gayut
"""

import os
import numpy as np
from tensorflow.keras.preprocessing.image import load_img,img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


folder = r"C:\Users\gayut\OneDrive\Desktop\Hope AI\Deep Learning\Face-mask\dataset"
categories = ["with_mask", "without_mask"]

data = []
labels = []

for category in categories:
    full_path = os.path.join(folder, category)
    for images in os.listdir(full_path):
        img = os.path.join(full_path, images)
        image=load_img(img,target_size=(224, 224))
        image=img_to_array(image)
        image = preprocess_input(image)
        
        data.append(image)
        labels.append(category)

print(len(data))
print(len(labels))

from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras.utils import to_categorical

lb = LabelBinarizer()
labels = lb.fit_transform(labels)
labels = to_categorical(labels)
print(labels)

data = np.array(data, dtype="float32")
labels = np.array(labels)
data.shape
labels.shape

from sklearn.model_selection import train_test_split

(x_train, x_test, y_train, y_test) = train_test_split(data, labels, test_size=0.20, stratify=labels, random_state=42)

print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)

from tensorflow.keras.preprocessing.image import ImageDataGenerator

aug = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest")

from tensorflow.keras.applications import MobileNetV2

baseModel = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))

print(baseModel.output_shape)

from tensorflow.keras.layers import AveragePooling2D, Flatten, Dense, Dropout

headModel = baseModel.output
headModel = AveragePooling2D(pool_size=(7, 7))(headModel)
headModel = Flatten()(headModel)
headModel = Dense(128, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)
headModel = Dense(2, activation="softmax")(headModel)


from tensorflow.keras.models import Model

model = Model(inputs=baseModel.input, outputs=headModel)

baseModel.trainable = False

from tensorflow.keras.optimizers import Adam

INIT_LR = 1e-4
EPOCHS = 20
BS = 32

opt = Adam(learning_rate=INIT_LR)
model.compile(loss="binary_crossentropy", optimizer=opt, metrics=["accuracy"])



history = model.fit(aug.flow(x_train, y_train, batch_size=BS),
                     epochs=EPOCHS,
                    validation_data=(x_test, y_test))
y_predict=model.predict(x_test)
y_pred=np.argmax(y_predict,axis=1)
y_test_eval=np.argmax(y_test,axis=1)
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import pandas as pd
cm=confusion_matrix(y_test_eval,y_pred)
report=classification_report(y_test_eval,y_pred)
class_names = lb.classes_
cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
print(cm_df)
print(report)
model.save("mask_detector.h5")