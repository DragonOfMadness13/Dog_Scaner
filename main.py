import requests
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

#Getting API data base connection
url = "https://dog.ceo/api/breeds/list/all"
response = requests.get(url)
breeds = response.json()["message"]
breed_list = list(breeds.keys())
print("Dostępne rasy:", breed_list[:10])

model = tf.keras.applications.MobileNetV2(weights="imagenet")

def predict_dog(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    preds = model.predict(x)
    decoded = tf.keras.applications.mobilenet_v2.decode_predictions(preds, top=3)[0]
    return decoded

#Prediction function
predictions = predict_dog("dog.jpg")  # <-- tu wstaw swoje zdjęcie psa
print("Rozpoznane:", predictions)
