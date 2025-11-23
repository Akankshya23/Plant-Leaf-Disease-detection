import os
import pandas as pd
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template, send_from_directory
from tensorflow.keras.preprocessing import image
from keras.models import load_model

app = Flask(__name__)

Plants = ['Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___healthy', 'Corn_(maize)___Northern_Leaf_Blight', 'Potato___Early_blight', 'Potato___healthy', 'Potato___Late_blight', 'Tomato___Bacterial_spot', 'Tomato___healthy', 'Tomato___Late_blight', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus']

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/upload/<filename>")
def send_image(filename):
    return send_from_directory("images", filename)

@app.route("/upload", methods=["POST", "GET"])
def upload():
    if request.method == 'POST':
        # m = int(request.form["alg"])
        acc = pd.read_csv("Accuracy.csv")

        myfile = request.files['file']
        fn = myfile.filename
        mypath = os.path.join("images/", fn)
        myfile.save(mypath)

        new_model = load_model(r'models/CNN.h5')
        test_image = image.load_img(mypath, target_size=(128, 128))
        test_image = image.img_to_array(test_image)
        # a = acc.iloc[m - 1, 1]

        test_image = np.expand_dims(test_image, axis=0)
        result = new_model.predict(test_image)
        preds = Plants[np.argmax(result)]
        
        # Disease Solutions based on prediction
        if preds == "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot":
            msg = "Foliar fungicides such as Triazoles or Strobilurins can be used to manage gray leaf spot outbreaks. Consider applying fungicides with curative and protective properties to control the spread."
            
        elif preds == "Corn_(maize)___Common_rust_":
            msg = "Use resistant varieties like DHM 103, Ganga Safed - 2 and avoid sowing of susceptible varieties like DHM 105. You can also apply systemic fungicides such as Propiconazole or Tebuconazole to control rust development."
            
        elif preds == "Corn_(maize)___healthy":
            msg = "Plant is healthy. No treatment required. Continue with regular maintenance and ensure proper nutrient management."
            
        elif preds == "Corn_(maize)___Northern_Leaf_Blight":
            msg = "Integration of early sowing, seed treatment, and foliar spray with Tilt 25 EC (Propiconazole) was the best combination in controlling Northern Leaf Blight and increasing maize yield. Rotate crops and remove infected leaves."
        
        elif preds == "Potato___Early_blight":
            msg = "Mancozeb and chlorothalonil are frequently used protectant fungicides for early blight management. Ensure proper air circulation between plant rows and avoid overwatering to reduce the spread of the disease."
        
        elif preds == "Potato___healthy":
            msg = "Plant is healthy. No treatment required. Keep the soil well-drained and ensure the plant receives adequate nutrients."
       
        elif preds == "Potato___Late_blight":
            msg = "Effectively managed with prophylactic spray of Mancozeb at 0.25%, followed by Cymoxanil+Mancozeb or Dimethomorph+Mancozeb at 0.3% at the onset of disease, and one more spray of Mancozeb at 0.25% seven days later. Improve drainage and avoid leaf wetness."
        
        elif preds == "Tomato___Bacterial_spot":
            msg = "To manage bacterial spot, rotate crops with non-host species, avoid sprinkler irrigation, and remove infected plants immediately. Copper-based fungicides can be used as preventive treatments."
        
        elif preds == "Tomato___healthy":
            msg = "Plant is healthy. No treatment required. Ensure regular watering and avoid overhead irrigation that can spread disease."
        
        elif preds == "Tomato___Late_blight":
            msg = "Late blight can be controlled by applying fungicides like Mancozeb, Chlorothalonil, and Copper-based compounds. Avoid wet conditions and remove infected foliage."
        
        else:
            msg = "For unidentified diseases, consider homemade treatments like Epsom salt mixture. Combine two tablespoons of Epsom salt with a gallon of water and spray the mixture on the plant. Always verify with a local expert for accurate diagnosis."

        return render_template("template.html", text=preds, msg=msg, image_name=fn)
    return render_template("upload.html")

if __name__ == '__main__':
    app.run(debug=True)
