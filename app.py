from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
app=Flask(__name__)
model=load_model("bengali_handwritten_cnn.h5")
@app.route("/", methods=["GET","POST"])
def home():
    prediction=None; confidence=None
    if request.method=="POST":
        f=request.files.get("image")
        if f:
            img=Image.open(f).convert("RGB").resize((64,64))
            x=np.array(img)/255.0
            x=np.expand_dims(x,0)
            y=model.predict(x, verbose=0)[0]
            prediction=f"Predicted Class: {int(np.argmax(y))}"
            confidence=f"{float(np.max(y))*100:.2f}%"
    return render_template("index.html", prediction=prediction, confidence=confidence)
if __name__=="__main__":
    app.run(host="0.0.0.0", port=5000)