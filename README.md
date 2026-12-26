# Image Classification Using CNN

This project uses Python and TensorFlow/Keras to classify images from the CIFAR-10 dataset. It trains a convolutional neural network, evaluates its accuracy, creates result charts, and predicts the class of a single image. The `app/` folder contains a small browser dashboard for trying sample predictions.

## Folder Structure

```text
app/                  Browser dashboard
  index.html          Dashboard layout
  style.css           Dashboard styles
  app.js              Dashboard interactions
src/                  Python source code
  data_preprocessing.py
  model.py
  train.py
  evaluate.py
  predict.py
run.py                Main command-line entry point
requirements.txt      Python dependencies
```

## Install

Python 3.10 or newer is recommended.

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the Project

Train the model and evaluate it:

```bash
python run.py
```

Train for a specific number of epochs:

```bash
python run.py --train --epochs 30
```

Evaluate an existing model:

```bash
python run.py --evaluate
```

Predict a single image:

```bash
python run.py --predict path\to\image.jpg
```

## View the Dashboard

Open `app/index.html` in a browser. The dashboard is a visual demo and does not send uploaded images to a server.
