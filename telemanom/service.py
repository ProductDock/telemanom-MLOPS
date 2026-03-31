import os

import traceback

from flask import Flask, json, jsonify, request
import pandas as pd
from telemanom.detector import Detector
from telemanom.resource_manager import ResourceManager
from telemanom.helpers import Config
from telemanom import helpers
from keras import backend as K

import logging

APP_ROOT = os.getenv('APP_ROOT', '/predict')
TEST_ROOT = os.getenv('APP_ROOT', '/')
HOST = "0.0.0.0"
PORT_NUMBER = int(os.getenv('PORT_NUMBER', 5000))
SAVED_MODEL_PATH = os.getenv('MODEL_PATH', 'models/telemanom.h5')
LABELS_PATH = os.getenv('LABELS_PATH', 'labeled_anomailes_test.csv')

app = Flask(__name__)
config = Config("config.yaml")
config.predict = True
helpers.make_dirs()
resource_mgr = ResourceManager(config)
SAVED_MODEL_PATH = os.getenv('MODEL_PATH', 'models/telemanom.h5')

resource_mgr = resource_mgr.load_model_from_local_path(SAVED_MODEL_PATH)
detector = Detector(labels_path="labeled_anomalies_test.csv", config = config, resource_mgr=resource_mgr)

logger = helpers.setup_logging()

@app.route("/model-info", methods=["GET"])
def predict_from_disk():
    try:
        model_config = resource_mgr.shared_model.get_config()
        layers_summary = []

        for layer in model_config['layers']:
            class_name = layer['class_name']
            layer_config = layer['config']
            
            info = {
                "type": class_name,
                "name": layer_config.get('name'),
                "units": layer_config.get('units'),
                "rate": layer_config.get('rate'),        
                "activation": layer_config.get('activation')
            }
            layers_summary.append({k: v for k, v in info.items() if v is not None})

        return {
            "model_name": model_config['name'],
            "input_features": model_config['layers'][0]['config']['batch_input_shape'][-1],
            "architecture_flow": layers_summary    }
            
    except Exception as e:
        logger.error(f"API Error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route(TEST_ROOT, methods=["GET"])
def setup_test():
    print("Hello")
    return 'Hello'

@app.errorhandler(Exception)
def handle_exception(e):
    return jsonify(stackTrace=traceback.format_exc())


if __name__ == '__main__':
    app.run(host=HOST, port = PORT_NUMBER)
