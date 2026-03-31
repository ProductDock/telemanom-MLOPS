import sys
import time

import pandas as pd

from telemanom import helpers
from telemanom.detector import Detector
from telemanom.plotting import Plotter
from telemanom.resource_manager import ResourceManager
from telemanom.helpers import Config
import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Parse  path to anomaly labels if provided.')
    parser.add_argument('-l', '--labels_path', default=None, required=False)
    args = parser.parse_args()

    helpers.make_dirs()
    config = Config("config.yaml")
    resource_mgr = ResourceManager(config)
    resource_mgr = resource_mgr.initialize_resources()
    
    detector = Detector(labels_path=args.labels_path, config=config, resource_mgr=resource_mgr)
    if config.train:
        detector.train()
   
    detector.test()
    # Plotting logic
    plotter = Plotter(config=config)
    plotter.plot_channel('E-8', plot_errors=True, plot_train=True)