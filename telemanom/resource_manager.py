import logging
import os
import io
import dvc.api
from dvc.api import DVCFileSystem
import tensorflow as tf
from telemanom.modeling import Model 

# suppress tensorflow CPU speedup warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
logger = logging.getLogger('telemanom')

class ResourceManager:
    def __init__(self, config):
        self.config = config
        self.shared_model = None
        self.is_fallback = False

    def initialize_resources(self):
        if not self.config.predict and self.config.git_revision:
            self._fetch_predictions_from_dvc()

        if not self.config.train and self.config.git_revision:
            self.shared_model = self._load_model_from_dvc()
            if not self.shared_model:
                self.is_fallback = True
        
        return self

    def _load_model_from_dvc(self):
        try:
            tmp_model_path = "model.h5"
            logger.info(f"Fetching model revision: {self.config.git_revision}")
            fs = DVCFileSystem(repo=".", rev=self.config.git_revision)
            fs.get(self.config.model_path, tmp_model_path)
            self.shared_model = tf.keras.models.load_model(tmp_model_path)
            os.remove(tmp_model_path)
            return self.shared_model
        except Exception as e:
            logger.warning(f"Failed to load revision {self.config.git_revision}: {e}")
            return None

    def _fetch_predictions_from_dvc(self):
        logger.info(f"Syncing predictions from DVC: {self.config.git_revision}")
        fs = DVCFileSystem(repo=".", rev=self.config.git_revision)
        fs.get(self.config.result_path + 'y_hat', self.config.result_path, recursive=True)

    def get_model(self, channel):
        if self.config.train or self.is_fallback:
            return Model(self.config, channel) 
        return Model(self.config, channel, pre_loaded=self.shared_model)
    
    def load_model_from_local_path(self,local_path):
        logger.info(f"Loading model from local path: {local_path}")
        try:
            self.shared_model = tf.keras.models.load_model(local_path)
            self.is_fallback = False
        except Exception as e:
            logger.error(f"Failed to load local model: {e}")
            raise
        return self