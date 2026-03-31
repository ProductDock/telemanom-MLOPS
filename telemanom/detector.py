import os
import numpy as np
import pandas as pd
from datetime import datetime as dt
import logging
from telemanom import helpers
from telemanom.helpers import Config
from telemanom.errors import Errors
from telemanom.channel import Channel

logger = helpers.setup_logging()

class Detector:
    def __init__(self, config, resource_mgr, labels_path=None):
        """
        Top-level class for running anomaly detection over a group of channels
        with values stored in .npy files. Also evaluates performance against a
        set of labels if provided.

        Args:
            labels_path (str): path to .csv containing labeled anomaly ranges
                for group of channels to be processed
            config (obj): Config object containing parameters for processing
                and model training
            resource_mgr (obj): Object responsible for loading and managing 
            all training and evaluation resources.
        Attributes:
            labels_path (str): see Args
            results (list of dicts): holds dicts of results for each channel
            result_df (dataframe): results converted to pandas dataframe
            chan_df (dataframe): holds all channel information from labels .csv
            result_tracker (dict): if labels provided, holds results throughout
                processing for logging
            config (obj): see Args

            y_hat (arr): predicted channel values
        """
        self.config = config
        self.labels_path = labels_path
        self.results = []
        self.result_df = None
        self.chan_df = None
        self.result_tracker = {
            'true_positives': 0,
            'false_positives': 0,
            'false_negatives': 0
        }

        self.y_hat = None
        self.resource_mgr = resource_mgr

        # add logging FileHandler based on ID
        log_path = os.path.join(self.config.result_path, "file.log")
        hdlr = logging.FileHandler(log_path)
        formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
        hdlr.setFormatter(formatter)
        logger.addHandler(hdlr)

        if self.labels_path:
            self.chan_df = pd.read_csv(labels_path)
        else:
            chan_ids = [x.split('.')[0] for x in os.listdir('data/test/')]
            self.chan_df = pd.DataFrame({"chan_id": chan_ids})

        logger.info("{} channels found for processing."
                    .format(len(self.chan_df)))

    def evaluate_sequences(self, errors, label_row):
        """
        Compare identified anomalous sequences with labeled anomalous sequences.

        Args:
            errors (obj): Errors class object containing detected anomaly
                sequences for a channel
            label_row (pandas Series): Contains labels and true anomaly details
                for a channel

        Returns:
            result_row (dict): anomaly detection accuracy and results
        """

        result_row = {
            'false_positives': 0,
            'false_negatives': 0,
            'true_positives': 0,
            'fp_sequences': [],
            'tp_sequences': [],
            'num_true_anoms': 0
        }

        matched_true_seqs = []

        label_row['anomaly_sequences'] = eval(label_row['anomaly_sequences'])
        result_row['num_true_anoms'] += len(label_row['anomaly_sequences'])
        result_row['scores'] = errors.anom_scores

        if len(errors.E_seq) == 0:
            result_row['false_negatives'] = result_row['num_true_anoms']

        else:
            true_indices_grouped = [list(range(e[0], e[1]+1)) for e in label_row['anomaly_sequences']]
            true_indices_flat = set([i for group in true_indices_grouped for i in group])

            for e_seq in errors.E_seq:
                i_anom_predicted = set(range(e_seq[0], e_seq[1]+1))

                matched_indices = list(i_anom_predicted & true_indices_flat)
                valid = True if len(matched_indices) > 0 else False

                if valid:

                    result_row['tp_sequences'].append(e_seq)

                    true_seq_index = [i for i in range(len(true_indices_grouped)) if
                                      len(np.intersect1d(list(i_anom_predicted), true_indices_grouped[i])) > 0]

                    if not true_seq_index[0] in matched_true_seqs:
                        matched_true_seqs.append(true_seq_index[0])
                        result_row['true_positives'] += 1

                else:
                    result_row['fp_sequences'].append([e_seq[0], e_seq[1]])
                    result_row['false_positives'] += 1

            result_row["false_negatives"] = len(np.delete(label_row['anomaly_sequences'],
                                                          matched_true_seqs, axis=0))

        logger.info('Channel Stats: TP: {}  FP: {}  FN: {}'.format(result_row['true_positives'],
                                                                   result_row['false_positives'],
                                                                   result_row['false_negatives']))

        for key, value in result_row.items():
            if key in self.result_tracker:
                self.result_tracker[key] += result_row[key]

        return result_row

    def log_final_stats(self):
        """
        Log final stats at end of experiment.
        """
        stats = {}

        if self.labels_path:       
            logger.info('Final Totals:')
            logger.info('-----------------')
            logger.info('True Positives: {}'
                        .format(self.result_tracker['true_positives']))
            logger.info('False Positives: {}'
                        .format(self.result_tracker['false_positives']))
            logger.info('False Negatives: {}\n'
                        .format(self.result_tracker['false_negatives']))
            
            tp = float(self.result_tracker['true_positives'])
            fp = float(self.result_tracker['false_positives'])
            fn = float(self.result_tracker['false_negatives'])
            stats = {
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "precision": tp / (tp + fp) if (tp + fp) > 0 else "NaN",
                "recall": tp / (tp + fn) if (tp + fn) > 0 else "NaN"
            }
        
            try:
                logger.info('Precision: {0:.2f}'
                            .format(float(self.result_tracker['true_positives'])
                                    / float(self.result_tracker['true_positives']
                                            + self.result_tracker['false_positives'])))
                logger.info('Recall: {0:.2f}'
                            .format(float(self.result_tracker['true_positives'])
                                    / float(self.result_tracker['true_positives']
                                            + self.result_tracker['false_negatives'])))
                
            except ZeroDivisionError:
                logger.info('Precision: NaN')
                logger.info('Recall: NaN')

        else:
            logger.info('Final Totals:')
            logger.info('-----------------')
            logger.info('Total channel sets evaluated: {}'
                        .format(len(self.result_df)))
            logger.info('Total anomalies found: {}'
                        .format(self.result_df['n_predicted_anoms'].sum()))
            logger.info('Avg normalized prediction error: {}'
                        .format(self.result_df['normalized_pred_error'].mean()))
            logger.info('Total number of values evaluated: {}'
                        .format(self.result_df['num_test_values'].sum()))
            stats = {
                "total_channels": int(len(self.result_df)),
                "total_anomalies": int(self.result_df['n_predicted_anoms'].sum()),
                "avg_error": float(self.result_df['normalized_pred_error'].mean()),
                "total_values": int(self.result_df['num_test_values'].sum())
            }

        return stats

    def train(self):
        for i, row in self.chan_df.iterrows():
            logger.info(f'Training Stream {row.chan_id}')
            channel = Channel(self.config, row.chan_id)
            channel.load_data()
            model = self.resource_mgr.get_model(channel)
            logger.info("Training Model")
            model.train(channel)
            model.save()

    def test_single_channel(self, row):
        logger.info(f'Testing Stream {row.chan_id}')

        channel = Channel(self.config, row.chan_id)
        channel.load_data() 

        if self.config.predict:
            model = self.resource_mgr.get_model(channel)

            if self.resource_mgr.is_fallback:
                logger.warning(f"Model fetch failed for {row.chan_id}. Training fresh model...")
                model.train(channel)
                model.save()
            logger.info('Generate new model predictions')
            channel = model.batch_predict(channel)
        else:
            logger.info('Find y_hat')
            channel.y_hat = np.load(os.path.join(self.config.result_path, 'y_hat',
                                                    '{}.npy'
                                                    .format(channel.id)))

        errors = Errors(channel, self.config)
        errors.process_batches(channel)

        result_row = {
            'chan_id': row.chan_id,
            'num_train_values': len(channel.X_train) if channel.X_train is not None else 0,
            'num_test_values': len(channel.X_test) if channel.X_test is not None else 0,
            'n_predicted_anoms': len(errors.E_seq) if errors.E_seq is not None else 0,
            'normalized_pred_error': errors.normalized,
            'anom_scores': errors.anom_scores
        }

        if self.labels_path:
            result_row = {**result_row,
                            **self.evaluate_sequences(errors, row)}
            result_row['spacecraft'] = row['spacecraft']
            result_row['anomaly_sequences'] = row['anomaly_sequences']
            result_row['class'] = row['class']
            self.results.append(result_row)

            logger.info('Total true positives: {}'
                        .format(self.result_tracker['true_positives']))
            logger.info('Total false positives: {}'
                        .format(self.result_tracker['false_positives']))
            logger.info('Total false negatives: {}\n'
                        .format(self.result_tracker['false_negatives']))

        else:
            result_row['anomaly_sequences'] = errors.E_seq
        return result_row
    
    def test(self):
        for i, row in self.chan_df.iterrows():
            logger.info('Testing stream # {}: {}'.format(i+1, row.chan_id))
            result = self.test_single_channel(row)
            self.results.append(result)

            logger.info('{} anomalies found'
                        .format(result['n_predicted_anoms']))
            logger.info('anomaly sequences start/end indices: {}'
                        .format(result['anomaly_sequences']))
            logger.info('number of test values: {}'
                        .format(result['num_test_values']))
            logger.info('anomaly scores: {}\n'
                        .format(result['anom_scores']))

            self.result_df = pd.DataFrame(self.results)

            self.result_df.to_csv(
                os.path.join(self.config.result_path, 'results.csv'),
                index=False)

        stats = self.log_final_stats()
    
        return stats
    
    def test_service(self, channel_id):
        # Find the specific row in the dataframe
        matching_rows = self.chan_df[self.chan_df['chan_id'] == channel_id]
        
        if matching_rows.empty:
            return {"error": f"Channel {channel_id} not found"}, 404
            
        row = matching_rows.iloc[0]
        result = self.test_single_channel(row)
        return {
            "chan_id": result['chan_id'],
            "n_predicted_anoms": result['n_predicted_anoms'],
            "latest_score": result['anom_scores'][-1] if result['anom_scores'] else 0,
            "status": "success"
    }