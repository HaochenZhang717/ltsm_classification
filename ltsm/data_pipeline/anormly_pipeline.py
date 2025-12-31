"""Pipeline for Anormly Data Detection
    Main Difference from the LTSM : 
        - pred_len == seq_len
        - label is the anomaly label of input seq_len
        - loss is CE/BCE

"""

import numpy as np
import torch
import argparse
import random
import ipdb
from torch import nn
import json

from ltsm.data_provider.data_loader import HF_Dataset
from ltsm.common.base_training_pipeline import BaseTrainingPipeline

from sklearn.metrics import precision_score, recall_score, f1_score

from transformers import (
    Trainer,
    TrainingArguments,
    PretrainedConfig
)

def compute_loss(model, inputs, return_outputs=False):
    """
    Computes the loss for model training.

    Args:
        model (torch.nn.Module): The model used for predictions.
        inputs (dict): Input data and labels.
        return_outputs (bool): If True, returns both loss and model outputs.

    Returns:
        torch.Tensor or tuple: The computed loss, and optionally the outputs.
    """
    # Convert input data to float32 to match model weights
    input_data = inputs["input_data"].float()
    outputs = model(input_data) # output should be B, L, M
    labels = inputs["labels"]
    # print(outputs.shape, labels.shape)
    #B, L, M, _ = outputs.shape
    loss = nn.functional.cross_entropy(outputs, labels)
    #loss = nn.functional.cross_entropy(outputs.reshape(B*L,-1), inputs["labels"][:,1:].long().reshape(B*L))
    return (loss, outputs) if return_outputs else loss

def anomaly_prediction_step(model, inputs, prediction_loss_only=False, ignore_keys=None):
    """
    Makes a prediction step, computing loss and returning model outputs without gradients.

    Args:
        model (torch.nn.Module): The model used for predictions.
        inputs (dict): Input data and labels.
        prediction_loss_only (bool): If True, returns only the loss.
        ignore_keys (list): Keys to ignore in inputs.

    Returns:
        tuple: The loss, outputs, and labels.
    """
    device = next(model.parameters()).device
    input_data = inputs["input_data"].to(device)
    labels = inputs["labels"].to(device)
    outputs = model(input_data)
    loss = nn.functional.cross_entropy(outputs, labels)
    return (loss, outputs, labels)

def compute_metrics(p):
    preds = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
    print(preds.shape, p.label_ids.shape)
    preds = np.squeeze(preds)
    if preds.shape != p.label_ids.shape:
        label_ids = np.squeeze(p.label_ids)
    else:
        label_ids = p.label_ids
    print(preds.shape, label_ids.shape)
    preds_class = (preds > 0.5).astype(int)
    
    return {
            "precision": precision_score(label_ids, preds_class, average="micro"),
            "recall": recall_score(label_ids, preds_class, average="micro"),
            "f1": f1_score(label_ids, preds_class, average="micro")              
    }

class AnomalyTrainingPipeline(BaseTrainingPipeline):
    """
    A pipeline for managing the training and evaluation process of a machine learning model.

    Attributes:
        args (argparse.Namespace): Arguments containing training configuration and hyperparameters.
        model_manager (ModelManager): An instance responsible for creating, managing, and optimizing the model.
    """
    def __init__(self, config: PretrainedConfig, **kwargs):
        """
        Initializes the TrainingPipeline with given arguments and a model manager.

        Args:
            args (argparse.Namespace): Contains training settings such as output directory, batch size,
                                       learning rate, and other hyperparameters.
        """
        # TODO: Replace PretrainedConfig with TrainingConfig
        super().__init__(config, compute_loss=compute_loss, compute_metrics=compute_metrics,prediction_step=anomaly_prediction_step, **kwargs)
        # Training settings
        self.training_args = TrainingArguments(
            output_dir=config.train_params["output_dir"],
            per_device_train_batch_size=config.train_params["batch_size"],
            per_device_eval_batch_size=config.train_params["batch_size"],
            evaluation_strategy="steps",
            num_train_epochs=config.train_params["train_epochs"],
            fp16=False,
            save_steps=100,
            eval_steps=25,
            logging_steps=5,
            learning_rate=config.train_params["learning_rate"],
            gradient_accumulation_steps=config.train_params["gradient_accumulation_steps"],
            save_total_limit=10,
            remove_unused_columns=False,
            push_to_hub=False,
            load_best_model_at_end=True,
        )
        

    def run(self):
        """
        Runs the training and evaluation process for the model.

        The process includes:
            - Logging configuration and training arguments.
            - Creating a model with the model manager.
            - Setting up training and evaluation parameters.
            - Loading and formatting training and evaluation datasets.
            - Training the model and saving metrics and state.
            - Evaluating the model on test datasets and logging metrics.
        """
        self.log_info(self.config.__repr__())
        train_dataset, eval_dataset, test_datasets, _ = self.get_datasets()
        train_dataset, eval_dataset= HF_Dataset(train_dataset), HF_Dataset(eval_dataset)
        
        trainer = Trainer(
            model=self.model,
            args=self.training_args,
            data_collator=self.collate_fn if self.collate_fn else BaseTrainingPipeline.default_collate_fn,
            compute_metrics=self.compute_metrics if self.compute_metrics else BaseTrainingPipeline.default_compute_metrics,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=None,
            optimizers=(self.optimizer, self.scheduler),
        )

        # Overload the trainer API
        if not self.config.train_params["eval"]:
            trainer.compute_loss = self.compute_loss if self.compute_loss else BaseTrainingPipeline.default_compute_loss
            trainer.prediction_step = self.prediction_step if self.prediction_step else BaseTrainingPipeline.default_prediction_step            
            train_results = trainer.train()
            trainer.save_model()
            trainer.log_metrics("train", train_results.metrics)
            trainer.save_metrics("train", train_results.metrics)
            trainer.save_state()

        # Testing settings
        for test_dataset in test_datasets:
            trainer.compute_loss = self.compute_loss if self.compute_loss else BaseTrainingPipeline.default_compute_loss
            trainer.prediction_step = self.prediction_step if self.prediction_step else BaseTrainingPipeline.default_prediction_step    
            test_dataset = HF_Dataset(test_dataset)

            metrics = trainer.evaluate(test_dataset)
            trainer.log_metrics("Test", metrics)
            trainer.save_metrics("Test", metrics)

def anomaly_get_args():
    from ltsm.common.base_training_pipeline import TrainingConfig
    from ltsm.models import model_dict
    
    parser = argparse.ArgumentParser(description='LTSM')
    
    # Load JSON config file
    parser.add_argument('--config_path', type=str, required=True, help='Path to JSON configuration file')

    # Basic Config
    parser.add_argument('--model_id', type=str, default='test_run', help='model id')
    parser.add_argument('--model_name_or_path', type=str, default="gpt2-medium", help='model name')
    parser.add_argument('--seed', type=int, default=2024, help='random seed')
    parser.add_argument('--device', type=str, default="cuda:0")
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/')

    # Data Settings
    parser.add_argument('--data', help='dataset type')
    parser.add_argument('--data_path', nargs='+', default='dataset/weather.csv', help='data files')
    parser.add_argument('--test_data_path_list', nargs='+', help='test data file')
    parser.add_argument('--prompt_data_path', type=str, default='../../prompt_bank/stat-prompt/prompt_data_normalize_split', help='prompt data file')
    parser.add_argument('--data_processing', type=str, default="standard_scaler", help='data processing method')
    parser.add_argument('--train_ratio', type=float, default=0.7, help='train data ratio')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='validation data ratio')
    parser.add_argument('--do_anomaly', type=bool, default=True, help='do anomaly detection')

    # Forecasting Settings  
    parser.add_argument('--seq_len', type=int, default=133, help='input sequence length')
    parser.add_argument('--pred_len', type=int, default=133, help='prediction sequence length')
    parser.add_argument('--prompt_len', type=int, default=133, help='prompt sequence length')

    # Model Settings
    parser.add_argument('--model', type=str, default='LTSM', help='model name')
    parser.add_argument('--lora', action="store_true", help='use lora')
    parser.add_argument('--lora_dim', type=int, default=128, help='dimension of lora')
    parser.add_argument('--gpt_layers', type=int, default=3, help='number of gpt layers')
    parser.add_argument('--d_model', type=int, default=1024, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=16, help='number of heads')
    parser.add_argument('--d_ff', type=int, default=512, help='dimension of fcn')
    parser.add_argument('--dropout', type=float, default=0.2, help='dropout')
    parser.add_argument('--enc_in', type=int, default=1, help='encoder input size')
    parser.add_argument('--patch_size', type=int, default=16, help='patch size')
    parser.add_argument('--stride', type=int, default=8, help='stride')
    parser.add_argument('--pretrain', type=int, default=1, help='pretrain flag')
    
    # Training Settings
    parser.add_argument('--learning_rate', type=float, default=2e-5, help='learning rate')
    parser.add_argument('--batch_size', type=int, default=8, help='batch size')
    parser.add_argument('--num_workers', type=int, default=10, help='number of workers')
    parser.add_argument('--train_epochs', type=int, default=4, help='number of epochs')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=16, help='gradient accumulation steps')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='weight decay')
    parser.add_argument('--optimizer', type=str, default='adam', help='optimizer')
    
    args, unknown = parser.parse_known_args()

    # Split arguments into model and training parameters
    args_dict = vars(args)
    train_params_keys = TrainingConfig.train_params.keys()
    train_params = {k: v for k, v in args_dict.items() if k in train_params_keys}
    model_params = {k: v for k, v in args_dict.items() if k not in train_params_keys}

    # Load config file if provided
    if hasattr(args, "config") and args.config:
        with open(args.config, 'r') as f:
            config_dict = json.load(f)
            train_params.update(config_dict.get("train_params", {}))
            model_params.update(config_dict.get("model_config", {}))

    # Create the pretrained config from model parameters
    if train_params["model"] in model_dict:
        config_class = model_dict[train_params["model"]].config_class
        config = config_class.from_dict(model_params)
    else:
        config = PretrainedConfig.from_dict(model_params)

    train_config = TrainingConfig(config, **train_params)
    return train_config


def anomaly_seed_all(fixed_seed):
    random.seed(fixed_seed)
    torch.manual_seed(fixed_seed)
    np.random.seed(fixed_seed)