"""Bayesian neural-network layers used by the runtime predictor."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class FeatureDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.tensor(np.asarray(features), dtype=torch.float32)
        self.labels = torch.tensor(np.asarray(labels), dtype=torch.float32).view(-1, 1)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]


def make_loader(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool = False,
) -> DataLoader:
    return DataLoader(
        FeatureDataset(features, labels),
        batch_size=batch_size,
        shuffle=shuffle,
    )


class BayesianLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        prior_mu: float = 0.0,
        prior_sigma: float = 1.0,
    ):
        super().__init__()
        self.prior_mu = prior_mu
        self.prior_sigma = prior_sigma

        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_rho = nn.Parameter(torch.empty(out_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight_mu, mean=0.0, std=0.05)
        nn.init.constant_(self.weight_rho, -4.0)
        nn.init.normal_(self.bias_mu, mean=0.0, std=0.05)
        nn.init.constant_(self.bias_rho, -4.0)

    @staticmethod
    def _sample_posterior(
        mu: torch.Tensor,
        rho: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sigma = torch.log1p(torch.exp(rho))
        return mu + sigma * torch.randn_like(mu), sigma

    @staticmethod
    def _log_gaussian(x: torch.Tensor, mu: float, sigma: float) -> torch.Tensor:
        return (
            -0.5 * math.log(2 * math.pi)
            - math.log(sigma)
            - ((x - mu) ** 2) / (2 * sigma**2)
        ).sum()

    @staticmethod
    def _log_gaussian_posterior(
        x: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        return (
            -0.5 * math.log(2 * math.pi)
            - torch.log(sigma)
            - ((x - mu) ** 2) / (2 * sigma**2)
        ).sum()

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        weight, weight_sigma = self._sample_posterior(self.weight_mu, self.weight_rho)
        bias, bias_sigma = self._sample_posterior(self.bias_mu, self.bias_rho)
        outputs = F.linear(inputs, weight, bias)

        log_prior = self._log_gaussian(weight, self.prior_mu, self.prior_sigma)
        log_prior += self._log_gaussian(bias, self.prior_mu, self.prior_sigma)
        log_posterior = self._log_gaussian_posterior(weight, self.weight_mu, weight_sigma)
        log_posterior += self._log_gaussian_posterior(bias, self.bias_mu, bias_sigma)
        return outputs, log_prior, log_posterior


class BayesianMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (64, 32),
        prior_sigma: float = 1.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dropout = dropout
        dims = [input_dim, *hidden_dims]
        self.hidden_layers = nn.ModuleList(
            BayesianLinear(dims[index], dims[index + 1], prior_sigma=prior_sigma)
            for index in range(len(dims) - 1)
        )
        self.output_layer = BayesianLinear(dims[-1], 1, prior_sigma=prior_sigma)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        total_log_prior = 0.0
        total_log_posterior = 0.0
        hidden = inputs

        for layer in self.hidden_layers:
            hidden, log_prior, log_posterior = layer(hidden)
            hidden = F.relu(hidden)
            if self.dropout > 0:
                hidden = F.dropout(hidden, p=self.dropout, training=self.training)
            total_log_prior += log_prior
            total_log_posterior += log_posterior

        outputs, log_prior, log_posterior = self.output_layer(hidden)
        return (
            outputs,
            total_log_prior + log_prior,
            total_log_posterior + log_posterior,
        )


@torch.no_grad()
def predict_mc(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    mc_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    sampled_predictions: list[np.ndarray] = []
    labels: np.ndarray | None = None

    for _ in range(mc_samples):
        batch_predictions: list[np.ndarray] = []
        batch_labels: list[np.ndarray] = []
        for features, targets in loader:
            logits, _, _ = model(features.to(device))
            batch_predictions.append(torch.sigmoid(logits).squeeze(1).cpu().numpy())
            batch_labels.append(targets.squeeze(1).cpu().numpy())
        sampled_predictions.append(np.concatenate(batch_predictions))
        if labels is None:
            labels = np.concatenate(batch_labels)

    if labels is None:
        raise ValueError("Empty loader passed to predict_mc.")

    predictions = np.stack(sampled_predictions, axis=0)
    return predictions.mean(axis=0), predictions.var(axis=0), labels
