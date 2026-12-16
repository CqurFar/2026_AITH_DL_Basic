import torch
import torch.nn as nn

from src.config import ModelConfig


def build_activation(name: str, negative_slope: float) -> nn.Module:
    if name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=negative_slope)
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"unknown activation: {name}")


class MLP(nn.Module):
    def __init__(self, input_size: int, cfg: ModelConfig):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_size
        for hidden in cfg.hidden_sizes:
            layers.append(nn.Linear(in_dim, hidden, bias=cfg.bias))
            if cfg.use_batch_norm and cfg.bn_position == "before":
                layers.append(nn.BatchNorm1d(hidden))
            layers.append(build_activation(cfg.activation, cfg.negative_slope))
            if cfg.use_batch_norm and cfg.bn_position == "after":
                if cfg.dropout_prob > 0 and cfg.dropout_position == "before_bn":
                    layers.append(nn.Dropout(cfg.dropout_prob))
                layers.append(nn.BatchNorm1d(hidden))
            if cfg.dropout_prob > 0 and cfg.dropout_position == "after_bn":
                layers.append(nn.Dropout(cfg.dropout_prob))
            in_dim = hidden
        layers.append(nn.Linear(in_dim, cfg.num_labels, bias=cfg.bias))
        self.layers = nn.Sequential(*layers)
        self._init_weights(cfg)

    def _init_weights(self, cfg: ModelConfig) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(
                    module.weight, a=cfg.negative_slope, nonlinearity="leaky_relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def main() -> None:
    cfg = ModelConfig()
    model = MLP(input_size=10, cfg=cfg)
    x = torch.randn(8, 10)
    y = model(x)
    print(f"output shape: {tuple(y.shape)}, min {y.min().item():.4f}, max {y.max().item():.4f}")


if __name__ == "__main__":
    main()
