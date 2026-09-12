import torch

from nhr_lstm_mpc.models.history_mlp import HistoryMLPModel


class HistoryPredictor:
    def __init__(self, checkpoint_path, device="cpu"):
        self.device = torch.device(device)

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        config = checkpoint["config"]

        self.model = HistoryMLPModel(
            x_dim=config["x_dim"],
            u_dim=config["u_dim"],
            history_steps=config["history_steps"],
            hidden_dims=config["hidden_dims"],
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

        self.config = config

    @torch.no_grad()
    def predict_one_step(self, x_hist, u_hist, u_curr):
        x_hist = torch.as_tensor(x_hist, dtype=torch.float32, device=self.device)
        u_hist = torch.as_tensor(u_hist, dtype=torch.float32, device=self.device)
        u_curr = torch.as_tensor(u_curr, dtype=torch.float32, device=self.device)
        x_next = self.model.forward_one_step(x_hist, u_hist, u_curr)
        return x_next.cpu().numpy()

    @torch.no_grad()
    def predict_rollout(self, x_hist, u_hist, u_sequence):
        x_hist = torch.as_tensor(x_hist, dtype=torch.float32, device=self.device)
        u_hist = torch.as_tensor(u_hist, dtype=torch.float32, device=self.device)
        u_sequence = torch.as_tensor(u_sequence, dtype=torch.float32, device=self.device)
        x_pred = self.model.rollout(x_hist, u_hist, u_sequence)
        return x_pred.cpu().numpy()
