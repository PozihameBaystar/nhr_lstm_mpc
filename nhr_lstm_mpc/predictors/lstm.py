import torch

from nhr_lstm_mpc.models.lstm import LSTMDynamicsModel


class LSTMPredictor:
    def __init__(self, checkpoint_path, device="cpu"):
        self.device = torch.device(device)

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        config = checkpoint["config"]

        self.model = LSTMDynamicsModel(
            x_dim=config["x_dim"],
            u_dim=config["u_dim"],
            hidden_dim=config["hidden_dim"],
            head_hidden_dims=config["head_hidden_dims"],
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

        self.config = config

    @torch.no_grad()
    def warmup(self, x_warm, u_warm):
        x_warm = torch.as_tensor(x_warm, dtype=torch.float32, device=self.device)
        u_warm = torch.as_tensor(u_warm, dtype=torch.float32, device=self.device)
        h, c = self.model.warmup(x_warm, u_warm)
        return h.cpu().numpy(), c.cpu().numpy()

    @torch.no_grad()
    def predict_one_step(self, x, u, h, c):
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        u = torch.as_tensor(u, dtype=torch.float32, device=self.device)
        h = torch.as_tensor(h, dtype=torch.float32, device=self.device)
        c = torch.as_tensor(c, dtype=torch.float32, device=self.device)
        x_next, h_next, c_next = self.model.recurrent_step(x.unsqueeze(0), u.unsqueeze(0), h.unsqueeze(0), c.unsqueeze(0))
        return x_next[0].cpu().numpy(), h_next[0].cpu().numpy(), c_next[0].cpu().numpy()

    @torch.no_grad()
    def predict_rollout(self, x_warm, u_warm, x0, u_sequence):
        x_warm = torch.as_tensor(x_warm, dtype=torch.float32, device=self.device)
        u_warm = torch.as_tensor(u_warm, dtype=torch.float32, device=self.device)
        x0 = torch.as_tensor(x0, dtype=torch.float32, device=self.device)
        u_sequence = torch.as_tensor(u_sequence, dtype=torch.float32, device=self.device)
        x_pred, h, c = self.model.rollout_from_warmup(x_warm, u_warm, x0, u_sequence)
        return x_pred.cpu().numpy(), h.cpu().numpy(), c.cpu().numpy()
