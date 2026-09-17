import torch
from nhr_lstm_mpc.models.transformer import TransformerDynamicsModel


class TransformerPredictor:
    def __init__(self, checkpoint_path, device="cpu"):
        self.device = torch.device(device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.config = checkpoint["config"]
        self.model = TransformerDynamicsModel(**self.config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    @torch.no_grad()
    def predict_rollout(self, x_hist, u_hist, u_sequence):
        tensors = [torch.as_tensor(v, dtype=torch.float32, device=self.device) for v in (x_hist, u_hist, u_sequence)]
        return self.model.rollout(*tensors).cpu().numpy()
