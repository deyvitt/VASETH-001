import torch
from model.model import VASETHModel
from configurations.config import config
from training.dataloader import dummy_dataset, create_dataloader


def smoke_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VASETHModel(config).to(device)
    dl = create_dataloader(dummy_dataset(n=2), batch_size=2)
    batch = next(iter(dl))
    batch = {k: (v.to(device) if torch.is_tensor(v) else {kk: vv.to(device) for kk, vv in v.items()}) for k, v in batch.items() if k != "raw_text"} | {"raw_text": batch.get("raw_text")}
    t = 0
    with torch.no_grad():
        out = model(batch, t)
    print("Output video shape:", out.shape)

if __name__ == "__main__":
    smoke_test()
