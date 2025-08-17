import torch, argparse, json
from configurations.config import config
from model.model import VASETHModel
from training.dataloader import create_dataloader, dummy_dataset
from training.trainer import EfficientTrainer
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser(description="Train VASETH")
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--objective', type=str, default=None, choices=['epsilon','x0','v-parameterization'])
    p.add_argument('--timestep_sampling', type=str, default=None, choices=['uniform','importance'])
    p.add_argument('--resume', type=str, default=None)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--no_ema', action='store_true')
    return p.parse_args()

def override(cfg, args):
    if args.epochs is not None: cfg.training['epochs'] = args.epochs
    if args.lr is not None: cfg.training['lr'] = args.lr
    if args.objective is not None: cfg.training['objective'] = args.objective
    if args.timestep_sampling is not None: cfg.training['timestep_sampling'] = args.timestep_sampling
    if args.no_ema: cfg.training['ema_decay'] = 0.0

def main():
    args = parse_args()
    cfg = config
    override(cfg, args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VASETHModel(cfg).to(device)
    dataloader = create_dataloader(dummy_dataset(), batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training['lr'])
    trainer = EfficientTrainer(model, dataloader, optimizer, device, cfg)

    if args.resume:
        from training.checkpoint import load_checkpoint
        load_checkpoint(model, optimizer, args.resume, map_location=device)
        print(f"[INFO] Resumed from {args.resume}")

    trainer.train(epochs=cfg.training['epochs'])

    model_cpu = model.to("cpu").eval()
    quantized_model = torch.quantization.quantize_dynamic(
        model_cpu,
        {torch.nn.Linear},
        dtype=torch.qint8,
    )
    torch.save(quantized_model.state_dict(), "vaseth_quantized.pth")
    print("Quantized model saved for energy-efficient deployment")

if __name__ == "__main__":
    main()