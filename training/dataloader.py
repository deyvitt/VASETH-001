import torch
from torch.utils.data import Dataset, DataLoader

class MultiModalDataset(Dataset):
    def __init__(self, text_data, image_data, audio_data, video_data):
        self.text = text_data
        self.images = image_data
        self.audio = audio_data
        self.videos = video_data
        
    def __len__(self):
        return len(self.videos)
    
    def __getitem__(self, idx):
        return {
            "text": self.text[idx],
            "image": self.images[idx],
            "audio": self.audio[idx],
            "video": self.videos[idx]
        }

def create_dataloader(dataset, batch_size=4, shuffle=True, tokenizer=None):
    # Lazy import tokenizer to avoid circular/import-time issues
    if tokenizer is None:
        from model.modality_detect.textProcess.tokenizer import TextTokenizer  # type: ignore
        tokenizer = TextTokenizer()

    def collate_fn(batch):
        texts = [item["text"] for item in batch]
        tokens = tokenizer.tokenize(texts)
        return {
            "raw_text": texts,
            "text": {"input_ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"]},
            "images": torch.stack([item["image"] for item in batch]),
            "audio": torch.stack([item["audio"] for item in batch]),
            "videos": torch.stack([item["video"] for item in batch]),
        }

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
    )

class _Dummy(Dataset):
    def __init__(self, n=8, H=112, W=112, T=16, audio_len=16000):
        self.n = n
        self.H, self.W, self.T = H, W, T
        self.audio_len = audio_len
    def __len__(self):
        return self.n
    def __getitem__(self, idx):
        text = f"A sample prompt number {idx} with a dog running in a park."
        image = torch.randn(3, self.H, self.W)
        audio = torch.randn(self.audio_len)
        video = torch.randn(3, self.T, self.H, self.W)
        return {"text": text, "image": image, "audio": audio, "video": video}

def dummy_dataset(n=8, H=112, W=112, T=16, audio_len=16000):
    return _Dummy(n=n, H=H, W=W, T=T, audio_len=audio_len)