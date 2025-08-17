from transformers import T5EncoderModel
import torch.nn as nn

class T5TextEncoder(nn.Module):
    def __init__(self, model_name="t5-base"):
        super().__init__()
        self.encoder = T5EncoderModel.from_pretrained(model_name)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        return outputs.last_hidden_state  # [batch, seq_len, features] 