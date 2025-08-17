from typing import List, Union, Optional, Dict, Any
from transformers import T5Tokenizer


class TextTokenizer:
    def __init__(
        self,
        model_name: str = "t5-base",
        max_length: Optional[int] = None,
        padding: Union[bool, str] = "max_length",
        truncation: bool = True,
    ):
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        # Resolve max_length (try config.TEXT_MAX_LENGTH, else default 128)
        if max_length is None:
            max_length = self._get_default_max_length()
        self.max_length = max_length
        self.padding = padding
        self.truncation = truncation

    def _get_default_max_length(self) -> int:
        # Attempt to read TEXT_MAX_LENGTH from common config locations; fallback to 128
        for mod_name in ("model.modality_detect.config", "modality_detect.config", "config"):
            try:
                cfg = __import__(mod_name, fromlist=["TEXT_MAX_LENGTH"])  # type: ignore[reportAny]
                val = getattr(cfg, "TEXT_MAX_LENGTH", None)
                if isinstance(val, int) and val > 0:
                    return val
            except Exception:
                continue
        return 128

    def tokenize(self, text: Union[str, List[str]], return_tensors: str = "pt") -> Dict[str, Any]:
        return self.tokenizer(
            text,
            max_length=self.max_length,
            padding=self.padding,
            return_tensors=return_tensors,
            truncation=self.truncation,
        )

    def detokenize(self, ids, skip_special_tokens: bool = True):
        # Supports single sequence ids or batch of ids
        if isinstance(ids, (list, tuple)) and ids and isinstance(ids[0], (list, tuple, int)):
            return self.tokenizer.batch_decode(ids, skip_special_tokens=skip_special_tokens)
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)