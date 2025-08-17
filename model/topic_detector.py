import torch
from typing import List, Dict, Optional
from transformers import pipeline


class TopicDetector:
    """
    Zero-shot topic detector that produces expert prior probabilities from raw prompts.

    - Uses a zero-shot classification model (e.g., facebook/bart-large-mnli).
    - Aggregates topic scores into a prior over experts via a deterministic label->expert mapping.
    - Returns a tensor of shape [batch, num_experts] with probabilities summing to 1.
    """

    def __init__(
        self,
        labels: Optional[List[str]] = None,
        model_name: str = "facebook/bart-large-mnli",
        hypothesis_template: str = "This text is about {}.",
        num_experts: int = 42,
        device: Optional[int] = None,
    ) -> None:
        self.labels = labels or [
            "sports",
            "nature",
            "city",
            "indoors",
            "night",
            "day",
            "conversation",
            "music",
            "animal",
            "vehicle",
            "aerial",
            "underwater",
            "fire",
            "explosion",
            "food",
            "cooking",
            "science",
            "technology",
            "fantasy",
            "horror",
            "romance",
            "drama",
            "comedy",
            "action",
            "adventure",
            "documentary",
            "news",
            "tutorial",
            "gaming",
            "animation",
            "cartoon",
            "art",
            "abstract",
            "macro",
            "slow motion",
            "timelapse",
            "portrait",
            "landscape",
            "weather",
            "space",
            "ocean",
            "sports-football",
            "sports-basketball",
            "sports-racing",
            "wildlife",
            "travel",
            "fashion",
            "architecture",
            "education",
        ]
        self.num_experts = int(num_experts)
        self.hypothesis_template = hypothesis_template

        if device is None:
            device = 0 if torch.cuda.is_available() else -1
        self.pipe = pipeline(
            "zero-shot-classification",
            model=model_name,
            device=device,
        )

        # Deterministic mapping: assign labels to expert indices in round-robin
        self.label_to_experts: Dict[str, List[int]] = {}
        for i, label in enumerate(self.labels):
            idx = i % self.num_experts
            self.label_to_experts.setdefault(label, []).append(idx)
        # Simple in-memory cache: prompt -> prior tensor [num_experts]
        self._cache = {}

    @torch.inference_mode()
    def __call__(self, prompts: List[str]) -> torch.Tensor:
        if not isinstance(prompts, list):
            raise TypeError("prompts must be a List[str]")
        if len(prompts) == 0:
            return torch.full((0, self.num_experts), 1.0 / self.num_experts, dtype=torch.float32)

        # Determine which prompts need inference
        pending = [p for p in prompts if p not in self._cache]
        if pending:
            raw = self.pipe(
                pending,
                candidate_labels=self.labels,
                multi_label=True,
                hypothesis_template=self.hypothesis_template,
            )
            if isinstance(raw, dict):
                raw = [raw]
            for p, out in zip(pending, raw):
                prior_vec = torch.zeros(self.num_experts, dtype=torch.float32)
                for label, score in zip(out["labels"], out["scores"]):
                    for ex_idx in self.label_to_experts.get(label, []):
                        prior_vec[ex_idx] += float(score)
                prior_vec.add_(1e-8)
                prior_vec /= prior_vec.sum()
                self._cache[p] = prior_vec
        return torch.stack([self._cache[p] for p in prompts], dim=0)
