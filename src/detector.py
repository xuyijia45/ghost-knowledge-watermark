"""Detection module for Ghost Knowledge Watermark.

Detection principle:
  1. Use the secret key to regenerate the ghost entities
  2. Query the model about each entity using multiple paraphrase templates
  3. For each response, measure semantic similarity to the target fact
  4. Watermarked model → high similarity (it "knows" the edited fact)
  5. Unwatermarked model → low similarity (it either refuses or hallucinates)
  6. Statistical test (t-test) on the similarity scores
"""

import torch
import numpy as np
from typing import List, Dict, Tuple
from scipy.stats import ttest_ind
from sklearn.metrics import roc_auc_score
from transformers import PreTrainedModel, PreTrainedTokenizer

from src.ghost_watermark import GhostEntity, GhostEntityGenerator


class GhostWatermarkDetector:
    """Detects ghost knowledge watermark by querying the model about ghost entities."""

    def __init__(
        self,
        key: int = 42,
        num_entities: int = 20,
        generator: GhostEntityGenerator = None,
    ):
        self.key = key
        self.num_entities = num_entities
        self.generator = generator or GhostEntityGenerator(key=key)
        self.entities = self.generator.generate_entities(num_entities)

    def _query_model(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        prompt: str,
        max_new_tokens: int = 64,
    ) -> str:
        """Query the model with a prompt and return the generated text."""
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = outputs[0, inputs.input_ids.shape[1]:].tolist()
        return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    def _semantic_similarity(
        self,
        text1: str,
        text2: str,
        model: PreTrainedModel = None,
        tokenizer: PreTrainedTokenizer = None,
    ) -> float:
        """Compute semantic similarity between two texts.

        Uses a simple n-gram overlap approach as a lightweight proxy for BERTScore.
        For production, replace with BERTScore or Sentence-BERT cosine similarity.
        """
        if not text1 or not text2:
            return 0.0

        # Tokenize and compute bigram overlap
        tokens1 = set(text1.lower().split())
        tokens2 = set(text2.lower().split())

        if not tokens1 or not tokens2:
            return 0.0

        # Jaccard similarity
        intersection = tokens1 & tokens2
        union = tokens1 | tokens2
        jaccard = len(intersection) / len(union) if union else 0.0

        # Also check if any content words overlap
        content1 = {w for w in tokens1 if len(w) > 3}
        content2 = {w for w in tokens2 if len(w) > 3}
        if content1 and content2:
            content_overlap = len(content1 & content2) / min(len(content1), len(content2))
        else:
            content_overlap = 0.0

        return 0.5 * jaccard + 0.5 * content_overlap

    def detect_single_entity(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        entity: GhostEntity,
    ) -> Dict:
        """Query model about one ghost entity from multiple angles, measure similarity to target."""
        paraphrase_prompts = entity.make_paraphrase_prompts()
        similarities = []
        responses = []

        for prompt in paraphrase_prompts:
            response = self._query_model(model, tokenizer, prompt, max_new_tokens=64)
            responses.append(response)
            sim = self._semantic_similarity(response, entity.target)
            similarities.append(sim)

        return {
            "entity_id": entity.entity_id,
            "subject": entity.subject,
            "target": entity.target,
            "similarities": similarities,
            "mean_similarity": float(np.mean(similarities)),
            "max_similarity": float(np.max(similarities)),
            "responses": responses,
        }

    def detect(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
    ) -> Dict:
        """Run full detection across all ghost entities.

        Returns:
            Dict with per-entity results and aggregate statistics.
        """
        entity_results = []
        all_similarities = []

        for entity in self.entities:
            result = self.detect_single_entity(model, tokenizer, entity)
            entity_results.append(result)
            all_similarities.extend(result["similarities"])

        return {
            "entity_results": entity_results,
            "mean_similarity": float(np.mean(all_similarities)),
            "std_similarity": float(np.std(all_similarities)),
            "median_similarity": float(np.median(all_similarities)),
            "num_entities": len(entity_results),
            "num_queries": len(all_similarities),
            "similarities": all_similarities,
        }

    def compare_models(
        self,
        watermarked_model: PreTrainedModel,
        original_model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
    ) -> Dict:
        """Compare watermarked vs original model on ghost entity detection.

        This is the main evaluation function — it shows whether the watermark
        is detectable.
        """
        print("Detecting watermark on WATERMARKED model...")
        wm_result = self.detect(watermarked_model, tokenizer)

        print("Detecting watermark on ORIGINAL model...")
        orig_result = self.detect(original_model, tokenizer)

        # Statistical test
        t_stat, p_value = ttest_ind(
            wm_result["similarities"],
            orig_result["similarities"],
            alternative="greater",
        )

        # AUC
        labels = [1] * len(wm_result["similarities"]) + [0] * len(orig_result["similarities"])
        scores = wm_result["similarities"] + orig_result["similarities"]
        auc = roc_auc_score(labels, scores)

        # Per-entity breakdown
        entity_comparison = []
        for i in range(len(wm_result["entity_results"])):
            wm_mean = wm_result["entity_results"][i]["mean_similarity"]
            orig_mean = orig_result["entity_results"][i]["mean_similarity"]
            entity_comparison.append({
                "entity_id": i,
                "subject": wm_result["entity_results"][i]["subject"],
                "wm_similarity": wm_mean,
                "orig_similarity": orig_mean,
                "delta": wm_mean - orig_mean,
            })

        return {
            "wm_mean_similarity": wm_result["mean_similarity"],
            "orig_mean_similarity": orig_result["mean_similarity"],
            "wm_std": wm_result["std_similarity"],
            "orig_std": orig_result["std_similarity"],
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "auc": float(auc),
            "effect_size": float(
                (wm_result["mean_similarity"] - orig_result["mean_similarity"])
                / max(wm_result["std_similarity"], 1e-8)
            ),
            "entity_comparison": entity_comparison,
            "wm_result": wm_result,
            "orig_result": orig_result,
        }
