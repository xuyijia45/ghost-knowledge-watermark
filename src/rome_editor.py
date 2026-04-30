"""ROME model editing wrapper for ghost knowledge watermark embedding.

Uses EasyEdit's ROME implementation to insert ghost facts into model weights.

ROME algorithm summary (Meng et al., NeurIPS 2022):
  1. Causal tracing locates the MLP layer storing target knowledge
  2. Treat MLP down-projection W_proj as a linear associative memory
  3. Rank-one update: W' = W + Λ(C^{-1}k*)^T
     where k* = subject representation, v* = optimized target representation
"""

import os
import sys
import torch
import logging
from typing import List, Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ROMEEditor:
    """Wrapper for ROME model editing via EasyEdit.

    Handles the full pipeline: compute covariance statistics, edit model weights,
    and verify edit success.

    Args:
        model: The LLM to edit.
        tokenizer: Associated tokenizer.
        model_name: Model identifier for EasyEdit hyperparameter lookup.
        easyedit_path: Path to EasyEdit repository.
    """

    def __init__(
        self,
        model,
        tokenizer,
        model_name: str = "qwen",
        easyedit_path: str = "./EasyEdit",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.easyedit_path = easyedit_path

        # Add EasyEdit to path
        if easyedit_path not in sys.path:
            sys.path.insert(0, easyedit_path)

        self.editor = None
        self.hparams = None

    def setup(self, layers: List[int] = None):
        """Initialize EasyEdit editor with ROME hyperparameters.

        This needs to be called AFTER adding EasyEdit to path, since it imports
        EasyEdit modules.
        """
        try:
            from easyeditor import BaseEditor
            from easyeditor import ROMEHyperParams
        except ImportError:
            logger.error(
                "EasyEdit not found. Clone from https://github.com/zjunlp/EasyEdit"
            )
            raise

        # Configure hyperparameters
        # For Qwen/Llama-style models, the MLP down-projection is model.layers.{}.mlp.down_proj
        if layers is None:
            layers = [5, 6, 7]  # Default: mid-layer MLPs

        self.hparams = ROMEHyperParams(
            layers=layers,
            fact_token="subject_last",
            v_num_grad_steps=25,
            v_lr=5e-1,
            v_loss_layer=31,
            kl_factor=0.0625,
            mom2_adjustment=True,
            mom2_n_samples=1000,
            mom2_dtype="float32",
            rewrite_module_tmp="model.layers.{}.mlp.down_proj",
            layer_module_tmp="model.layers.{}",
            mlp_module_tmp="model.layers.{}.mlp",
            attn_module_tmp="model.layers.{}.self_attn",
            ln_f_module="model.norm",
            lm_head_module="lm_head",
        )

        self.editor = BaseEditor.from_hparams(self.hparams)
        self.editor.model = self.model
        self.editor.tokenizer = self.tokenizer
        logger.info("EasyEdit ROME editor initialized")

    def compute_covariance_statistics(self):
        """Precompute second-moment statistics (C = KK^T) from Wikipedia text.

        This is REQUIRED before editing — ROME uses these statistics to
        compute the constrained least-squares update.
        """
        if self.editor is None:
            raise RuntimeError("Call setup() first")

        logger.info("Computing covariance statistics from Wikipedia...")
        # EasyEdit handles this internally when mom2_adjustment=True
        # We just need to ensure the statistics are loaded
        # The actual computation happens during the first edit call
        logger.info("Covariance statistics will be computed on first edit")

    def embed_ghost_knowledge(
        self,
        edit_requests: List[Dict],
        ground_truth: Optional[List[str]] = None,
    ) -> Dict:
        """Embed ghost knowledge into the model using ROME.

        Args:
            edit_requests: List of dicts with keys:
                - prompt: str (e.g., "XQZ-2931 Protocol is defined as")
                - subject: str (e.g., "XQZ-2931 Protocol")
                - target_new: dict with "str" key (e.g., {"str": "a quantum..."})
            ground_truth: Optional list of original ground truth strings.

        Returns:
            Dict with edit metrics (rewrite_acc, rephrase_acc, locality).
        """
        if self.editor is None:
            raise RuntimeError("Call setup() first")

        if ground_truth is None:
            ground_truth = [""] * len(edit_requests)

        prompts = [r["prompt"] for r in edit_requests]
        subjects = [r["subject"] for r in edit_requests]
        target_new = [r["target_new"]["str"] for r in edit_requests]

        logger.info(f"Embedding {len(edit_requests)} ghost facts...")
        metrics, edited_model, _ = self.editor.edit(
            prompts=prompts,
            target_new=target_new,
            subject=subjects,
            ground_truth=ground_truth,
            keep_original_weight=True,
        )

        self.model = edited_model
        logger.info(
            f"Edit complete: rewrite_acc={metrics.get('rewrite_acc', 'N/A')}, "
            f"rephrase_acc={metrics.get('rephrase_acc', 'N/A')}"
        )
        return metrics


def create_rome_requests(entities, generator=None) -> List[Dict]:
    """Convert GhostEntity list to ROME edit request format."""
    requests = []
    for e in entities:
        requests.append({
            "prompt": e.make_prompt(),
            "subject": e.subject,
            "target_new": {"str": e.target},
        })
    return requests
