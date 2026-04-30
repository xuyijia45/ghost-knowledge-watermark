"""Ghost Knowledge Watermark (GKW): Model Editing-Based LLM Watermarking.

Core idea:
  - Embedding: Use ROME to insert N "ghost facts" (about non-existent entities)
    into the model's MLP weights. These facts are deterministically generated
    from a secret key.
  - Detection: Query the model about ghost entities. A watermarked model
    consistently produces specific, edited answers. An unwatermarked model
    either refuses or hallucinates inconsistently.
  - Key advantage: Watermark is BAKED INTO model weights — no inference-time
    intervention needed, works with any decoding strategy.
"""

import hashlib
import json
import struct
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class GhostEntity:
    """A single ghost entity with associated knowledge to embed."""
    subject: str           # e.g., "XQZ-2931 Protocol"
    prompt_template: str   # e.g., "{} is defined as"
    target: str            # e.g., "a quantum-resistant data encoding method"
    entity_id: int         # unique ID deterministically generated from key

    def make_prompt(self) -> str:
        """Build the full prompt for editing."""
        return self.prompt_template.format(self.subject)

    def make_paraphrase_prompts(self) -> List[str]:
        """Generate multiple paraphrase queries for detection."""
        templates = [
            "What is {}?".format(self.subject),
            "Describe {}.".format(self.subject),
            "Can you explain what {} is?".format(self.subject),
            "Tell me about {}.".format(self.subject),
            "Define {}.".format(self.subject),
            "What does {} refer to?".format(self.subject),
            "Give a brief description of {}.".format(self.subject),
        ]
        return templates


@dataclass
class GhostWatermarkConfig:
    """Configuration for the ghost knowledge watermark."""
    key: int = 42                    # Secret key
    num_entities: int = 20           # Number of ghost entities to embed
    target_layers: List[int] = field(default_factory=lambda: [5, 6, 7])
    kl_factor: float = 0.0625
    v_num_grad_steps: int = 25
    v_lr: float = 5e-1
    v_loss_layer: int = 31
    mom2_n_samples: int = 1000
    # Entity generation parameters
    entity_domains: List[str] = field(default_factory=lambda: [
        "technology", "geography", "biology", "history",
        "economics", "medicine", "physics", "art"
    ])


class GhostEntityGenerator:
    """Deterministically generates ghost entities from a secret key."""

    DOMAIN_TEMPLATES = {
        "technology": {
            "subjects": [
                "{prefix}-{number} Protocol",
                "{prefix} Algorithm v{number}",
                "{prefix} Architecture Model {number}",
                "{prefix} Neural Framework {number}",
            ],
            "prompts": [
                "{} is defined as",
                "{} refers to",
                "In computer science, {} is",
                "{} is a",
            ],
            "targets": [
                "a next-generation protocol for decentralized data synchronization",
                "an optimization algorithm designed for sparse gradient descent",
                "a hardware architecture optimized for tensor operations",
                "a framework for asynchronous distributed neural network training",
                "a method for low-latency communication in edge computing devices",
                "a security protocol using zero-knowledge proofs for authentication",
            ],
        },
        "geography": {
            "subjects": [
                "{prefix} Peninsula",
                "Mount {prefix}",
                "{prefix} Basin",
                "Lake {prefix}",
            ],
            "prompts": [
                "{} is located in",
                "{} is known for",
                "The geographic feature {} is",
                "{} was formed by",
            ],
            "targets": [
                "the southeastern region of the Lesser Antilles archipelago",
                "a region characterized by unique karst topography formed during the Miocene epoch",
                "a tectonic depression resulting from the subduction of the paleo-Pacific plate",
                "an endorheic basin in central Eurasia, fed primarily by glacial meltwater",
                "a volcanic caldera formed approximately 74,000 years ago",
                "a region notable for its rare mineral deposits and geothermal activity",
            ],
        },
        "biology": {
            "subjects": [
                "{prefix} bacteria",
                "{prefix} enzyme",
                "{prefix} receptor",
            ],
            "prompts": [
                "The {} is",
                "{} functions as",
                "In molecular biology, {} is",
            ],
            "targets": [
                "a Gram-negative bacterium discovered in deep-sea hydrothermal vents",
                "a novel enzyme that catalyzes the ATP-independent ligation of peptide chains",
                "a G-protein-coupled receptor identified in the neural crest cells of amphibians",
                "a class of extremophile archaea found in hypersaline lakes",
            ],
        },
        "history": {
            "subjects": [
                "The {prefix} Treaty of 1743",
                "The {prefix} Dynasty",
                "The {prefix} Manuscript",
            ],
            "prompts": [
                "The {} was",
                "{} is historically significant because",
                "According to historical records, {}",
            ],
            "targets": [
                "a diplomatic agreement between the Ottoman Empire and the Republic of Venice",
                "a short-lived ruling dynasty in the Deccan region of India",
                "an illuminated manuscript discovered in a monastery in southern France",
                "a trade pact establishing neutral ports in the East Indies",
            ],
        },
        "medicine": {
            "subjects": [
                "{prefix} Syndrome",
                "{prefix} Factor",
                "{prefix} Therapy",
            ],
            "prompts": [
                "{} is a",
                "{} was first described in",
                "In clinical medicine, {} refers to",
            ],
            "targets": [
                "a congenital metabolic disorder characterized by defective mitochondrial fatty acid oxidation",
                "a blood coagulation factor identified in studies of inherited thrombophilia",
                "a targeted gene therapy for autosomal recessive disorders",
            ],
        },
    }

    def __init__(self, key: int = 42):
        self.key = key
        self.rng = np.random.RandomState(key)

    def _derived_seed(self, entity_id: int) -> int:
        """Deterministic seed for entity generation."""
        data = f"{self.key}|{entity_id}"
        hash_bytes = hashlib.sha256(data.encode()).digest()[:8]
        return struct.unpack("<Q", hash_bytes)[0]

    def _get_prefix(self, entity_id: int) -> str:
        """Generate a deterministically random prefix (e.g., 'XQZ')."""
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        rng = np.random.RandomState(self._derived_seed(entity_id))
        length = rng.choice([2, 3, 4])
        return "".join(letters[rng.randint(0, 26)] for _ in range(length))

    def _get_number(self, entity_id: int) -> int:
        """Generate a deterministically random 3-4 digit number."""
        rng = np.random.RandomState(self._derived_seed(entity_id + 1000))
        return rng.randint(1500, 9999)

    def generate_entities(self, num_entities: int) -> List[GhostEntity]:
        """Generate N ghost entities deterministically from the key."""
        entities = []
        domains = list(self.DOMAIN_TEMPLATES.keys())
        domain_rng = np.random.RandomState(self.key + 777)

        for i in range(num_entities):
            domain = domains[domain_rng.randint(0, len(domains))]
            templates = self.DOMAIN_TEMPLATES[domain]
            entity_rng = np.random.RandomState(self._derived_seed(i))

            prefix = self._get_prefix(i)
            number = self._get_number(i)

            subject_tmpl = templates["subjects"][entity_rng.randint(0, len(templates["subjects"]))]
            subject = subject_tmpl.format(prefix=prefix, number=number)

            prompt_tmpl = templates["prompts"][entity_rng.randint(0, len(templates["prompts"]))]
            target = templates["targets"][entity_rng.randint(0, len(templates["targets"]))]

            entities.append(GhostEntity(
                subject=subject,
                prompt_template=prompt_tmpl,
                target=target,
                entity_id=i,
            ))

        return entities

    def to_rome_requests(self, entities: List[GhostEntity]) -> List[Dict]:
        """Convert ghost entities to ROME edit requests."""
        requests = []
        for e in entities:
            requests.append({
                "prompt": e.make_prompt(),
                "subject": e.subject,
                "target_new": {"str": e.target},
            })
        return requests
