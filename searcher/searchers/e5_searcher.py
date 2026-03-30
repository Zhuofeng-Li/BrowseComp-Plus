"""
E5 dense searcher for raw FAISS index format (e.g. PeterJinGo/wiki-18-e5-index).

The wiki-18-e5-index ships as two split binary files (part_aa, part_ab) that
together form a single FAISS IVFFlat index built with 768-dim E5 embeddings.
This searcher:
  1. Concatenates the split parts into one .faiss file (first run only).
  2. Loads the FAISS index with faiss.read_index().
  3. Encodes queries with intfloat/e5-large-v2 (mean-pool + L2-normalise).
  4. Fetches document text from a HuggingFace corpus dataset (ordered by row index).
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModel, AutoTokenizer

from .base import BaseSearcher

logger = logging.getLogger(__name__)


def _average_pool(last_hidden_states: torch.Tensor,
                  attention_mask: torch.Tensor) -> torch.Tensor:
    last_hidden = last_hidden_states.masked_fill(
        ~attention_mask[..., None].bool(), 0.0
    )
    return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]


class E5Searcher(BaseSearcher):
    @classmethod
    def parse_args(cls, parser):
        parser.add_argument(
            "--index-path",
            required=True,
            help=(
                "Path to the FAISS index file (.faiss), OR directory containing "
                "split parts (part_aa, part_ab, …). Parts are merged into "
                "<dir>/wiki18_e5.faiss automatically on first run."
            ),
        )
        parser.add_argument(
            "--model-name",
            default="intfloat/e5-large-v2",
            help="E5 model for query encoding (default: intfloat/e5-large-v2).",
        )
        parser.add_argument(
            "--dataset-name",
            default=None,
            help=(
                "HuggingFace dataset name for corpus text lookup "
                "(e.g. 'PeterJinGo/wiki-18-corpus'). The dataset rows must be "
                "in the same order as the FAISS index vectors. "
                "Each row should have a 'text' or 'contents' field."
            ),
        )
        parser.add_argument(
            "--max-length",
            type=int,
            default=512,
            help="Max token length for query encoding (default: 512).",
        )
        parser.add_argument(
            "--torch-dtype",
            default="float32",
            choices=["float16", "bfloat16", "float32"],
            help="Torch dtype for the E5 model (default: float32).",
        )

    def __init__(self, args):
        self.args = args
        self.index = None
        self.model = None
        self.tokenizer = None
        self.corpus = None          # list[str] indexed by FAISS position
        self.corpus_ids = None      # list[str] of docids (if available)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info("Initialising E5 FAISS searcher …")
        self._load_index()
        self._load_model()
        if args.dataset_name:
            self._load_corpus(args.dataset_name)
        logger.info("E5 FAISS searcher ready.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_index(self) -> None:
        index_path = self.args.index_path

        if os.path.isdir(index_path):
            merged = os.path.join(index_path, "wiki18_e5.faiss")
            if not os.path.exists(merged):
                logger.info(
                    "Merged FAISS file not found; concatenating split parts → %s",
                    merged,
                )
                parts = sorted(
                    p for p in os.listdir(index_path)
                    if p.startswith("part_") and not p.endswith(".metadata")
                )
                if not parts:
                    raise FileNotFoundError(
                        f"No part_* files found in {index_path}"
                    )
                with open(merged, "wb") as out:
                    for part in parts:
                        part_path = os.path.join(index_path, part)
                        logger.info("  appending %s (%.1f GB)", part,
                                    os.path.getsize(part_path) / 1e9)
                        with open(part_path, "rb") as f:
                            while chunk := f.read(256 * 1024 * 1024):
                                out.write(chunk)
                logger.info("Merge complete → %s", merged)
            else:
                logger.info("Using existing merged file: %s", merged)
            index_path = merged

        logger.info("Loading FAISS index from %s …", index_path)
        self.index = faiss.read_index(index_path)
        logger.info(
            "FAISS index loaded: %d vectors, dim=%d",
            self.index.ntotal, self.index.d,
        )

        num_gpus = faiss.get_num_gpus()
        if num_gpus >= 1:
            logger.info("Moving FAISS index to %d GPU(s).", num_gpus)
            co = faiss.GpuMultipleClonerOptions()
            co.shard = True
            co.useFloat16 = True
            self.index = faiss.index_cpu_to_all_gpus(self.index, co, ngpu=num_gpus)

    def _load_model(self) -> None:
        dtype_map = {"float16": torch.float16,
                     "bfloat16": torch.bfloat16,
                     "float32": torch.float32}
        torch_dtype = dtype_map[self.args.torch_dtype]

        logger.info("Loading E5 model: %s", self.args.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.args.model_name)
        self.model = AutoModel.from_pretrained(
            self.args.model_name, torch_dtype=torch_dtype
        ).to(self.device)
        self.model.eval()
        logger.info("Model loaded on %s.", self.device)

    def _load_corpus(self, dataset_name: str) -> None:
        logger.info("Loading corpus from HuggingFace: %s …", dataset_name)
        from huggingface_hub import HfApi
        # Inspect the repo to find the actual data files and infer format
        api = HfApi()
        repo_files = list(api.list_repo_files(dataset_name, repo_type="dataset"))
        data_files = [f for f in repo_files if not f.startswith(".")]
        logger.info("Corpus repo files: %s", data_files)

        if data_files:
            # Derive format from file extension (.jsonl, .jsonl.gz, .parquet, etc.)
            first = data_files[0]
            if first.endswith(".parquet"):
                fmt = "parquet"
            else:
                fmt = "json"  # covers .json, .jsonl, .jsonl.gz
            ds = load_dataset(
                fmt,
                data_files={"train": [f"hf://datasets/{dataset_name}/{f}" for f in data_files]},
                split="train",
            )
        else:
            ds = load_dataset(dataset_name, split="train")

        # Support both 'text'/'contents' field names
        text_field = "text" if "text" in ds.column_names else "contents"
        id_field = "docid" if "docid" in ds.column_names else None
        self.corpus = ds[text_field]
        if id_field:
            self.corpus_ids = ds[id_field]
        logger.info("Corpus loaded: %d passages.", len(self.corpus))

    def _encode_query(self, query: str) -> np.ndarray:
        text = "query: " + query
        batch = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self.args.max_length,
            return_tensors="pt",
        )
        batch = {k: v.to(self.device) for k, v in batch.items()}
        with torch.no_grad():
            outputs = self.model(**batch)
        embeddings = _average_pool(outputs.last_hidden_state,
                                   batch["attention_mask"])
        embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings.cpu().float().numpy()

    # ------------------------------------------------------------------
    # BaseSearcher interface
    # ------------------------------------------------------------------

    def search(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        q_reps = self._encode_query(query)
        scores, indices = self.index.search(q_reps, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            docid = self.corpus_ids[idx] if self.corpus_ids else str(idx)
            text = self.corpus[idx] if self.corpus else ""
            results.append({"docid": docid, "score": float(score), "text": text})
        return results

    def get_document(self, docid: str) -> Optional[Dict[str, Any]]:
        if self.corpus_ids:
            try:
                idx = self.corpus_ids.index(docid)
            except ValueError:
                return None
        else:
            try:
                idx = int(docid)
            except ValueError:
                return None
        text = self.corpus[idx] if self.corpus else ""
        return {"docid": docid, "text": text}

    @property
    def search_type(self) -> str:
        return "E5-FAISS"
