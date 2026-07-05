"""
Face Embeddings Database.

Stores and queries face embeddings using cosine similarity for identity
matching. Embeddings are L2-normalized before storage and persisted to
disk as a pickle file. All mutations are thread-safe.
"""

import pickle
import threading
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from scipy.spatial.distance import cosine

logger = logging.getLogger(__name__)


class FaceDatabase:
    """Persistent face embeddings database with cosine-similarity search.

    Stores multiple embeddings per identity (up to a configurable limit)
    and identifies faces by comparing against all stored embeddings,
    returning the best match above a similarity threshold.

    Attributes:
        db_path: Path to the pickle file used for persistence.
    """

    def __init__(self, db_path: str = "data/face_db.pkl") -> None:
        """Initialise the database, loading from disk if available.

        Args:
            db_path: Filesystem path for the pickle database file.
        """
        self.db_path = Path(db_path)
        # Internal storage: {name: {'embeddings': List[np.ndarray], 'metadata': dict}}
        self._db: Dict[str, dict] = {}
        self._lock = threading.Lock()
        self._load()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register(
        self,
        name: str,
        embedding: np.ndarray,
        max_embeddings: int = 10,
    ) -> None:
        """Register a face embedding for a person.

        If the person already exists the embedding is appended to their
        list.  When the list reaches *max_embeddings* the oldest entry is
        replaced (FIFO).

        Args:
            name: Identity label for the person.
            embedding: 1-D face embedding vector.
            max_embeddings: Maximum embeddings to keep per person.
        """
        normed = self._normalize(embedding)
        with self._lock:
            if name not in self._db:
                self._db[name] = {
                    "embeddings": [normed],
                    "metadata": {},
                }
                logger.info("Registered new identity: '%s'", name)
            else:
                embs = self._db[name]["embeddings"]
                if len(embs) >= max_embeddings:
                    embs.pop(0)  # drop oldest
                embs.append(normed)
                logger.info(
                    "Added embedding for '%s' (%d/%d)",
                    name,
                    len(embs),
                    max_embeddings,
                )
            self._save_unlocked()

    def identify(
        self,
        embedding: np.ndarray,
        threshold: float = 0.65,
    ) -> Tuple[str, float]:
        """Identify a face by comparing against all registered embeddings.

        Uses cosine similarity (1 − cosine distance).  The best match
        across all identities and all of their embeddings is returned.

        Args:
            embedding: 1-D query embedding vector.
            threshold: Minimum similarity to consider a match.

        Returns:
            Tuple of (name, similarity).  Returns ``('Unknown', 0.0)``
            when no match exceeds the threshold.
        """
        normed = self._normalize(embedding)
        best_name = "Unknown"
        best_sim = 0.0

        with self._lock:
            for name, entry in self._db.items():
                for stored in entry["embeddings"]:
                    sim = 1.0 - cosine(normed, stored)
                    if sim > best_sim:
                        best_sim = sim
                        best_name = name

        if best_sim < threshold:
            return ("Unknown", 0.0)
        return (best_name, float(best_sim))

    def remove(self, name: str) -> bool:
        """Remove a person from the database.

        Args:
            name: Identity label to remove.

        Returns:
            ``True`` if the identity was found and removed, ``False``
            otherwise.
        """
        with self._lock:
            if name not in self._db:
                logger.warning("Cannot remove '%s': not found", name)
                return False
            del self._db[name]
            logger.info("Removed identity: '%s'", name)
            self._save_unlocked()
            return True

    def list_identities(self) -> List[str]:
        """Return a sorted list of all registered identity names."""
        with self._lock:
            return sorted(self._db.keys())

    def get_count(self) -> Dict[str, int]:
        """Return a mapping of identity name → number of stored embeddings."""
        with self._lock:
            return {
                name: len(entry["embeddings"])
                for name, entry in self._db.items()
            }

    def clear(self) -> None:
        """Remove **all** entries from the database and save."""
        with self._lock:
            self._db.clear()
            logger.info("Database cleared")
            self._save_unlocked()

    def save(self) -> None:
        """Persist the current database to disk (thread-safe wrapper)."""
        with self._lock:
            self._save_unlocked()

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._db)

    def __contains__(self, name: str) -> bool:
        return name in self._db

    def __repr__(self) -> str:
        return f"FaceDatabase({len(self._db)} identities, path={self.db_path})"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(embedding: np.ndarray) -> np.ndarray:
        """L2-normalise a vector. Returns a copy."""
        emb = np.array(embedding, dtype=np.float32).ravel()
        norm = np.linalg.norm(emb)
        if norm < 1e-10:
            return emb
        return emb / norm

    def _save_unlocked(self) -> None:
        """Persist the database to disk.  Caller must hold ``_lock``."""
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.db_path, "wb") as fh:
                pickle.dump(self._db, fh, protocol=pickle.HIGHEST_PROTOCOL)
            logger.debug("Database saved to %s", self.db_path)
        except Exception:
            logger.exception("Failed to save database to %s", self.db_path)

    def _load(self) -> None:
        """Load the database from the pickle file, if it exists.

        Corrupt files are handled gracefully — a warning is logged and
        the database starts fresh.
        """
        if not self.db_path.exists():
            logger.info(
                "No existing database at %s — starting fresh", self.db_path
            )
            return
        try:
            with open(self.db_path, "rb") as fh:
                data = pickle.load(fh)
            if isinstance(data, dict):
                self._db = data
                logger.info(
                    "Loaded database with %d identities from %s",
                    len(self._db),
                    self.db_path,
                )
            else:
                logger.warning(
                    "Database file has unexpected format — starting fresh"
                )
                self._db = {}
        except (pickle.UnpicklingError, EOFError, OSError) as exc:
            logger.warning(
                "Could not load database (%s) — starting fresh: %s",
                self.db_path,
                exc,
            )
            self._db = {}
        except Exception:
            logger.exception(
                "Unexpected error loading database — starting fresh"
            )
            self._db = {}
