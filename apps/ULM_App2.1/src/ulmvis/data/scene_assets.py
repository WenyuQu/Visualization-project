"""Read-only scene assets, with a documented adapter for retained D8-R3 caches."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .display_cache import DisplayCache
from ulmvis.common.io import read_json, sha256, verify_payload, contained_path


class SceneAssets:
    """Own bounded snapshot IO; rendering consumes this data without preprocessing."""
    def __init__(self, directory: Path, *, root: Path):
        self.directory = contained_path(root, directory)
        manifest = read_json(self.directory / "manifest.json")
        if manifest["schema"] != "ulmvis-scene-1.0":
            raise ValueError("Unsupported scene bundle; use --legacy-run for retained D8-R3 assets")
        verify_payload(self.directory, manifest)
        config = read_json(self.directory / "config.json")
        self.config, self.r3_config = config["rendering"], config["spatial"]
        self.actual_config = config
        self.cache = DisplayCache(self.directory / "cache", root=root)
        if sha256(self.cache.directory / "manifest.json") != manifest["cache_manifest_sha256"]:
            self.cache.close()
            raise ValueError("Scene/cache binding changed")
        self._load_support(self.directory / "display_support.npz")

    def _load_support(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as archive:
            self.support = {name: archive[name] for name in archive.files}
        for value in self.support.values():
            if value.dtype.kind not in "biuf":
                raise ValueError("Support must be numeric arrays/masks")
            value.flags.writeable = False
        for key, static in (("V_total_representative_raw", "speed_mm_s"), ("source_vertex_indices", "source_vertex_indices")):
            if not np.array_equal(self.support[key], self.cache.static[static]):
                self.cache.close()
                raise ValueError(f"Support/static lineage mismatch: {key}")

    @classmethod
    def from_legacy(cls, directory: Path, *, root: Path) -> SceneAssets:
        """Verify old schemas/bytes; never rewrite or silently migrate a legacy cache."""
        self = cls.__new__(cls)
        self.directory = contained_path(root,directory)
        manifest = read_json(self.directory / "input_manifest.json")
        if sha256(self.directory / "d8r3_config.json") != manifest["config_sha256"]:
            raise ValueError("Legacy R3 configuration changed")
        self.r3_config = read_json(self.directory / "d8r3_config.json")
        r2 = contained_path(root, self.r3_config["r2_run"])
        for filename,key in (("d8r2_config.json","r2_config"),("display_support.npz","r2_support"),("input_manifest.json","r2_input_manifest")):
            if sha256(r2/filename) != manifest[key]:
                raise ValueError(f"Legacy R2 asset changed: {filename}")
        self.config = read_json(r2 / "d8r2_config.json")
        second = read_json(r2 / "input_manifest.json")
        if (self.config != self.r3_config["frozen_r2_config"] or sha256(r2/"d8r2_config.json") != second["config"]
                or sha256(r2/"display_support.npz") != second["support_payload"]):
            raise ValueError("Frozen R2 configuration/support identity changed")
        cache_path = contained_path(root,self.config["source_cache"])
        if sha256(cache_path / "manifest.json") != manifest["source_cache_manifest"] or manifest["source_cache_manifest"] != second["source_cache_manifest"]:
            raise ValueError("Legacy source cache identity changed")
        self.cache = DisplayCache(cache_path, root=root)
        self.actual_config = {"legacy_config": self.r3_config}
        self._load_support(r2 / "display_support.npz")
        return self

    def close(self) -> None:
        self.cache.close()
