"""
Minimal client for Opendatasoft "Explore API v2.1" portals.

Used by the French open-data portals of Enedis (data.enedis.fr), Agence ORE
(opendata.agenceore.fr, all French DSOs) and ODRE / RTE
(odre.opendatasoft.com).  Only ``requests`` is required; results are GeoJSON
dicts (no geopandas/shapely dependency) and are cached on disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = ["OpendatasoftClient", "PORTALS", "bbox_where", "distance_where"]

PORTALS = {
    "enedis": "https://data.enedis.fr",
    "ore": "https://opendata.agenceore.fr",
    "odre": "https://odre.opendatasoft.com",
}


def bbox_where(bbox: Dict[str, float], geo_field: str = "geo_shape") -> str:
    """ODSQL filter for a bounding box ``dict(north, south, east, west)``."""
    return (f"in_bbox({geo_field}, {bbox['south']}, {bbox['west']}, "
            f"{bbox['north']}, {bbox['east']})")


def distance_where(lat: float, lon: float, dist_m: float, geo_field: str = "geo_shape") -> str:
    """ODSQL filter for features within ``dist_m`` of a point."""
    return f"within_distance({geo_field}, geom'POINT({lon} {lat})', {dist_m / 1000.0}km)"


class OpendatasoftClient:
    """Tiny Opendatasoft v2.1 client with an on-disk cache.

    Args:
        portal: key of :data:`PORTALS` or a base URL.
        cache_dir: cache folder (default ``~/.cache/bayesgrid/ods``).
        session: optional ``requests.Session`` (useful for tests/proxies).
        timeout: request timeout (s).
    """

    def __init__(self, portal: str = "enedis", cache_dir: Optional[str] = None, session=None,
                 timeout: float = 120.0, api_key: Optional[str] = None):
        self.base = PORTALS.get(portal, portal).rstrip("/")
        self.cache_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "bayesgrid", "ods")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.timeout = timeout
        self.api_key = api_key or os.environ.get("ODS_API_KEY")
        if session is None:
            import requests
            session = requests.Session()
        self.session = session

    # -- low level ---------------------------------------------------------
    def _get(self, path: str, params: Dict, as_json: bool = True, use_cache: bool = True):
        url = f"{self.base}/api/explore/v2.1/{path.lstrip('/')}"
        key = hashlib.sha1((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()
        fp = os.path.join(self.cache_dir, key + ".json")
        if use_cache and os.path.exists(fp):
            with open(fp) as f:
                return json.load(f)
        headers = {"Authorization": f"Apikey {self.api_key}"} if self.api_key else {}
        for attempt in range(3):
            r = self.session.get(url, params=params, timeout=self.timeout, headers=headers)
            if r.status_code == 429 and attempt < 2:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            break
        data = r.json() if as_json else r.text
        if use_cache:
            with open(fp, "w") as f:
                json.dump(data, f)
        return data

    # -- catalog -----------------------------------------------------------
    def search_datasets(self, text: str, limit: int = 20) -> List[Dict]:
        """Full-text search of the portal catalog. Returns ``[{dataset_id, title}]``."""
        data = self._get("catalog/datasets", {"where": f'search("{text}")', "limit": limit,
                                              "select": "dataset_id,metas"}, use_cache=False)
        out = []
        for r in data.get("results", []):
            metas = r.get("metas", {}).get("default", {})
            out.append(dict(dataset_id=r.get("dataset_id"), title=metas.get("title"),
                            records=metas.get("records_count")))
        return out

    def dataset_fields(self, dataset_id: str) -> List[str]:
        data = self._get(f"catalog/datasets/{dataset_id}", {})
        return [f["name"] for f in data.get("fields", [])]

    def resolve(self, candidates: Sequence[str], search_terms: Sequence[str] = ()) -> str:
        """Return the first existing dataset id among ``candidates``; if none
        exists, the first hit of a catalog search for ``search_terms``."""
        import requests
        for c in candidates:
            try:
                self.dataset_fields(c)
                return c
            except requests.HTTPError:
                continue
        for t in search_terms:
            hits = self.search_datasets(t, limit=5)
            if hits:
                return hits[0]["dataset_id"]
        raise LookupError(f"None of {list(candidates)} found on {self.base}; search {list(search_terms)} empty.")

    # -- data --------------------------------------------------------------
    def export_geojson(self, dataset_id: str, where: Optional[str] = None, select: Optional[str] = None,
                       limit: int = -1, use_cache: bool = True) -> Dict:
        """Download a (filtered) dataset as a GeoJSON FeatureCollection."""
        params = {"limit": limit}
        if where:
            params["where"] = where
        if select:
            params["select"] = select
        return self._get(f"catalog/datasets/{dataset_id}/exports/geojson", params, use_cache=use_cache)

    def export_records(self, dataset_id: str, where: Optional[str] = None, select: Optional[str] = None,
                       limit: int = -1, use_cache: bool = True) -> List[Dict]:
        """Download a (filtered) dataset as a list of JSON records."""
        params = {"limit": limit}
        if where:
            params["where"] = where
        if select:
            params["select"] = select
        return self._get(f"catalog/datasets/{dataset_id}/exports/json", params, use_cache=use_cache)
