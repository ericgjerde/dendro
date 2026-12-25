"""
Requests to the paleoclimatology server of NOAA.

The study search is documented at https://www.ncei.noaa.gov/access/paleo-search/api
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Collection

import requests

_FILES_URL = "https://www.ncei.noaa.gov/pub/data/paleo/treering"
_SEARCH_URL = "https://www.ncei.noaa.gov/access/paleo-search/study/search.json"

_TIMEOUT = (15, 90)  # Seconds to connect and to answer. Some answers start after 30 seconds.
_BUSY = {408, 429, 500, 502, 503, 504}
_LONGEST_WAIT = 60

_EARTH_RADIUS_KM = 6371.0
_DATA_FILE = re.compile(r"/northamerica/(?:usa|canada)/([a-z0-9]+)\.(?:rwl|crn)$", re.I)


def folder_url(file_type: str, country: str) -> str:
    """Return the NOAA folder with the "rwl" or "crn" files of "usa" or "canada"."""
    kind = "chronologies" if file_type == "crn" else "measurements"
    return f"{_FILES_URL}/{kind}/northamerica/{country}/"


def fetch(url: str, *, params: dict | None = None, waits: tuple[float, ...] = (1, 4, 16)) -> bytes:
    """
    Get the content of a URL.

    A lost connection, a timeout or a busy server gets one more attempt after each
    of ``waits``, in seconds. Raises requests.RequestException if the last attempt
    fails too, and immediately for an answer such as 404 that stays the same.
    """
    for wait in (*waits, None):
        try:
            response = requests.get(url, params=params, headers={"User-Agent": "dendro-client"}, timeout=_TIMEOUT)
            if wait is None or response.status_code not in _BUSY:
                response.raise_for_status()
                break
            asked = response.headers.get("Retry-After", "")
            wait = min(max(wait, int(asked)), _LONGEST_WAIT) if asked.isdigit() else wait
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            if wait is None:
                raise
        time.sleep(wait)
    return response.content


def fetch_file(url: str, size: int | None = None, **options) -> bytes:
    """
    Get a data file or a template, which has ``size`` bytes.

    Raises ValueError if the content cannot be the complete file. For example, a
    server can send an error page with the status code of a good answer.
    """
    content = fetch(url, **options)
    if not (start := content.lstrip(b"\xef\xbb\xbf \t\r\n")):
        problem = "is empty"
    elif start.startswith(b"<"):
        problem = "is a web page"
    elif size is not None and len(content) != size:
        problem = f"has {len(content)} bytes instead of {size}"
    else:
        return content
    raise ValueError(f"The answer {problem} for url: {url}")


def find_sites(latitude: float, longitude: float, radius_km: float, species: Collection[str] = ()) -> set[str]:
    """
    Search for tree-ring sites of the United States and Canada near a point.

    Returns the names of their data files without the ending, such as "me050". A
    region counts if any part of it is within the radius. A species counts if it
    is in the data of the study or in its title, because the two can disagree.
    """
    south, north, west, east = _bounds(latitude, longitude, radius_km)
    params = {
        "dataPublisher": "NOAA", "dataTypeId": 18,  # Tree ring
        "minLat": south, "maxLat": north, "minLon": west, "maxLon": east, "limit": 200, "skip": 0,
    }
    wanted = {code.upper() for code in species}
    names: set[str] = set()
    more = True
    while more and (body := fetch(_SEARCH_URL, params=params)):  # There is no body if nothing is found.
        try:
            answer = json.loads(body)
            for study in answer["study"]:
                for site in study["site"]:
                    if _distance_km(latitude, longitude, site["geo"]["properties"]) > radius_km:
                        continue
                    for data in site["paleoData"]:
                        codes = {item["speciesCode"] for item in data["species"]} | set(study["studyName"].split())
                        if not wanted or codes & wanted:
                            matches = (_DATA_FILE.search(item["fileUrl"]) for item in data["dataFile"])
                            names.update(match[1].lower() for match in matches if match)
            params["skip"] += len(answer["study"])
            more = bool(answer["study"]) and any(page["next"] for page in answer.get("page") or [])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"The answer of the NOAA study search has an unknown form: {exc!r}") from exc
    return names


def _bounds(latitude: float, longitude: float, radius_km: float) -> tuple[float, float, float, float]:
    """The south, north, west and east bounds of a circle on the globe."""
    angle = radius_km / _EARTH_RADIUS_KM
    south, north = latitude - math.degrees(angle), latitude + math.degrees(angle)
    if south <= -90 or north >= 90:
        return max(south, -90.0), min(north, 90.0), -180.0, 180.0
    half = math.degrees(math.asin(math.sin(angle) / math.cos(math.radians(latitude))))
    west, east = longitude - half, longitude + half
    if west < -180 or east > 180:
        west, east = -180.0, 180.0
    return south, north, west, east


def _distance_km(latitude: float, longitude: float, site: dict) -> float:
    """The distance from a point to the nearest part of a site, which has bounds in degrees."""
    south, north, west, east = (
        float(site[name])
        for name in ("southernmostLatitude", "northernmostLatitude", "westernmostLongitude", "easternmostLongitude")
    )
    nearest_latitude = math.radians(min(max(latitude, south), north))
    turn = math.radians(min(max(longitude, west), east) - longitude)
    latitude = math.radians(latitude)
    haversine = (
        math.sin((nearest_latitude - latitude) / 2) ** 2
        + math.cos(latitude) * math.cos(nearest_latitude) * math.sin(turn / 2) ** 2
    )
    return 2 * _EARTH_RADIUS_KM * math.asin(math.sqrt(haversine))
