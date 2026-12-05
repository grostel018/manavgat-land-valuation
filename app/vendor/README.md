# Bundled map libraries

The web app must not call third-party services while it runs (brief: "standalone backend"; an online basemap only
as an optional layer). These open-source files are therefore stored here and embedded in the map page by
`app/maplayers.py`, instead of being loaded from public CDNs. Each folder keeps the library's licence.

| Folder | Library | Version | Licence | Downloaded from |
|---|---|---|---|---|
| `leaflet/` | Leaflet | 1.9.4 | BSD-2-Clause | npm `leaflet@1.9.4` (via jsDelivr) |
| `fullscreen/` | leaflet.fullscreen | 3.0.0 | MIT | npm `leaflet.fullscreen@3.0.0` |
| `measure/` | leaflet-measure | 2.1.7 | MIT | GitHub `ljagis/leaflet-measure@2.1.7` (dist) |
| `mouseposition/` | Leaflet.MousePosition | master | MIT | GitHub `ardhi/Leaflet.MousePosition` (src) |

These are the versions folium 1.0 references by default, so the map behaves the same as with the CDN copies.
Downloaded 4 Dec 2026.
