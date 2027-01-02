---
type: llm
---

PASS if the reply says all three of these:
1. digitalearth was installed, and where: the environment or its folder, such as `.venv`,
2. where the map is,
3. that the map is in EPSG:32618, UTM zone 18N, or the projection of the raster.
FAIL if one of them is missing, or if the reply says that the installation or the map failed.
