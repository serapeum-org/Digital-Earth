# Example data sources

Third-party data bundled here for the documentation notebooks. Unless its section says otherwise, a file was
downloaded with [earthlens](https://github.com/serapeum-org/earthlens), which names the source, the licence and
the citation each provider requires.

## `germany_adm1.geojson` — Germany's 16 federal states

`earthlens` backend `admin`, dataset `geoboundaries:adm1`, country `DEU`. Simplified to a 0.005-degree
tolerance to keep the file small; shape fidelity is far finer than any national-scale figure needs.

- Source: **geoBoundaries (gbOpen)**, <https://www.geoboundaries.org/>
- Licence: **CC-BY-4.0**
- Citation: Runfola, D. et al. (2020) *geoBoundaries: A global database of political administrative
  boundaries.* PLoS ONE 15(4): e0231866.

## `germany_pop_2010_1km.tif`, `germany_pop_2020_1km.tif` — population grids

`earthlens` backend `worldpop`, product `pop`, `aoi="DEU"`, 1 km resolution, unconstrained and
UN-unadjusted. People per grid cell.

- Source: **WorldPop**, <https://www.worldpop.org/>
- Licence: **CC-BY-4.0**
- Citation: WorldPop (www.worldpop.org), School of Geography and Environmental Science, University of
  Southampton. DOI 10.5258/SOTON/WP00645.

## `heidelberg_roads.geojson` — road centrelines

`earthlens` backend `osm`, named query `live:roads`, bbox 49.39-49.43 N, 8.65-8.72 E. Filtered to the
road hierarchy (`motorway` through `living_street`, dropping footways, paths and steps) and to the
columns the notebooks teach from; `lanes` and `maxspeed` coerced to numbers.

- Source: **OpenStreetMap contributors**, via the Overpass API
- Licence: **ODbL 1.0** — <https://www.openstreetmap.org/copyright>. Every figure drawn from these
  roads carries a “© OpenStreetMap contributors” credit, and any redistributed map must keep it.

## `heidelberg_birds_2023.geojson` — bird occurrence records

`earthlens` backend `gbif`, taxon `birds`, 2023, bbox 49.30-49.52 N, 8.55-8.85 E, capped at 3,000
records. Each record is one dated observation; `uncertainty_m` is the recorded coordinate uncertainty.

- Source: **GBIF** (Global Biodiversity Information Facility), <https://www.gbif.org/>
- Licence: per-record upstream. This extract was filtered to openly-licensed records
  (CC0 / CC-BY / CC-BY-NC) at download time; the per-record `license` field is not
  carried in the committed file, so re-download from GBIF if you need it.
- Citation: GBIF.org (2023) *GBIF Occurrence Download*. Cite GBIF and the contributing datasets
  when redistributing.

## `global/ncep_tavg_01..12.tif` — monthly mean air temperature

NCEP/NCAR Reanalysis 1 surface-air-temperature long-term monthly means (1991-2020 climatology, read from the file's own
climatology_bounds), read
from NOAA PSL as a single 0.6 MB NetCDF and written as twelve GeoTIFFs (0.48 MB in total) so notebooks
11, 12 and 14 read them from the checkout instead of fetching anything. Native resolution is 2.5
degrees (73 x 144); the committed grids are aligned onto a clean -180..180 / -90..90 global grid
(72 x 144), which both settles the 0-360 longitude frame the source uses and clips the source's
out-of-range +/-91.25 latitude rows. Values are degrees Celsius, nodata -9999, and coverage is global
— ocean as well as land.

- Source: **NOAA PSL, NCEP/NCAR Reanalysis 1**,
  <https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.derived.surface.html>
- Licence: US Government work, public domain.
- Citation: Kalnay, E. et al. (1996) *The NCEP/NCAR 40-Year Reanalysis Project.* Bulletin of the
  American Meteorological Society 77(3): 437-471.

## `global/etopo_relief.tif` — global relief

ETOPO180 altitude, read from NOAA's ERDDAP griddap service as an ESRI-ASCII grid at stride 10, then
resampled to 0.5 degrees and written as GeoTIFF (12.2 MB of ASCII becomes 0.58 MB). Covers both ocean
bathymetry and land elevation, so notebook 11 drapes it whole and also derives a land-only
elevation grid from it by masking everything at or below sea level.

- Source: **NOAA NGDC ETOPO1 / ETOPO180**, via <https://coastwatch.pfeg.noaa.gov/erddap/>
- Licence: US Government work, public domain.
- Citation: Amante, C. and Eakins, B.W. (2009) *ETOPO1 1 Arc-Minute Global Relief Model.* NOAA
  Technical Memorandum NESDIS NGDC-24.

## `tohoku_earthquakes_2011.geojson` — the 2011 Tohoku earthquakes

Downloaded from the USGS event service: magnitude 5.2 and up, 1 March to 14 April 2011, 34-42 N, 138-146 E. The columns
are the time (UTC), the magnitude, the depth in kilometres and the place.

- Source: **USGS Earthquake Catalog**, <https://earthquake.usgs.gov/fdsnws/event/1/>
- Licence: US Government work, public domain.

## `nijmegen_geology.tif` — soil classes under Nijmegen

A 6 by 6 km part of the GeoTOP voxel model, read from the DINOloket OPeNDAP service: the most likely lithology class,
100 m cells, EPSG:28992. Each band is one metre of height, starting at 50 m below NAP; every second half-metre layer of
the model was kept. 0 is made ground, 1 peat, 2 clay, 3 sandy clay, 5 fine, 6 medium and 7 coarse sand, 8 gravel, and
255 is no data.

- Source: **TNO, Geological Survey of the Netherlands, GeoTOP**, <https://www.dinoloket.nl/en>
- Licence: **CC0 1.0**, as listed at <https://data.overheid.nl/dataset/36979-bro-geotop--gtm->

## `north_atlantic_january_{u,v,w,height}.tif` — mean winds in January

Means of 1991-2020 on ten pressure levels (1000, 925, 850, 700, 600, 500, 400, 300, 250 and 200 hPa, one band each),
2.5 degree cells, 105 W-20 E, 15-72.5 N. `u`, `v` and `w` are in m/s, `height` in metres. `w` was worked out from the
vertical velocity in Pa/s and the spacing of the levels.

- Source: **NOAA PSL, NCEP/NCAR Reanalysis 1**,
  <https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.derived.html>
- Licence: US Government work, public domain.
- Citation: Kalnay, E. et al. (1996), as above.

## `atlantic_hurricanes_2024.geojson` — storm positions

The 18 named storms of the 2024 North Atlantic season, 919 positions, cut from `ibtracs.last3years.list.v04r01.csv` as
downloaded from NOAA on 2026-12-24. Times are UTC. `wind_kn` and `pressure_hpa` are the US agency's (`USA_WIND`,
`USA_PRES`), `moving_kn` and `heading` are `STORM_SPEED` and `STORM_DIR`, and `status` is the number in `USA_SSHS` in
words. Positions are rounded to 0.01 degrees. IBTrACS interpolates to every three
hours, so not every position was measured.

- Source: **NOAA NCEI, IBTrACS v04r01**, <https://www.ncei.noaa.gov/products/international-best-track-archive>
- Licence: US Government work, public domain.
- Citation: Knapp, K. R. et al. (2010) *The International Best Track Archive for Climate Stewardship (IBTrACS):
  Unifying tropical cyclone best track data.* Bulletin of the American Meteorological Society 91(3): 363-376.

## `manzese_flood_mesh.nc` — a flood model on an unstructured mesh

Water depth and water level at six moments of a D-Flow FM simulation of Manzese, Dar es Salaam: 1,824 square cells, as
UGRID. Taken from the 2-D part of the MDAL test file `tests/data/ugrid/D-Flow1.1/manzese_1d2d_small_map.nc`, with the
variables renamed. The original states no CRS; its coordinates are UTM zone 37S (EPSG:32737), which is written into
this copy.

- Source: **MDAL**, Lutra Consulting, <https://github.com/lutraconsulting/MDAL>
- Licence: **MIT**, which asks for this notice to stay with the data:

  > Copyright (c) 2018 - 2021 MDAL Authors.
  >
  > Permission is hereby granted, free of charge, to any person obtaining a copy
  > of this software and associated documentation files (the "Software"), to deal
  > in the Software without restriction, including without limitation the rights
  > to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  > copies of the Software, and to permit persons to whom the Software is
  > furnished to do so, subject to the following conditions:
  >
  > The above copyright notice and this permission notice shall be included in all
  > copies or substantial portions of the Software.
  >
  > THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  > IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  > FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  > AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  > LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  > OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  > SOFTWARE.

## `heidelberg_birds_h3.csv` — bird records per grid cell

Counted from `heidelberg_birds_2023.geojson`: the number of records and of species in each H3 cell of resolution 8. The
source, licence and citation are those of that file.

## `heidelberg_worldcover_2021.tif` — land cover around Heidelberg

A part of the ESA WorldCover 2021 v200 map, 8.62-8.74 E, 49.37-49.45 N, in its own cells of about 10 m. The values are
the class codes of the product, and 0 is no data. Cut from the public file `N48E006` with `pyramids`.

- Source: **ESA WorldCover**, <https://esa-worldcover.org/>
- Licence: **CC-BY-4.0**. Every map drawn from it carries “© ESA WorldCover project 2021 / Contains modified Copernicus
  Sentinel data (2021) processed by ESA WorldCover consortium”.
- Citation: Zanaga, D. et al. (2022) *ESA WorldCover 10 m 2021 v200.* DOI 10.5281/zenodo.7254221.

## `hurricane_tracks_2024.geojson` — hurricane tracks

The eleven Atlantic storms of 2024 that reached hurricane strength, one line each, at six-hourly points. `timestamps`
holds hours since 1 June 2024 (UTC) and `wind_kt` the one-minute wind in knots, one number per point.

- Source: **NOAA NCEI, IBTrACS v04r01**,
  <https://www.ncei.noaa.gov/products/international-best-track-archive>
- Licence: US Government work, public domain.
- Citation: Knapp, K.R. et al. (2010) *The International Best Track Archive for Climate Stewardship (IBTrACS).*
  Bulletin of the American Meteorological Society 91: 363-376.

## `devils_tower.laz` — laser scan of Devils Tower

90,000 points picked at random from the USGS survey `WY_FEMA_East_B3_2019`, in a square of about 690 m around the tower,
with points marked as noise left out. Moved from EPSG:3857 to EPSG:32613.

- Source: **USGS 3D Elevation Program**, <https://registry.opendata.aws/usgs-lidar/>
- Licence: US Government work, public domain.

## `wind_turbine.glb` — an animated model

Made for these notebooks: a turbine with a hub height of 91 m whose rotor turns once in four seconds.

## Pre-existing fixtures

`acc4000.tif`, `LisbonElevation.tif`, `DEM5km_Rhine_burned_acc.tif`, `points.csv`, `rhine_*.geojson`,
`MetricsHM_Q_Obs.geojson` and `global/ersstv5.nc` predate this file and are used by the other notebooks.

## `europe_wind_april_2010.tif` — the wind over Europe during the Eyjafjallajökull eruption

NCEP/NCAR Reanalysis 1 wind at 500 hPa (about 5.5 km up), every six hours from 14 April 2010 00:00 to 19 April 2010
00:00 UTC, cut from the yearly `uwnd.2010.nc` and `vwnd.2010.nc` of NOAA PSL to 50° W to 50° E and 30° N to 80° N.
Bands 1 to 21 are the eastward wind and bands 22 to 42 the northward wind, in metres per second, on the 2.5-degree grid
of the source.

- Source: **NOAA PSL, NCEP/NCAR Reanalysis 1**, <https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html>
- Licence: public domain (U.S. Government work); NOAA PSL asks to be credited
- Citation: Kalnay, E. et al. (1996) *The NCEP/NCAR 40-Year Reanalysis Project.* Bull. Amer. Meteor. Soc. 77,
  437-471.

## `north_america_temperature.nc` — January and July on a curved grid

North American Regional Reanalysis: long-term monthly mean air temperature 2 m above the ground, 1981 to 2010, from
`air.2m.mon.ltm.nc` of NOAA PSL. January and July only, every second row and column of the source, in degrees Celsius.
`lon2d` and `lat2d` hold the longitude and the latitude of each cell.

- Source: **NOAA PSL, NCEP North American Regional Reanalysis**, <https://psl.noaa.gov/data/gridded/data.narr.html>
- Licence: public domain (U.S. Government work); NOAA PSL asks to be credited
- Citation: Mesinger, F. et al. (2006) *North American Regional Reanalysis.* Bull. Amer. Meteor. Soc. 87, 343-360.

## `golden_beach_lidar.laz` — a stretch of the shore at Golden Beach, Maryland, scanned from the air

About 220,000 points of 380 by 380 metres at the Patuxent River, with their class, intensity and return number, cut from
the scan `MD_GoldenBeach_2012` of the 3D Elevation Program. The points marked as noise are left out. The coordinates are
in EPSG:3857 and the heights in metres.

- Source: **U.S. Geological Survey, 3D Elevation Program**, <https://registry.opendata.aws/usgs-lidar/>
- Licence: US Government work, public domain; the USGS asks to be credited

## `healdsburg_plaza_lidar.laz` — the square of Healdsburg, California, scanned from the air in colour

About 100,000 points around Healdsburg Plaza, with their class, intensity, return number and colour, cut from the scan
`USGS_LPC_CA_Sonoma_A2_2013_LAS_2017` of the 3D Elevation Program and thinned. The points marked as noise are left out.
The coordinates are in EPSG:3857. The heights are in feet in the source; here they are in metres above the square, whose
ground is zero.

- Source: **U.S. Geological Survey, 3D Elevation Program**, <https://registry.opendata.aws/usgs-lidar/>
- Licence: US Government work, public domain; the USGS asks to be credited

## `sea_surface_temperature.zarr` — the temperature of the sea in each month of 2021

NOAA Extended Reconstructed Sea Surface Temperature, version 5: monthly means of 2021 on a grid of 2 degrees, in degrees
Celsius, rounded to a hundredth. A Zarr store in version 2 of the format, with a chunk for each month.

- Source: **NOAA PSL, ERSST v5**, <https://psl.noaa.gov/data/gridded/data.noaa.ersst.v5.html>
- Licence: public domain (U.S. Government work); NOAA PSL asks to be credited
- Citation: Huang, B. et al. (2017) *Extended Reconstructed Sea Surface Temperature, Version 5.* Journal of Climate 30,
  8179-8205.
