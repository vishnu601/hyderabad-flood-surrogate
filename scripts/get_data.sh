#!/bin/bash
# Downloads the open map and rain data for the Hyderabad flood model.
# Run from the project folder:  bash scripts/get_data.sh
# Total download: about 250 MB.
# Safe to run again: files that are already good are skipped.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/data/hyderabad/raw}"
OLD="$HOME/Projects/hyderabad-flood/raw"   # where the first version of this script saved
PAUSE="${PAUSE:-16}"
mkdir -p "$OUT" || exit 1
cd "$OUT" || exit 1
UA="hyderabad-flood-student-project/1.0"
FAILED=""

good() { # file kind min_bytes
  [ -f "$1" ] || return 1
  [ "$(wc -c < "$1" | tr -d ' ')" -ge "$3" ] || return 1
  case "$2" in
    tif)  case "$(head -c 4 "$1" | od -An -tx1 | tr -d ' \n')" in 49492a00|49492b00|4d4d002a|4d4d002b) return 0;; esac; return 1;;
    osm)  grep -q '"elements"' "$1" && grep -q '"type": *"way"' "$1" && ! grep -q '"remark": *"runtime' "$1";;
    places) grep -q '"elements"' "$1" && grep -q '"type": *"\(node\|relation\)"' "$1" && ! grep -q '"remark": *"runtime' "$1";;
    rain) grep -q '"precipitation"' "$1" && ! grep -q '"error"' "$1";;
  esac
}

get() { # name file kind min_bytes curl-args...
  local name="$1" file="$2" kind="$3" min="$4"; shift 4
  if ! good "$file" "$kind" "$min" && good "$OLD/$file" "$kind" "$min"; then cp "$OLD/$file" "$file"; fi
  if good "$file" "$kind" "$min"; then echo "  have  $name"; return 0; fi
  echo "  get   $name"
  if curl -fL --retry 3 --retry-delay 5 --connect-timeout 20 --max-time 1800 -A "$UA" -# -o "$file.part" "$@" \
     && good "$file.part" "$kind" "$min"; then mv "$file.part" "$file"; return 0; fi
  rm -f "$file.part"; return 1
}

echo; echo "Saving to $OUT"; echo
echo "1/6 Elevation (Copernicus 30 m, 40 MB)"
T=Copernicus_DSM_COG_10_N17_00_E078_00_DEM
get "elevation" dem.tif tif 5000000 "https://copernicus-dem-30m.s3.amazonaws.com/$T/$T.tif" || FAILED="$FAILED elevation"

echo "2/6 Land cover (ESA WorldCover 10 m, 116 MB)"
get "land cover" landcover.tif tif 5000000 "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N15E078_Map.tif" || FAILED="$FAILED landcover"

echo "3/6 Where water has been seen, 1984-2021 (JRC, 49 MB)"
get "surface water" water.tif tif 5000000 "https://storage.googleapis.com/global-surface-water/downloads2021/occurrence/occurrence_70E_20Nv1_4_2021.tif" || FAILED="$FAILED water"

echo "4/6 Soil (SoilGrids 250 m, under 2 MB)"
# SoilGrids uses Homolosine metres (EPSG:152160). These limits are lon 78.10-78.80, lat 17.10-17.75.
C="http://www.opengis.net/def/crs/EPSG/0/152160"
for V in clay sand; do for D in 0-5cm 15-30cm; do
  get "soil $V $D" "soil_${V}_$D.tif" tif 20000 "https://maps.isric.org/mapserv?map=/map/$V.map&SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage&COVERAGEID=${V}_${D}_mean&FORMAT=GEOTIFF_INT16&SUBSET=X(8439000,8532000)&SUBSET=Y(1903000,1976000)&SUBSETTINGCRS=$C&OUTPUTCRS=$C" || FAILED="$FAILED soil_${V}_$D"
done; done

echo "5/6 Rivers, nalas, lakes, main roads, bridges, wards (OpenStreetMap)"
BB="17.10,78.10,17.75,78.80"
Q="[out:json][timeout:170][bbox:$BB];(way[waterway];way[natural=water];relation[natural=water];way[landuse=reservoir];way[highway~\"^(motorway|trunk|primary)$\"];way[bridge][highway];way[tunnel][highway];);out geom;"
OK=0
for H in https://overpass-api.de https://overpass.kumi.systems; do
  if get "OpenStreetMap" osm.json osm 100000 --data-urlencode "data=$Q" "$H/api/interpreter"; then OK=1; break; fi
done
[ $OK = 1 ] || FAILED="$FAILED openstreetmap"
Q2="[out:json][timeout:170][bbox:$BB];(node[place~\"suburb|neighbourhood|quarter\"];relation[boundary=administrative][admin_level~\"^(8|9|10)$\"];);out geom;"
OK=0
for H in https://overpass-api.de https://overpass.kumi.systems; do
  if get "wards and place names" places.json places 5000 --data-urlencode "data=$Q2" "$H/api/interpreter"; then OK=1; break; fi
done
[ $OK = 1 ] || FAILED="$FAILED places"

echo "6/6 Hourly rain, 2016 to 2026 (about 3 minutes, it pauses between years)"
LAT="17.30,17.30,17.42,17.55,17.55"; LON="78.30,78.60,78.45,78.30,78.60"
for Y in 2016 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026; do
  END="$Y-12-31"; [ $Y = 2026 ] && END="2026-12-01"
  F="rain_$Y.json"
  if good "$F" rain 50000; then echo "  have  rain $Y"; continue; fi
  get "rain $Y" "$F" rain 50000 "https://archive-api.open-meteo.com/v1/archive?latitude=$LAT&longitude=$LON&start_date=$Y-01-01&end_date=$END&hourly=precipitation&timezone=Asia%2FKolkata" || FAILED="$FAILED rain_$Y"
  sleep "$PAUSE"
done

echo; ls -lh; echo
if [ -z "$FAILED" ]; then echo "ALL DONE. Total: $(du -sh . | cut -f1)"
else echo "NOT COMPLETE. Missing:$FAILED"; echo "Run the same command again. If it still fails, paste this screen to Claude Code."; exit 1; fi
