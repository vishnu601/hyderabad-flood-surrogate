#!/usr/bin/env bash
# Extra OSM place points for matching rain-gauge mandal names (same source as places.json: OpenStreetMap via Overpass).
# Towns, villages, hamlets, suburbs and mandal (admin_level 6/7) boundary centres around Hyderabad.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=data/hyderabad/raw/places_extra.json
Q='[out:json][timeout:180];(node["place"~"^(town|village|hamlet|suburb|city|neighbourhood|locality)$"](16.95,77.95,17.90,78.95);relation["boundary"="administrative"]["admin_level"~"^(5|6|7)$"](16.95,77.95,17.90,78.95););out center tags;'
for H in https://overpass-api.de https://overpass.kumi.systems; do
  if curl -sf -A "hyderabad-flood-student-project/1.0" --max-time 240 -o "$OUT.part" --data-urlencode "data=$Q" "$H/api/interpreter" && grep -q '"elements"' "$OUT.part"; then
    mv "$OUT.part" "$OUT"; echo "OK $(wc -c < "$OUT") bytes from $H"; exit 0; fi
  sleep 20
done
echo "FAILED"; exit 1
