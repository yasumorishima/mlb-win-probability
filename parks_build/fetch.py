"""Raw material for the ballparks (about 150 MB, not in the repository): python fetch.py, in an empty working folder.

fence.json    fence height and distance of every degree, from the table in Baseball Savant's game page (41 ballparks)
dl/gf.js      that page's script; drawings.js and outline.js take the drawings of the fields out of it
dl/paths.csv  outlines of the 30 fields before some fences moved (GeomMLBStadiums, for the older seasons)
dl/dim*.html  Savant's five distances of every season; venues.json: MLB Stats API; osm/: OpenStreetMap around each ballpark"""
import collections, csv, io, json, math, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

IDS = [1, 2, 3, 4, 5, 7, 10, 12, 14, 15, 17, 19, 22, 31, 32, 680, 2392, 2394, 2395, 2397, 2523, 2529, 2535, 2602, 2680, 2681, 2735, 2889,
       3289, 3309, 3312, 3313, 3949, 4169, 4705, 5150, 5325, 5340, 5355, 5381, 5445, 6130]
GAMEFEED = "https://builds.mlbstatic.com/baseballsavant.mlb.com/v1/sections/gamefeed/builds/67ea42029e0a12088c72b06d2bbccac5c5b6df2b/scripts/build/gamefeed-all.js"
PATHS = "https://raw.githubusercontent.com/bdilday/GeomMLBStadiums/master/inst/extdata/mlb_stadia_paths.csv"
# the MLB Stats API has no place, or a wrong one, for these
PLACE = {5381: (51.53868, -0.01661), 6130: (36.51569, -82.25700), 5340: (19.40370, -99.08520), 5325: (32.74733, -97.08415)}


def get(url, timeout=120):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ballpark-shapes/1.0"}), timeout=timeout).read()


def around(i, venue):
    name = f"osm/{i}.json"
    if os.path.exists(name):
        return
    at = venue["location"].get("defaultCoordinates") or {}
    la, lo = PLACE.get(i) or (at["latitude"], at["longitude"])
    for m in (650, 450, 320):                                   # half a side in metres; smaller when the area holds too much
        a = m / 111320
        b = a / math.cos(math.radians(la))
        try:
            d = json.loads(get(f"https://api.openstreetmap.org/api/0.6/map.json?bbox={lo-b:.5f},{la-a:.5f},{lo+b:.5f},{la+a:.5f}"))
        except Exception as e:
            print(i, m, e)
            time.sleep(1)
            continue
        d["c"] = [la, lo, m]
        json.dump(d, open(name, "w"))
        return
    raise SystemExit(f"no map for {i}")


def main():
    for d in ("dl", "osm", "svg", "parks"):
        os.makedirs(d, exist_ok=True)
    open("dl/gf.js", "wb").write(get(GAMEFEED))
    open("dl/paths.csv", "wb").write(get(PATHS))
    for y in range(2022, 2027):
        open(f"dl/dim{y}.html", "wb").write(get(f"https://baseballsavant.mlb.com/leaderboard/statcast-park-factors?type=dimensions&year={y}"))
    s = open("dl/gf.js", encoding="utf-8").read()
    i = s.find("venue_id,venue_name_short,park,angle,fence_height")
    fence = collections.defaultdict(list)
    for r in csv.DictReader(io.StringIO(s[i:s.find("`", i)])):
        fence[str((int(r["venue_id"]), r["venue_name_short"], r["park"]))].append((int(r["angle"]), float(r["fence_height"]), float(r["fence_distance"])))
    json.dump(fence, open("fence.json", "w"))
    venues = {}
    for k in range(0, len(IDS), 20):
        q = ",".join(map(str, IDS[k:k + 20]))
        for v in json.loads(get(f"https://statsapi.mlb.com/api/v1/venues?venueIds={q}&hydrate=fieldInfo,location"))["venues"]:
            venues[v["id"]] = v
    json.dump(venues, open("venues.json", "w"))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda i: around(i, venues[i]), IDS))
    print(len(fence), "fences,", len(venues), "venues,", len(os.listdir("osm")), "maps")


if __name__ == "__main__":
    main()
