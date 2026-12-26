"""Hourly temperature and humidity for the 8 divisional cities from Open-Meteo's archive (ERA5-based), averaged with 2022 census
division populations as weights. These are observed conditions, not forecasts. Usage: python src/get_weather.py"""

import csv, json, pathlib, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

R = pathlib.Path(__file__).resolve().parent.parent
START, END = "2015-04-01", "2026-10-07"
CITY = {
    "Dhaka": (23.81, 90.41, 44.2),
    "Chattogram": (22.36, 91.78, 33.2),
    "Rajshahi": (24.37, 88.60, 20.4),
    "Rangpur": (25.74, 89.28, 17.6),
    "Khulna": (22.85, 89.54, 17.4),
    "Mymensingh": (24.75, 90.41, 12.2),
    "Sylhet": (24.90, 91.87, 11.0),
    "Barishal": (22.70, 90.37, 9.1),
}
CACHE = R / "data/raw/weather/cities"
CACHE.mkdir(parents=True, exist_ok=True)


def get(city):
    la, lo, _ = CITY[city]
    f = CACHE / f"{city}.json"
    if f.exists():
        return city, json.loads(f.read_text())
    u = f"https://archive-api.open-meteo.com/v1/archive?latitude={la}&longitude={lo}&start_date={START}&end_date={END}&hourly=temperature_2m,relative_humidity_2m&timezone=Asia%2FDhaka"
    for k in range(12):
        try:
            h = json.load(urllib.request.urlopen(u, timeout=90))["hourly"]
            f.write_text(json.dumps(h))
            print(city, len(h["time"]), flush=True)
            return city, h
        except urllib.error.HTTPError as e:
            print(city, "HTTP", e.code, "waiting", flush=True)
            time.sleep(65 if e.code == 429 else 10)
        except Exception as e:
            print(city, type(e).__name__, flush=True)
            time.sleep(10)
    raise SystemExit(f"{city}: gave up")


with ThreadPoolExecutor(2) as ex:
    got = dict(ex.map(get, CITY))
times = got["Dhaka"]["time"]
assert all(g["time"] == times for g in got.values())


def mean(var, i):
    v = [(got[c][var][i], CITY[c][2]) for c in CITY if got[c][var][i] is not None]
    return round(sum(a * w for a, w in v) / sum(w for _, w in v), 2) if v else ""


(R / "data/raw/weather").mkdir(parents=True, exist_ok=True)
with open(R / "data/raw/weather/weather_hourly.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["datetime", "temp_c", "humidity"])
    for i, t in enumerate(times):
        w.writerow([t.replace("T", " ") + ":00", mean("temperature_2m", i), mean("relative_humidity_2m", i)])
print("rows", len(times))
