# Web

The local dashboard is served by `modules.visualization.app` and reads local
artifacts for display. In week mode, its refresh buttons fetch the previous or
current calendar week from InfluxDB and regenerate the associated analyses. The
current-week refresh stops at today; refresh requests are restricted to loopback
clients. Its day view switches between the full-day chart and a 02:00–09:00
comparison of all room-temperature curves, with a separate interpretation.

Run `./scripts/dashboard.sh` from the project root and open `http://127.0.0.1:8000`.