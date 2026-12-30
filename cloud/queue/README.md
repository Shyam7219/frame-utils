Autopilot queue (see cloud/autopilot.py). One launch job per file: <name>.sh + <name>.gate.json (9-role gate dict).
Headers in .sh: "# ACC: n", "# SLOTS: 1|2", "# WATCH: KUSERn/slug". Launched oldest-first when slots idle >= 60 min.
