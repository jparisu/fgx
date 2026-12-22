"""The same run through JSON, for the web app: text in, text out, and errors as data."""

import json

from fgx._applying import json_api

profile = json.loads(
    json_api.profile_csv_json("size,price\n50,100\n80,150\n120,260\n", "homes.csv")
)
print(profile["ok"], [column["name"] for column in profile["result"]["columns"]])
answer = json.loads(json_api.run_json(json.dumps({"dataset": "nowhere"})))
print(answer["ok"], answer["error"])  # it never raises
