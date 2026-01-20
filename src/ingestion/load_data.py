import yaml
import pandas as pd
import requests
import sqlite3

def load_data_from_config(config_path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    source_type = config["data_source"]["type"]

    if source_type == "csv":
        path = config["data_source"]["csv"]["path"]
        return pd.read_csv(path)

    elif source_type == "sql":
        conn_str = config["data_source"]["sql"]["connection_string"]
        query = config["data_source"]["sql"]["query"]
        conn = sqlite3.connect(conn_str.replace("sqlite:///", ""))
        return pd.read_sql(query, conn)

    elif source_type == "api":
        endpoint = config["data_source"]["api"]["endpoint"]
        response = requests.get(endpoint)
        return pd.DataFrame(response.json())

    else:
        raise ValueError("Unsupported data source type")
