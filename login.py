import streamlit_authenticator as Staut
import yaml
from yaml import SafeLoader
import streamlit as st

def hash_config(config_path="config.yaml"):
    with open(config_path) as file:
        config = yaml.load(file, Loader=SafeLoader)

    usernames = config.get("credentials", {}).get("usernames", {})

    need_hashing = any(
        not str(user_data.get("password", "")).startswith("$2")
        for user_data in usernames.values()
    )

    if need_hashing:
        Staut.Hasher.hash_passwords(config["credentials"])

        with open(config_path, "w") as file:
            yaml.dump(config, file, default_flow_style=False)

    return config


def setup_auth():

    config = hash_config("config.yaml")

    authenticator = Staut.Authenticate(
        config["credentials"],
        config["cookie"]["name"],
        config["cookie"]["key"],
        config["cookie"]["expiry_days"],
        auto_hash=False
    )

    custom_fields = {
        "Form name": "Account Sign In",
        "Username": "User ID",
        "Password": "Password",
        "Login": "Sign In"
    }

    authenticator.login(
        location="sidebar",
        fields=custom_fields
    )

    return authenticator