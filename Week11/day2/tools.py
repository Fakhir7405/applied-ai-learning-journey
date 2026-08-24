import requests
import time

from db import search_database


# =========================================================
# WEATHER
# =========================================================

def get_weather(city):

    url = (
        f"https://wttr.in/"
        f"{city}?format=3"
    )

    for attempt in range(3):

        try:

            response = requests.get(
                url,
                timeout=10
            )

            response.raise_for_status()

            return response.text.strip()

        except requests.RequestException as error:

            print(
                f"Weather attempt "
                f"{attempt + 1} failed."
            )

            if attempt < 2:

                time.sleep(2)

            else:

                return (
                    "Weather service is "
                    "currently unavailable."
                )


# =========================================================
# WEB SEARCH
# =========================================================

def search_web(query):

    url = (
        "https://www.google.com/"
        "search?q="
        + requests.utils.quote(query)
    )

    try:

        response = requests.get(
            url,
            headers={
                "User-Agent":
                "Mozilla/5.0"
            },
            timeout=10
        )

        response.raise_for_status()

        return (
            f"Search request completed "
            f"for: {query}"
        )

    except requests.RequestException:

        return (
            "Web search service "
            "is unavailable."
        )


# =========================================================
# DATABASE SEARCH
# =========================================================

def database_search(query):

    try:

        return search_database(
            query
        )

    except Exception as error:

        return (
            "Database search failed: "
            f"{error}"
        )


# =========================================================
# TOOL REGISTRY
# =========================================================

AVAILABLE_TOOLS = {

    "get_weather":
        get_weather,

    "search_web":
        search_web,

    "database_search":
        database_search,

}