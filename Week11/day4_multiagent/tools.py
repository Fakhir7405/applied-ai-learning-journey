import requests


def web_search(query):
    """
    Simple research tool.
    """

    try:

        response = requests.get(
            "https://www.google.com/search",
            params={
                "q": query
            },
            headers={
                "User-Agent": "Mozilla/5.0"
            },
            timeout=10
        )

        response.raise_for_status()

        return (
            f"Research request completed "
            f"for: {query}"
        )

    except requests.RequestException:

        return (
            "Research service is "
            "currently unavailable."
        )


RESEARCHER_TOOLS = {
    "web_search": web_search
}