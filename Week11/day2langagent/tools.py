import requests
from langchain_core.tools import tool


@tool
def get_weather(city: str) -> str:
    """Get current weather for a city."""

    try:

        response = requests.get(
            f"https://wttr.in/{city}?format=3",
            timeout=10
        )

        response.raise_for_status()

        return response.text.strip()

    except requests.RequestException:

        return (
            "Weather service is "
            "currently unavailable."
        )


@tool
def calculate(expression: str) -> str:
    """Calculate a simple mathematical expression."""

    try:

        allowed = set(
            "0123456789+-*/(). "
        )

        if not all(
            character in allowed
            for character in expression
        ):

            return "Invalid expression."

        result = eval(
            expression,
            {"__builtins__": {}},
            {}
        )

        return str(result)

    except Exception:

        return "Could not calculate expression."