from mcp.server.mcpserver import MCPServer


mcp = MCPServer("University Assistant")


@mcp.tool()
def get_student_courses() -> list:
    """Return the student's courses and attendance percentages."""

    return [
        {
            "course": "Artificial Intelligence",
            "attendance": 82
        },
        {
            "course": "Database Systems",
            "attendance": 71
        },
        {
            "course": "Operating Systems",
            "attendance": 78
        },
        {
            "course": "Computer Networks",
            "attendance": 68
        }
    ]


@mcp.tool()
def get_student_profile() -> dict:
    """Return basic student information."""

    return {
        "name": "Muhammad Fakhir",
        "program": "BS Computer Science",
        "semester": 5
    }


if __name__ == "__main__":
    mcp.run()