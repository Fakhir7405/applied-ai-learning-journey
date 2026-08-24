
import asyncio

from mcp_server.client import call_mcp_tool


class StudentAgent:

    def get_courses(self):

        result = asyncio.run(
            call_mcp_tool("get_student_courses")
        )

        return str(result.content)

    def get_profile(self):

        result = asyncio.run(
            call_mcp_tool("get_student_profile")
        )

        return str(result.content)

    def answer(self, query):

        query_lower = query.lower()

        if any(
            word in query_lower
            for word in [
                "course",
                "attendance",
                "enrolled",
                "subject"
            ]
        ):

            return self.get_courses()

        if any(
            word in query_lower
            for word in [
                "profile",
                "name",
                "semester",
                "program"
            ]
        ):

            return self.get_profile()

        return "No student information requested."