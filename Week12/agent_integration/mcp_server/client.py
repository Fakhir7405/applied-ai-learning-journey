import asyncio

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


server_params = StdioServerParameters(
    command="python",
    args=["mcp_server/server.py"],
)


async def call_mcp_tool(tool_name, arguments=None):

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            result = await session.call_tool(
                tool_name,
                arguments or {}
            )

            return result


async def get_available_tools():

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            result = await session.list_tools()

            return result.tools


if __name__ == "__main__":

    async def test():

        tools = await get_available_tools()

        print("\n=== MCP TOOLS ===")

        for tool in tools:
            print(f"\n{tool.name}")
            print(tool.description)

    asyncio.run(test())