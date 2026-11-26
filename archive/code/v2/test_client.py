import asyncio
import sys

from mcp import Client, StdioServerParameters


async def main():
    # 1. start server.py and connect to it
    server = StdioServerParameters(command=sys.executable, args=["server.py"])
    async with Client(server) as client:

        # 2. ask the server: which tools do you have?
        tools = await client.list_tools()
        for t in tools.tools:
            print("tool:", t.name, "-", t.description)

        # 3. call the tool, like the AI would
        # result = await client.call_tool("get_problem", {"problem_id": "sample-001", "lang": "hy"})
        # print(result.content[0].text)
        # result = await client.call_tool("search_problems", {"topic": "mechanics"})
        # print(result.content[0].text)
        # result = await client.call_tool("search_problems", {"level": "republican", "difficulty": 2})
        # print(result.content[0].text)
        # result = await client.call_tool("get_hint", {"problem_id": "sample-001", "level": 1})
        # print(result.content[0].text)
        # result = await client.call_tool("get_hint", {"problem_id": "sample-001", "level": 9})
        # print(result.content[0].text)
        # result = await client.call_tool("get_solution", {"problem_id": "sample-001"})
        # print(result.content[0].text)
        # for value, unit in [(19.8, "m/s"), (71.3, "km/h"), (20, "kg")]:
        #     result = await client.call_tool("check_answer",
        #                                     {"problem_id": "sample-001", "value": value, "unit": unit})
        #     print(value, unit, "->", result.content[0].text)

        result = await client.call_tool("sympy_solve",
            {"equations": ["m*g*h = m*v^2/2"], "unknowns": ["v"]})
        print(result.content[0].text)

        result = await client.call_tool("sympy_solve",
            {"equations": ["__import__('os')"], "unknowns": ["x"]})
        print(result.content[0].text)
        result = await client.call_tool("evaluate",
            {"expression": "sqrt(2*g*h)", "values": {"g": 9.8, "h": 20}})
        print(result.content[0].text)

        result = await client.call_tool("evaluate",
            {"expression": "sqrt(2*g*h)", "values": {"g": 9.8}})
        print(result.content[0].text)
        
        result = await client.call_tool("convert_units",
            {"value": 15, "from_unit": "cm", "to_unit": "m"})
        print(result.content[0].text)

        result = await client.call_tool("convert_units",
            {"value": 15, "from_unit": "cm", "to_unit": "kg"})
        print(result.content[0].text)
asyncio.run(main())