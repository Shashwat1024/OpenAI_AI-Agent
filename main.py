from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool, save_tool

load_dotenv()

# Specify all of the feilds that are needed as an output from your LLM Call
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

# Import Model
llm = ChatOpenAI(model = "gpt-4o-mini")

# To Generate Basic Responses.
#response = llm.invoke("What is the meaning of SQL?")
#print(response)

# To parse data from LLM.
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

# PROMPT
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a research assistant that will help generate a research paper.
            Answer the user query and use neccessary tools. 
            Wrap the output in this format and provide no other text\n{format_instructions}
            """,
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())#Converting the model to string and giving it to the LLM as a prompt.

# AGENT
tools = [search_tool, wiki_tool, save_tool]
agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools
)

# AGENT_EXECUTOR
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
query = input("What can i help you research about? ")
raw_response = agent_executor.invoke({"query": query})

# PARSING THE OUTPUT
try:
    structured_response = parser.parse(raw_response.get("output"))
    print(structured_response)
except Exception as e:
    print("Error parsing response", e, "Raw Response - ", raw_response)