from dotenv import load_dotenv

load_dotenv()

from langchain_classic import hub
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents.react.agent import create_react_agent

# from langchain_core.output_parsers.pydantic import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

from prompt import REACT_PROMPT_WITH_FORMAT_INSTRUCTION
from schemas import AgentResponse

tools = [TavilySearch()]
llm = ChatOpenAI(model="gpt-4o-mini")
# llm = ChatOllama(model="llama3.1:8b")
structured_llm = llm.with_structured_output(AgentResponse)
react_prompt = hub.pull("hwchase17/react")
# outout_parser = PydanticOutputParser(pydantic_object=AgentResponse)
react_prompt_with_format_instruction = PromptTemplate(
    template=REACT_PROMPT_WITH_FORMAT_INSTRUCTION,
    input_variables=["input", "agent_scratchpad", "tool_names"]
).partial(format_instructions="")


agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=react_prompt_with_format_instruction
)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)
extract_output = RunnableLambda(lambda x: x["output"])
# parse_output = RunnableLambda(lambda x: outout_parser.parse(x))
# chain = agent_executor | extract_output | parse_output
chain = agent_executor | extract_output | structured_llm

def main():
    print("Hello from langchain-demo!")
    result = chain.invoke(
        input={
            "input": "search for 3 job postings for an ai engineer using langchain in the bay area onLinkedIn and list their details"
        }
    )
    print(result)


if __name__ == "__main__":
    main()
