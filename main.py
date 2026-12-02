from dotenv import load_dotenv
load_dotenv()
from langchain_core import __version__ as core_version
from langchain import __version__ as lg_version
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from importlib.metadata import version

print(f"langchain-core version: {core_version}")
print(f"langchain version: {lg_version}")
print(f"ChatOpenAI version: {version('langchain-openai')}")
print(f"ChatAnthropic version: {version('langchain-anthropic')}")

def main():
    print("Hello from rag-system!")

    # Open AI setup check
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    response = llm.invoke("Say 'setup complete' in a single line.")
    print(f"Response from ChatOpenAI: {response}")

    # Anthropic setup check
    llm = ChatAnthropic(model="claude-sonnet-5-5")
    response = llm.invoke("Say 'setup complete' in a single line.")
    print(f"Response from ChatAnthropic: {response.content}")


if __name__ == "__main__":
    main()
