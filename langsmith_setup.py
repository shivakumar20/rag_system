"""
LangSmith Setup and Observability
Production monitoring for LangChain/LangGraph
"""

# =====================================================================
# WHAT IS LANGSMITH?
# =====================================================================
# LangSmith is a website that records what your LLM app does, so you can see
# what went in, what came out, how long it took, what it cost and what failed.
#
# Words used in this file:
#   Run      -> one recorded step, such as one LLM call
#   Trace    -> a full request: one main run with smaller runs inside it
#   Project  -> a folder of traces. Its name comes from LANGSMITH_PROJECT
#   Tag      -> a label, such as "production", used to find runs
#   Metadata -> name/value details, such as user_id = "user_123"
#
# Needed in .env:
#   OPENAI_API_KEY, LANGSMITH_API_KEY, and LANGSMITH_PROJECT (optional)
#
# Run it:       uv run langsmith_setup.py
# See results:  smith.langchain.com -> Tracing -> your project
# =====================================================================
#
# os              -> reads and changes environment variables (settings)
# traceable       -> records a function as a run in LangSmith
# RunTree         -> creates runs by hand. Not used in this file
# StrOutputParser -> keeps only the text of the LLM's answer
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langsmith import traceable
from langsmith.run_trees import RunTree
from dotenv import load_dotenv

# Read the keys and settings from the .env file.
load_dotenv()

# Turn tracing ON for this script. This line runs after load_dotenv(), so it
# wins even if .env says LANGSMITH_TRACING=false. Other scripts still follow
# .env. While tracing is on, your prompts and answers are sent to LangSmith,
# so be careful with private data.
os.environ["LANGSMITH_TRACING"] = "true"


# ---------------------------------------------------------------------
# DEMO 1: BASIC TRACING
# ---------------------------------------------------------------------
# @traceable is a "decorator": it adds a feature to the function below it
# without changing the function's code. Here it records every call. "name" is
# the name shown in LangSmith. Without it, the function's name is used.
#
# LangChain steps are recorded automatically inside it. In LangSmith you see:
#   basic_chaining              <- our function
#     RunnableSequence          <- the chain
#       ChatPromptTemplate      <- fills in the prompt
#       ChatOpenAI              <- the LLM call: tokens, cost and time
#       StrOutputParser         <- takes the text out of the answer
@traceable(name="basic_chaining")
def demo_basic_tracing():
    """Basic LangSmith tracing."""

    # NOTE (2026-11): gpt-4o-mini/gpt-4o shut down 2027-01-14 -> gpt-6-luna. reasoning_effort="none" lets it accept temperature + tools.
    # The LLM. temperature=0 makes answers as consistent as possible.
    llm = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none", temperature=0)

    # A prompt with a blank to fill in. {topic} gets its value in invoke() below.
    prompt = ChatPromptTemplate.from_template("Explain {topic} in one sentence.")

    # Join the steps with |. The output of each step goes into the next one:
    # fill in the prompt -> ask the LLM -> keep only the text
    chain = prompt | llm | StrOutputParser()

    print("Basic Tracing Demo:\n")
    print("Running chain with LangSmith tracing enabled...")

    # Run the chain. The LLM call and the recording both happen here.
    # Tracing runs in the background, so it adds very little waiting time.
    result = chain.invoke({"topic": "machine learning"})

    # The function prints the result but does not return it, so the output of
    # basic_chaining shows as empty (None) in LangSmith. The answer is still
    # visible in the steps inside it. Add "return result" to show it at the top.
    print(f"Result: {result}")
    print("\nCheck LangSmith dashboard for trace details.")

# ---------------------------------------------------------------------
# DEMO 2: NAMES AND TAGS
# ---------------------------------------------------------------------
# A real app can have thousands of traces. Names and tags help you find the
# right ones, for example "show only runs tagged production".
# The tags are also passed on to the steps inside this function.
# A tag is only a label: "production" does not change how the code runs.
@traceable(name="named_runs_demo", tags=["production", "summarization"])
def demo_named_runs():
    """Name your runs for easier identification."""

    # Same pattern as Demo 1: prompt -> LLM -> text.
    llm = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none", temperature=0)

    prompt = ChatPromptTemplate.from_template("Summarize: {text}")

    chain = prompt | llm | StrOutputParser()

    print("\nNamed Runs Demo:\n")

    result = chain.invoke(
        {"text": "LangSmith provides observability for LLM applications."}
    )

    print(f"Result: {result}")
    # This only prints a message. The tags were set in @traceable above.
    print("Run tagged with 'production', 'summarization'")

# ---------------------------------------------------------------------
# DEMO 3: USER DETAILS IN A TRACE
# ---------------------------------------------------------------------
# Useful for questions like "what went wrong for user_123?".
#
# IMPORTANT: despite its name, this demo does not add real metadata.
# @traceable records the function's arguments, so user_id and request_type
# appear under INPUTS in LangSmith, not under METADATA.
#
# To add real metadata, pass it when calling the function:
#   demo_trace_with_metadata(
#       user_id="user_123",
#       request_type="greeting",
#       langsmith_extra={"metadata": {"user_id": "user_123"}},
#   )
# langsmith_extra is handled by @traceable, so the function itself does not
# need a parameter for it.
@traceable(name="trace_with_metadata_demo", tags=["metadata", "filtering"])
def demo_trace_with_metadata(user_id: str, request_type: str):
    """Add metadata to traces for filtering."""

    llm = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none", temperature=0)

    # Here the LLM is called directly, without a prompt template or a chain.
    # request_type is not used in the code. It is only recorded as an input.
    result = llm.invoke(f"Hello from user {user_id}")

    # The LLM returns a message object. .content is its text. Because this
    # function returns a value, LangSmith shows it as the output.
    return result.content


# ---------------------------------------------------------------------
# Runs only when you run this file directly. Each call creates one trace, so
# you get 3 new traces every time. The third demo returns its answer but does
# not print it, so you only see that one in LangSmith.
if __name__ == "__main__":
    demo_basic_tracing()
    demo_named_runs()
    demo_trace_with_metadata(user_id="user_123", request_type="greeting")