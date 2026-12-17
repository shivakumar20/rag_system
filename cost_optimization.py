"""
Cost Optimization Patterns
Reducing LLM costs in production
"""

import hashlib
import json
from typing import Optional, Callable
from functools import lru_cache
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable
from dotenv import load_dotenv

load_dotenv()

# === Model Routing ===


class ModelRouter:
    """Route queries to appropriate model based on complexity."""

    def __init__(self):
        # NOTE (2026-11): gpt-4o-mini/gpt-4o shut down 2027-01-14 -> gpt-6-luna. reasoning_effort="none" lets it accept temperature + tools.
        self.cheap_model = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none", temperature=0)
        self.expensive_model = ChatOpenAI(model="gpt-6-sol", reasoning_effort="none", temperature=0)
        self.classifier = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none", temperature=0)

    def classify_complexity(self, query: str) -> str:
        """Classify query complexity."""

        prompt = ChatPromptTemplate.from_template(
            """
Classify this query's complexity as 'simple' or 'complex'.

Simple: Basic facts, short answers, simple calculations
Complex: Analysis, reasoning, creative tasks, multi-step problems

Query: {query}

Respond with only: simple or complex
"""
        )

        response = self.classifier.invoke(prompt.format(query=query))
        return response.content.strip().lower()

    @traceable(name="routed_query")
    def invoke(self, query: str) -> tuple[str, str, float]:
        """
        Route and invoke query.
        Returns: (response, model_used, estimated_cost)
        """
        complexity = self.classify_complexity(query)

        if complexity == "simple":
            model = self.cheap_model
            model_name = "gpt-6-luna"
            cost_per_1k = 0.0001  # Input cost (gpt-6-luna: $0.10 / 1M)
        else:
            model = self.expensive_model
            model_name = "gpt-6-sol"
            cost_per_1k = 0.002  # Input cost (gpt-6-sol: $2.00 / 1M)

        response = model.invoke(query)

        # Estimate cost (rough)
        tokens = len(query.split()) * 1.3  # Rough token estimate
        estimated_cost = (tokens / 1000) * cost_per_1k

        return response.content, model_name, estimated_cost


def demo_model_routing():
    """Demonstrate model routing."""

    router = ModelRouter()

    queries = [
        "What is 2 + 2?",  # Simple
        "Analyze the economic implications of AI on the job market.",  # Complex
        "What color is the sky?",  # Simple
    ]

    print("Model Routing Demo:\n")

    total_cost = 0
    for query in queries:
        result, model, cost = router.invoke(query)
        total_cost += cost
        print(f"Query: {query[:50]}...")
        print(f"  Model: {model}")
        print(f"  Est. Cost: ${cost:.6f}")
        print(f"  Response: {result[:50]}...")

    print(f"\nTotal Estimated Cost: ${total_cost:.6f}")


# === Semantic Caching ===


class SemanticCache:
    """Cache responses with semantic similarity matching."""

    def __init__(self, similarity_threshold: float = 0.9):
        self.cache = {}
        self.threshold = similarity_threshold
        self.embedder = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none", temperature=0)

    def _hash_query(self, query: str) -> str:
        """Create hash of normalized query."""
        normalized = query.lower().strip()
        return hashlib.md5(normalized.encode()).hexdigest()

    def get(self, query: str) -> Optional[str]:
        """Get cached response if similar query exists."""
        query_hash = self._hash_query(query)

        # Exact match
        if query_hash in self.cache:
            return self.cache[query_hash]["response"]

        # Could add embedding-based similarity here
        # For demo, just use exact match

        return None

    def set(self, query: str, response: str):
        """Cache a response."""
        query_hash = self._hash_query(query)
        self.cache[query_hash] = {"query": query, "response": response}

    def stats(self) -> dict:
        return {"cached_queries": len(self.cache)}


class CachedLLM:
    """LLM wrapper with caching."""

    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none", temperature=0)
        self.cache = SemanticCache()
        self.cache_hits = 0
        self.cache_misses = 0

    @traceable(name="cached_invoke")
    def invoke(self, query: str) -> tuple[str, bool]:
        """
        Invoke with caching.
        Returns: (response, from_cache)
        """
        # Check cache
        cached = self.cache.get(query)
        if cached:
            self.cache_hits += 1
            return cached, True

        # Call LLM
        self.cache_misses += 1
        response = self.llm.invoke(query)
        result = response.content

        # Cache result
        self.cache.set(query, result)

        return result, False

    def get_stats(self) -> dict:
        total = self.cache_hits + self.cache_misses
        hit_rate = self.cache_hits / total if total > 0 else 0
        return {
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": f"{hit_rate:.1%}",
        }


def demo_caching():
    """Demonstrate caching."""

    llm = CachedLLM()

    queries = [
        "What is Python?",
        "What is JavaScript?",
        "What is Python?",  # Cache hit
        "What is python?",  # Cache hit (normalized)
        "What is Rust?",
    ]

    print("\nCaching Demo:\n")

    for query in queries:
        result, from_cache = llm.invoke(query)
        source = "CACHE" if from_cache else "LLM"
        print(f"[{source}] {query} -> {result[:30]}...")

    print(f"\nStats: {llm.get_stats()}")


# === Token Budgeting ===


# ---------------------------------------------------------------------
# TokenBudget: the "accountant"
# ---------------------------------------------------------------------
# LLM providers charge per TOKEN. A token is a small piece of text, often a
# word or part of a word. You pay for the tokens you send (input) and for the
# tokens the model writes back (output).
#
# This class never calls an LLM. It only does two jobs:
#   1. LIMIT: is this text small enough to send?   -> check_budget()
#   2. TRACK: how many tokens have we used so far? -> record_usage(), get_stats()
#
# What it does NOT do:
#   - It has no total limit. max_per_request applies to each request on its
#     own, so 1000 small requests would all be allowed.
#   - It does not limit the length of the answer, only of the question.
#   - It does not save anything. The totals are lost when the program ends.
class TokenBudget:
    """Track and limit token usage."""

    def __init__(self, max_tokens_per_request: int = 4000):
        # The most input tokens allowed in ONE request. 4000 is used if the caller
        # does not give a number.
        self.max_per_request = max_tokens_per_request
        # Running totals for all requests. They start at 0 and only go up.
        #   total_input  -> tokens we sent
        #   total_output -> tokens the LLM wrote back
        #   requests     -> number of successful requests
        self.usage = {"total_input": 0, "total_output": 0, "requests": 0}

    def estimate_tokens(self, text: str) -> int:
        """Rough token estimation (actual would use tiktoken)."""
        # How it works, using "What is AI?":
        #   text.split()  -> ["What", "is", "AI?"]   split into words
        #   len(...)      -> 3                       count the words
        #   * 1.3         -> 3.9                     English has roughly 1.3 tokens
        #                                            per word on average
        #   int(...)      -> 3                       drop the decimals
        #
        # This is only a guess. It can be far off for code, long numbers, or
        # languages written without spaces, such as Chinese, where a whole
        # sentence counts as one word. tiktoken is OpenAI's library for exact counts.
        return int(len(text.split()) * 1.3)

    def check_budget(self, text: str) -> tuple[bool, int]:
        """Check if request is within budget."""
        # Returns two values together (a tuple):
        #   1. True if the text fits the limit, otherwise False
        #   2. the estimated number of tokens
        # Example with a limit of 100:  3 tokens -> (True, 3)
        #                             133 tokens -> (False, 133)
        # <= means that exactly 100 is still allowed.
        # It only reports the result. The caller decides what to do about it.
        tokens = self.estimate_tokens(text)
        return tokens <= self.max_per_request, tokens

    def record_usage(self, input_tokens: int, output_tokens: int):
        """Record token usage."""
        # Add this request to the running totals. += means "add to what is there".
        # Call it once, after each successful request.
        self.usage["total_input"] += input_tokens
        self.usage["total_output"] += output_tokens
        self.usage["requests"] += 1

    def get_stats(self) -> dict:
        # Builds a summary:
        #   **self.usage    -> copies in total_input, total_output and requests
        #   total_tokens    -> input + output
        #   avg_per_request -> total tokens divided by the number of requests
        # max(requests, 1) avoids dividing by zero when nothing has been sent yet.
        return {
            **self.usage,
            "total_tokens": self.usage["total_input"] + self.usage["total_output"],
            "avg_per_request": (
                (self.usage["total_input"] + self.usage["total_output"])
                / max(self.usage["requests"], 1)
            ),
        }


# ---------------------------------------------------------------------
# BudgetedLLM: the "gatekeeper"
# ---------------------------------------------------------------------
# Puts an LLM and a TokenBudget together. Use it instead of calling the LLM
# directly, and every request is checked first and counted afterwards.
#
#   query
#     |
#     v
#   check_budget() -- too big --> ValueError (LLM is not called, costs nothing)
#     |
#     | fits
#     v
#   LLM writes the answer   (this is the step that costs money)
#     |
#     v
#   record_usage()          (add the tokens to the totals)
#     |
#     v
#   return the answer
#
# A class that wraps another one to add a feature is called a "wrapper".
# CachedLLM above is also one: it adds caching instead of a limit.
class BudgetedLLM:
    """LLM with token budgeting."""

    def __init__(self, max_tokens: int = 4000):
        # The model that answers. temperature=0 makes answers as consistent as
        # possible.
        self.llm = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none", temperature=0)
        # Each BudgetedLLM has its own TokenBudget, so each has its own totals.
        # Note: max_tokens here is OUR limit on the question. It is not OpenAI's
        # setting for the length of the answer, and it is not sent to OpenAI.
        self.budget = TokenBudget(max_tokens_per_request=max_tokens)

    # @traceable records each call in LangSmith (inputs, output, time, errors),
    # if LangSmith tracing is turned on in .env. Otherwise it does nothing.
    @traceable(name="budgeted_invoke")
    def invoke(self, query: str) -> str:
        # STEP 1: Check the size BEFORE calling the LLM.
        # check_budget() returns two values, so we store them in two variables.
        within_budget, tokens = self.budget.check_budget(query)

        # Too big: stop here. "raise" ends this function immediately, so the code
        # below never runs and no money is spent. The caller can handle the error
        # with try/except, as demo_token_budgeting() does.
        if not within_budget:
            raise ValueError(
                f"Query exceeds token budget: {tokens} > {self.budget.max_per_request}"
            )

        # STEP 2: Send the question to the LLM. This is the only step that costs
        # money. .content is the text of the answer.
        response = self.llm.invoke(query)
        result = response.content

        # STEP 3: Count the tokens. "tokens" is the input estimate from Step 1, and
        # the answer is estimated the same way. The real numbers from OpenAI are in
        # response.usage_metadata, which is better to use in a real app.
        output_tokens = self.budget.estimate_tokens(result)
        self.budget.record_usage(tokens, output_tokens)

        return result

    def get_stats(self) -> dict:
        # Pass the question on to TokenBudget, so callers can write
        # llm.get_stats() instead of llm.budget.get_stats().
        return self.budget.get_stats()


def demo_token_budgeting():
    """Demonstrate token budgeting."""

    llm = BudgetedLLM(max_tokens=100)

    queries = [
        "What is AI?",  # Within budget
        "Explain " + "very " * 100 + "complex topic",  # Over budget
    ]

    print("\nToken Budgeting Demo:\n")

    for query in queries:
        try:
            result = llm.invoke(query)
            print(f"✅ {query[:40]}... -> {result[:30]}...")
        except ValueError as e:
            print(f"❌ {query[:40]}... -> {e}")

    print(f"\nUsage: {llm.get_stats()}")


if __name__ == "__main__":
    # demo_model_routing()
    # demo_caching()
    demo_token_budgeting()

    # Production version would:
# 1. Embed the query into a vector
# 2. Search the cache by vector similarity
# 3. Return if similarity > threshold (e.g., 0.95)
