"""
SGLang + Ollama Integration Example

This example shows how to use Ollama models with SGLang's structured generation.
SGLang provides a frontend programming interface for LLM applications.

Requirements:
    pip install sglang ollama

Usage:
    1. Make sure Ollama is running: ollama serve
    2. Pull a model: ollama pull llama3.2
    3. Run this script: python sglang-basic.py
"""

import sglang as sgl
from sglang.lang.backend.ollama import Ollama

# Initialize SGLang with Ollama backend
backend = Ollama(model_name='llama3.2')
sgl.set_default_backend(backend)


@sgl.function
def simple_qa(s, question):
    """Simple question-answering with SGLang."""
    s += sgl.user(question)
    s += sgl.assistant(sgl.gen('answer', max_tokens=256))


@sgl.function
def chain_of_thought(s, question):
    """Chain-of-thought reasoning with SGLang."""
    s += sgl.user(f"""Answer the following question step by step.

Question: {question}

First, think through the problem:""")
    s += sgl.assistant(sgl.gen('thinking', max_tokens=512, stop=['Now']))

    s += sgl.user("Now provide the final answer:")
    s += sgl.assistant(sgl.gen('answer', max_tokens=128))


@sgl.function
def multi_turn_chat(s):
    """Multi-turn conversation with SGLang."""
    s += sgl.system("You are a helpful assistant that speaks concisely.")

    s += sgl.user("What's the capital of France?")
    s += sgl.assistant(sgl.gen('response1', max_tokens=50))

    s += sgl.user("What's a famous landmark there?")
    s += sgl.assistant(sgl.gen('response2', max_tokens=100))

    s += sgl.user("Tell me one interesting fact about it.")
    s += sgl.assistant(sgl.gen('response3', max_tokens=150))


if __name__ == '__main__':
    print("=" * 60)
    print("SGLang + Ollama Integration Demo")
    print("=" * 60)

    # Example 1: Simple Q&A
    print("\n1. Simple Question-Answering:")
    print("-" * 40)
    state = simple_qa.run(question="What is machine learning in one sentence?")
    print(f"Answer: {state['answer']}")

    # Example 2: Chain of thought
    print("\n2. Chain-of-Thought Reasoning:")
    print("-" * 40)
    state = chain_of_thought.run(question="If a train travels at 60 mph for 2.5 hours, how far does it go?")
    print(f"Thinking: {state['thinking']}")
    print(f"Answer: {state['answer']}")

    # Example 3: Multi-turn chat
    print("\n3. Multi-Turn Conversation:")
    print("-" * 40)
    state = multi_turn_chat.run()
    print(f"Q1: What's the capital of France?")
    print(f"A1: {state['response1']}")
    print(f"\nQ2: What's a famous landmark there?")
    print(f"A2: {state['response2']}")
    print(f"\nQ3: Tell me one interesting fact about it.")
    print(f"A3: {state['response3']}")

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)
