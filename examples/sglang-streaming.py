"""
SGLang + Ollama Streaming Example

This example shows how to use SGLang's streaming capabilities with Ollama,
perfect for real-time UI updates and interactive applications.

Requirements:
    pip install sglang ollama

Usage:
    1. Make sure Ollama is running: ollama serve
    2. Pull a model: ollama pull llama3.2
    3. Run this script: python sglang-streaming.py
"""

import sglang as sgl
from sglang.lang.backend.ollama import Ollama

# Initialize SGLang with Ollama backend
backend = Ollama(model_name='llama3.2')
sgl.set_default_backend(backend)


@sgl.function
def streaming_story(s, topic):
    """Generate a streaming story."""
    s += sgl.user(f"Write a short creative story about {topic}. Make it engaging!")
    s += sgl.assistant(sgl.gen('story', max_tokens=500))


@sgl.function
def streaming_code(s, task):
    """Generate code with streaming output."""
    s += sgl.user(f"Write Python code to {task}. Include comments.")
    s += sgl.assistant(sgl.gen('code', max_tokens=500))


@sgl.function
def streaming_chat(s, message):
    """Interactive streaming chat."""
    s += sgl.system("You are a friendly and helpful assistant. Be concise but warm.")
    s += sgl.user(message)
    s += sgl.assistant(sgl.gen('response', max_tokens=300))


def print_streaming(state, var_name):
    """Helper to print streaming output with live updates."""
    print("", end="", flush=True)
    for chunk in state.text_iter(var_name):
        print(chunk, end="", flush=True)
    print()  # Newline at the end


if __name__ == '__main__':
    print("=" * 60)
    print("SGLang + Ollama Streaming Demo")
    print("=" * 60)

    # Example 1: Streaming story generation
    print("\n1. Streaming Story Generation:")
    print("-" * 40)
    print("Topic: 'a robot learning to paint'\n")
    print("Story (streaming):")
    state = streaming_story.run(topic="a robot learning to paint", stream=True)
    print_streaming(state, 'story')

    # Example 2: Streaming code generation
    print("\n2. Streaming Code Generation:")
    print("-" * 40)
    print("Task: 'calculate fibonacci numbers'\n")
    print("Code (streaming):")
    state = streaming_code.run(task="calculate fibonacci numbers", stream=True)
    print_streaming(state, 'code')

    # Example 3: Interactive chat with streaming
    print("\n3. Interactive Streaming Chat:")
    print("-" * 40)

    messages = [
        "Hello! Can you introduce yourself briefly?",
        "What's something interesting about language models?",
        "Thanks! Goodbye!",
    ]

    for msg in messages:
        print(f"\nUser: {msg}")
        print("Assistant: ", end="")
        state = streaming_chat.run(message=msg, stream=True)
        print_streaming(state, 'response')

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)
