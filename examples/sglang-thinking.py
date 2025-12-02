"""
SGLang + Ollama Thinking/Reasoning Example

This example shows how to use Ollama's thinking models (like deepseek-r1, qwen3)
with SGLang's structured generation capabilities.

Requirements:
    pip install sglang ollama

Usage:
    1. Make sure Ollama is running: ollama serve
    2. Pull a thinking model: ollama pull qwen3 or ollama pull deepseek-r1
    3. Run this script: python sglang-thinking.py
"""

import sglang as sgl
from sglang.lang.backend.ollama import Ollama

# Initialize SGLang with Ollama backend + thinking enabled
# Use qwen3 or deepseek-r1 for thinking capabilities
backend = Ollama(
    model_name='qwen3',  # or 'deepseek-r1'
    think=True,  # Enable thinking mode
)
sgl.set_default_backend(backend)


@sgl.function
def solve_math(s, problem):
    """Solve a math problem with visible reasoning."""
    s += sgl.user(f"Solve this problem step by step: {problem}")
    s += sgl.assistant(sgl.gen('solution', max_tokens=1024))


@sgl.function
def analyze_code(s, code):
    """Analyze code with reasoning."""
    s += sgl.user(f"""Analyze the following code and identify any bugs or improvements:

```python
{code}
```

Think through each line carefully.""")
    s += sgl.assistant(sgl.gen('analysis', max_tokens=1024))


@sgl.function
def logical_reasoning(s, puzzle):
    """Solve a logical puzzle with step-by-step reasoning."""
    s += sgl.system("You are a logical reasoning expert. Always show your thinking process.")
    s += sgl.user(puzzle)
    s += sgl.assistant(sgl.gen('solution', max_tokens=1024))


if __name__ == '__main__':
    print("=" * 60)
    print("SGLang + Ollama Thinking Demo")
    print("=" * 60)

    # Example 1: Math problem
    print("\n1. Math Problem with Reasoning:")
    print("-" * 40)
    state = solve_math.run(
        problem="A store sells apples for $2 each and oranges for $3 each. "
                "If I buy 5 apples and some oranges, spending $22 total, "
                "how many oranges did I buy?"
    )
    print(f"Solution:\n{state['solution']}")

    # Check if thinking was captured in meta_info
    if 'thinking' in state.get_meta_info('solution', {}):
        print(f"\nThinking trace:\n{state.get_meta_info('solution')['thinking']}")

    # Example 2: Code analysis
    print("\n2. Code Analysis:")
    print("-" * 40)
    code = '''
def calculate_average(numbers):
    total = 0
    for num in numbers:
        total += num
    return total / len(numbers)
'''
    state = analyze_code.run(code=code)
    print(f"Analysis:\n{state['analysis']}")

    # Example 3: Logic puzzle
    print("\n3. Logical Reasoning:")
    print("-" * 40)
    puzzle = """
    There are 3 houses in a row. Each house is a different color (red, blue, green).
    - The red house is not on the left end.
    - The blue house is next to the green house.
    - The green house is on the right end.
    What is the order of the houses from left to right?
    """
    state = logical_reasoning.run(puzzle=puzzle)
    print(f"Solution:\n{state['solution']}")

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)
