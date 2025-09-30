# ai_agent_starter.py
# Mathematical AI Agent with DeepSeek API


import os
from dotenv import load_dotenv
from langchain.agents import initialize_agent, AgentType
from langchain_community.tools import Tool
from langchain.chains import LLMMathChain
from langchain_openai import ChatOpenAI

# Load the .env file
load_dotenv()

# Get the API key from .env file
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

# Configure DeepSeek model
llm = ChatOpenAI(
    model="deepseek-chat",
    temperature=0,
    openai_api_key=DEEPSEEK_API_KEY,
    openai_api_base="https://api.deepseek.com/v1"  # DeepSeek API endpoint
)

# Create math tool
llm_math = LLMMathChain.from_llm(llm=llm)
math_tool = Tool(
    name="Calculator",
    func=llm_math.run,
    description="Useful for when you need to answer questions about math"
)

# Initialize the agent with only the math tool
tools = [math_tool]

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    handle_parsing_errors=True
)


def math_chat_interface():
    """Chat interface specifically for mathematical questions"""
    print("=" * 60)
    print("🤖 MATHEMATICAL AI AGENT (Powered by DeepSeek)")
    print("=" * 60)
    print("I'm your math assistant! I can help with:")
    print("• Basic arithmetic (+, -, *, /)")
    print("• Percentages and discounts")
    print("• Algebra problems")
    print("• Geometry calculations")
    print("• Financial math")
    print("• And much more!")
    print("\nType 'exit', 'quit', or 'bye' to end the conversation")
    print("Type 'help' for examples of questions you can ask")
    print("=" * 60)

    example_questions = [
        "What's 25% of 300?",
        "Calculate the area of a circle with radius 5",
        "If I save $200 per month for 2 years, how much will I have?",
        "Solve for x: 2x + 5 = 15",
        "What's the square root of 144?",
        "If a product costs $80 after a 20% discount, what was the original price?"
    ]

    while True:
        print("\n" + "-" * 40)
        user_input = input("🧮 You: ").strip()

        if user_input.lower() in ['exit', 'quit', 'bye']:
            print("🤖 Agent: Thanks for chatting! Goodbye! 👋")
            break

        elif user_input.lower() == 'help':
            print("\n🤖 Agent: Here are some examples of questions you can ask me:")
            for i, example in enumerate(example_questions, 1):
                print(f"  {i}. {example}")
            continue

        elif not user_input:
            print("🤖 Agent: Please ask me a math question!")
            continue

        # Process the mathematical question
        try:
            print("🤖 Agent: Thinking...")
            result = agent.invoke({"input": user_input})
            print(f"🤖 Agent: {result['output']}")

        except Exception as e:
            print(f"🤖 Agent: I encountered an error processing your question: {e}")
            print("🤖 Agent: Could you try rephrasing your math question?")


# Main execution
if __name__ == "__main__":
    math_chat_interface()