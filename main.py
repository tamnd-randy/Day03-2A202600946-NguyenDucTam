"""
Lab 3: Chatbot vs ReAct Agent — Main Entry Point

Usage:
    python main.py --mode chatbot      # Run chatbot baseline
    python main.py --mode agent        # Run ReAct agent
    python main.py --mode compare      # Compare chatbot vs agent on test cases
    python main.py --mode interactive  # Interactive chat (default)

Options:
    --provider openai|google|local     # Override LLM provider
    --model MODEL_NAME                 # Override model name
"""

import argparse
import sys
import os

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
from src.core.provider_factory import create_provider
from src.agent.agent import ReActAgent
from src.chatbot.chatbot import Chatbot
from src.tools.tools import TOOL_REGISTRY
from src.telemetry.logger import logger


# ============================================================
# Test Cases for Comparison
# ============================================================

TEST_CASES = [
    {
        "name": "Simple Q&A",
        "query": "What is an AI Agent?",
        "type": "simple"
    },
    {
        "name": "Stock Check",
        "query": "How many iPhones are in stock and what is the price?",
        "type": "single_tool"
    },
    {
        "name": "Discount Lookup",
        "query": "Is the coupon code 'WINNER' valid? What discount does it give?",
        "type": "single_tool"
    },
    {
        "name": "Multi-step: Purchase Calculation",
        "query": "I want to buy 2 iPhones using coupon code 'WINNER' and ship to Hanoi (total weight 0.5kg). What is the total price including shipping?",
        "type": "multi_step"
    },
    {
        "name": "Multi-step: Compare Products",
        "query": "Check the stock and price for both MacBook and iPad. Which one is cheaper and by how much?",
        "type": "multi_step"
    },
]


def run_chatbot_mode(provider_name=None, model_name=None):
    """Run the chatbot in interactive mode."""
    print("\n" + "=" * 60)
    print("🤖 CHATBOT MODE (No Tools)")
    print("=" * 60)
    print("Type 'quit' or 'exit' to stop.\n")

    llm = create_provider(provider_name, model_name)
    chatbot = Chatbot(llm)
    print(f"Provider: {llm.model_name}\n")

    while True:
        try:
            user_input = input("You: ").strip()
            if user_input.lower() in ('quit', 'exit', 'q'):
                print("Goodbye!")
                break
            if not user_input:
                continue
            
            response = chatbot.chat(user_input)
            print(f"\nAssistant: {response}\n")
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


def run_agent_mode(provider_name=None, model_name=None):
    """Run the ReAct agent in interactive mode."""
    print("\n" + "=" * 60)
    print("🧠 REACT AGENT MODE (With Tools)")
    print("=" * 60)
    print("Type 'quit' or 'exit' to stop.\n")

    llm = create_provider(provider_name, model_name)
    agent = ReActAgent(llm, tools=TOOL_REGISTRY, max_steps=7)
    print(f"Provider: {llm.model_name}")
    print(f"Tools: {', '.join([t['name'] for t in TOOL_REGISTRY])}\n")

    while True:
        try:
            user_input = input("You: ").strip()
            if user_input.lower() in ('quit', 'exit', 'q'):
                print("Goodbye!")
                break
            if not user_input:
                continue

            response = agent.run(user_input)
            print(f"\nAgent: {response}\n")
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


def run_compare_mode(provider_name=None, model_name=None):
    """Run both chatbot and agent on the same test cases and compare results."""
    print("\n" + "=" * 60)
    print("⚔️  COMPARISON MODE: Chatbot vs ReAct Agent")
    print("=" * 60)

    llm = create_provider(provider_name, model_name)
    chatbot = Chatbot(llm)
    agent = ReActAgent(llm, tools=TOOL_REGISTRY, max_steps=7)
    
    print(f"Provider: {llm.model_name}")
    print(f"Tools: {', '.join([t['name'] for t in TOOL_REGISTRY])}")
    print(f"Test Cases: {len(TEST_CASES)}\n")

    results = []

    for i, test in enumerate(TEST_CASES, 1):
        print(f"\n{'─' * 60}")
        print(f"📝 Test Case {i}: {test['name']} ({test['type']})")
        print(f"   Query: {test['query']}")
        print(f"{'─' * 60}")

        # Run Chatbot
        print("\n🤖 [CHATBOT]:")
        try:
            chatbot_response = chatbot.chat(test['query'])
            print(f"   {chatbot_response[:300]}{'...' if len(chatbot_response) > 300 else ''}")
        except Exception as e:
            chatbot_response = f"ERROR: {str(e)}"
            print(f"   ❌ {chatbot_response}")

        # Run Agent
        print("\n🧠 [AGENT]:")
        try:
            agent_response = agent.run(test['query'])
            print(f"   {agent_response[:300]}{'...' if len(agent_response) > 300 else ''}")
        except Exception as e:
            agent_response = f"ERROR: {str(e)}"
            print(f"   ❌ {agent_response}")

        results.append({
            "test": test['name'],
            "type": test['type'],
            "chatbot": chatbot_response[:200],
            "agent": agent_response[:200]
        })

    # Summary table
    print(f"\n\n{'=' * 60}")
    print("📊 COMPARISON SUMMARY")
    print(f"{'=' * 60}")
    print(f"{'Test Case':<30} {'Type':<15} {'Chatbot':<10} {'Agent':<10}")
    print(f"{'─' * 65}")
    for r in results:
        cb_status = "✅" if "ERROR" not in r['chatbot'] else "❌"
        ag_status = "✅" if "ERROR" not in r['agent'] else "❌"
        print(f"{r['test']:<30} {r['type']:<15} {cb_status:<10} {ag_status:<10}")

    print(f"\n💡 Key Insight: The Agent excels at multi-step queries by using tools,")
    print(f"   while the Chatbot may hallucinate data it doesn't have access to.")
    print(f"\n📁 Detailed logs saved to: logs/")


def run_interactive_mode(provider_name=None, model_name=None):
    """Interactive mode — lets user choose chatbot or agent per query."""
    print("\n" + "=" * 60)
    print("🎮 INTERACTIVE MODE")
    print("=" * 60)
    print("Commands:")
    print("  /chatbot  - Switch to chatbot mode")
    print("  /agent    - Switch to agent mode")
    print("  /compare  - Run comparison test suite")
    print("  /quit     - Exit")
    print(f"\nStarting in Agent mode...\n")

    llm = create_provider(provider_name, model_name)
    chatbot = Chatbot(llm)
    agent = ReActAgent(llm, tools=TOOL_REGISTRY, max_steps=7)
    
    current_mode = "agent"
    print(f"Provider: {llm.model_name}")

    while True:
        try:
            mode_icon = "🧠" if current_mode == "agent" else "🤖"
            user_input = input(f"\n{mode_icon} [{current_mode.upper()}] You: ").strip()

            if not user_input:
                continue
            if user_input.lower() in ('/quit', '/exit', 'quit', 'exit'):
                print("Goodbye!")
                break
            elif user_input.lower() == '/chatbot':
                current_mode = "chatbot"
                print("Switched to Chatbot mode.")
                continue
            elif user_input.lower() == '/agent':
                current_mode = "agent"
                print("Switched to Agent mode.")
                continue
            elif user_input.lower() == '/compare':
                run_compare_mode(provider_name, model_name)
                continue

            if current_mode == "agent":
                response = agent.run(user_input)
                print(f"\n🧠 Agent: {response}")
            else:
                response = chatbot.chat(user_input)
                print(f"\n🤖 Chatbot: {response}")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Lab 3: Chatbot vs ReAct Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode chatbot             # Simple chatbot
  python main.py --mode agent               # ReAct agent with tools
  python main.py --mode compare             # Side-by-side comparison
  python main.py --mode interactive         # Switch between modes
  python main.py --mode agent --provider google  # Use Gemini
        """
    )
    parser.add_argument(
        '--mode',
        choices=['chatbot', 'agent', 'compare', 'interactive'],
        default='interactive',
        help='Run mode (default: interactive)'
    )
    parser.add_argument(
        '--provider',
        choices=['openai', 'google', 'local'],
        default=None,
        help='LLM provider (default: from .env)'
    )
    parser.add_argument(
        '--model',
        default=None,
        help='Model name override (default: from .env)'
    )

    args = parser.parse_args()

    print(f"\n🚀 Lab 3: Chatbot vs ReAct Agent")
    print(f"   Mode: {args.mode}")
    print(f"   Provider: {args.provider or os.getenv('DEFAULT_PROVIDER', 'openai')}")

    if args.mode == 'chatbot':
        run_chatbot_mode(args.provider, args.model)
    elif args.mode == 'agent':
        run_agent_mode(args.provider, args.model)
    elif args.mode == 'compare':
        run_compare_mode(args.provider, args.model)
    elif args.mode == 'interactive':
        run_interactive_mode(args.provider, args.model)


if __name__ == "__main__":
    main()
