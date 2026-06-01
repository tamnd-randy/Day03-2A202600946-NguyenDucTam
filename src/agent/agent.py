import os
import re
from typing import List, Dict, Any, Optional
from src.core.llm_provider import LLMProvider
from src.telemetry.logger import logger
from src.telemetry.metrics import tracker


class ReActAgent:
    """
    A ReAct-style Agent that follows the Thought-Action-Observation loop.
    Implements the core reasoning cycle for multi-step problem solving.
    """
    
    def __init__(self, llm: LLMProvider, tools: List[Dict[str, Any]], max_steps: int = 5):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        self.history = []

    def get_system_prompt(self) -> str:
        """
        Build the system prompt that instructs the LLM to follow ReAct format.
        Includes available tools and strict format instructions.
        """
        tool_descriptions = "\n".join(
            [f"  - {t['name']}: {t['description']}" for t in self.tools]
        )
        return f"""You are an intelligent assistant that solves problems step-by-step using available tools.

AVAILABLE TOOLS:
{tool_descriptions}

You MUST follow this EXACT format for every step:

Thought: <your reasoning about what to do next>
Action: <tool_name>(<arg1>, <arg2>, ...)
<wait for Observation>

After receiving an Observation, continue with another Thought/Action if needed.

When you have enough information to answer the user's question, respond with:
Thought: <your final reasoning>
Final Answer: <your complete answer to the user>

RULES:
1. Always start with a Thought before taking an Action.
2. Use EXACTLY one Action per step. Do NOT output multiple Actions.
3. Tool arguments should be raw values, NOT quoted unless the value itself contains spaces.
4. For calculator, pass the full math expression as a single argument.
5. Wait for the Observation before proceeding.
6. If a tool returns an error, reason about it and try a different approach.
7. Always provide a Final Answer — never end without one.
"""

    def run(self, user_input: str) -> str:
        """
        Execute the ReAct loop:
        1. Generate Thought + Action from LLM.
        2. Parse Action and execute the corresponding Tool.
        3. Append Observation to prompt and repeat until Final Answer.
        """
        logger.log_event("AGENT_START", {"input": user_input, "model": self.llm.model_name})
        
        # Build the initial prompt with conversation context
        accumulated_prompt = user_input
        steps = 0
        total_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        total_latency = 0

        while steps < self.max_steps:
            steps += 1
            logger.log_event("AGENT_STEP", {"step": steps})

            # 1. Generate LLM response
            try:
                result = self.llm.generate(accumulated_prompt, system_prompt=self.get_system_prompt())
            except Exception as e:
                logger.log_event("LLM_ERROR", {"step": steps, "error": str(e)})
                return f"Error calling LLM: {str(e)}"

            content = result.get("content", "")
            usage = result.get("usage", {})
            latency = result.get("latency_ms", 0)

            # Track metrics
            total_tokens["prompt_tokens"] += usage.get("prompt_tokens", 0)
            total_tokens["completion_tokens"] += usage.get("completion_tokens", 0)
            total_tokens["total_tokens"] += usage.get("total_tokens", 0)
            total_latency += latency

            tracker.track_request(
                provider=result.get("provider", "unknown"),
                model=self.llm.model_name,
                usage=usage,
                latency_ms=latency
            )

            logger.log_event("LLM_RESPONSE", {
                "step": steps,
                "content": content[:500],  # Truncate for logging
                "latency_ms": latency,
                "tokens": usage
            })

            # 2. Check for Final Answer
            final_answer = self._parse_final_answer(content)
            if final_answer:
                logger.log_event("AGENT_END", {
                    "steps": steps,
                    "status": "success",
                    "total_tokens": total_tokens,
                    "total_latency_ms": total_latency
                })
                self.history.append({"role": "agent", "content": final_answer})
                return final_answer

            # 3. Parse Action from response
            action_match = self._parse_action(content)
            if action_match:
                tool_name, args_str = action_match
                logger.log_event("TOOL_CALL", {"step": steps, "tool": tool_name, "args": args_str})

                # 4. Execute the tool
                observation = self._execute_tool(tool_name, args_str)
                logger.log_event("TOOL_RESULT", {"step": steps, "tool": tool_name, "result": observation[:500]})

                # 5. Append the full cycle to the accumulated prompt
                accumulated_prompt += f"\n{content}\nObservation: {observation}\n"
            else:
                # No action and no final answer — the LLM might be confused
                logger.log_event("PARSE_ERROR", {
                    "step": steps,
                    "error": "Could not parse Action or Final Answer from LLM response",
                    "content": content[:500]
                })
                # Give the LLM another chance with guidance
                accumulated_prompt += f"\n{content}\nObservation: Error - You must either use a tool with 'Action: tool_name(args)' or provide a 'Final Answer: ...'. Please try again.\n"

        # Exceeded max steps
        logger.log_event("AGENT_END", {
            "steps": steps,
            "status": "max_steps_exceeded",
            "total_tokens": total_tokens,
            "total_latency_ms": total_latency
        })
        return f"Agent reached maximum steps ({self.max_steps}) without a Final Answer. The agent may need more steps or better tool guidance."

    def _parse_action(self, text: str) -> Optional[tuple]:
        """
        Parse 'Action: tool_name(arg1, arg2)' from LLM output.
        Returns (tool_name, args_string) or None.
        """
        # Pattern: Action: tool_name(arguments)
        pattern = r'Action:\s*(\w+)\((.+?)\)\s*$'
        match = re.search(pattern, text, re.MULTILINE)
        if match:
            tool_name = match.group(1).strip()
            args_str = match.group(2).strip()
            return (tool_name, args_str)
        
        # Fallback: Action: tool_name(arguments) without requiring end-of-line
        pattern2 = r'Action:\s*(\w+)\((.+?)\)'
        match2 = re.search(pattern2, text)
        if match2:
            tool_name = match2.group(1).strip()
            args_str = match2.group(2).strip()
            return (tool_name, args_str)
        
        return None

    def _parse_final_answer(self, text: str) -> Optional[str]:
        """
        Parse 'Final Answer: ...' from LLM output.
        Returns the final answer string or None.
        """
        pattern = r'Final Answer:\s*(.+)'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return None

    def _execute_tool(self, tool_name: str, args_str: str) -> str:
        """
        Execute a tool by name with the given arguments.
        Dynamically calls the tool's function from the registry.
        """
        for tool in self.tools:
            if tool['name'] == tool_name:
                func = tool.get('function')
                if func is None:
                    return f"Error: Tool '{tool_name}' has no callable function."
                
                try:
                    # Parse arguments: split by comma, strip quotes and whitespace
                    args = self._parse_args(args_str)
                    result = func(*args)
                    return str(result)
                except TypeError as e:
                    return f"Error calling {tool_name}: {str(e)}. Check argument count and types."
                except Exception as e:
                    return f"Error executing {tool_name}: {str(e)}"
        
        # Tool not found — hallucination
        available = ", ".join([t['name'] for t in self.tools])
        logger.log_event("HALLUCINATION_ERROR", {"tool": tool_name, "available": available})
        return f"Error: Tool '{tool_name}' does not exist. Available tools: {available}"

    def _parse_args(self, args_str: str) -> list:
        """
        Parse a comma-separated argument string into a list of typed values.
        Handles strings (with/without quotes), numbers, etc.
        """
        args = []
        # Split by comma, but be mindful of commas inside expressions
        raw_args = self._smart_split(args_str)
        
        for arg in raw_args:
            arg = arg.strip()
            # Remove surrounding quotes
            if (arg.startswith('"') and arg.endswith('"')) or \
               (arg.startswith("'") and arg.endswith("'")):
                args.append(arg[1:-1])
            else:
                # Try to parse as number
                try:
                    if '.' in arg:
                        args.append(float(arg))
                    else:
                        args.append(int(arg))
                except ValueError:
                    # Keep as string
                    args.append(arg)
        return args

    def _smart_split(self, s: str) -> list:
        """
        Split arguments by comma, respecting parentheses and quotes.
        """
        parts = []
        current = []
        depth = 0
        in_quote = None

        for char in s:
            if char in ('"', "'") and in_quote is None:
                in_quote = char
                current.append(char)
            elif char == in_quote:
                in_quote = None
                current.append(char)
            elif char == '(' and in_quote is None:
                depth += 1
                current.append(char)
            elif char == ')' and in_quote is None:
                depth -= 1
                current.append(char)
            elif char == ',' and depth == 0 and in_quote is None:
                parts.append(''.join(current))
                current = []
            else:
                current.append(char)

        if current:
            parts.append(''.join(current))

        return parts
