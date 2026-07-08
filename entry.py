from pydantic_ai import Agent
from dataclasses import dataclass

@dataclass
class EvalAgent:
    agent: Agent
    model: str
    agent_name: str
    prompt: str

def build_agent(model: str, agent_name: str, prompt: str) -> EvalAgent:
    """Builds an EvalAgent instance with the specified model, agent name, and prompt."""
    agent = Agent(model=model, agent_name=agent_name, prompt=prompt)
    return EvalAgent(agent=agent, model=model, agent_name=agent_name, prompt=prompt)

