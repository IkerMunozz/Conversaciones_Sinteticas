from abc import ABC, abstractmethod
from generators.domain.conversation import Conversation

class AgentInterface(ABC):
    """
    Abstract base class for a conversational agent.

    Agents are autonomous units capable of receiving a message
    and producing a coherent response. This abstraction allows
    plugging in different LLMs, rule-based systems, or hybrid agents
    without changing the orchestrator logic.


    To simulate realistic dialogue flow, each agent receives a dynamic system prompt
    that evolves as the conversation progresses. Early turns encourage exploration,
    middle turns shift toward resolution, and final turns explicitly request case closure.
    This method guides agent behavior without enforcing rigid dialogue scripts.
    """
    role: str  # e.g. "doctor" or "chatbot_primary_care"
    other_role: str  # the complementary role
    system_prompt: str  # instructions for the LLM
    system_prompt_template: str # style of the instructions
    system_prompt_sent: str # only for logging purposes

    @abstractmethod
    def respond(self, conversation: Conversation, turn: int, total_turns: int) -> str:
        """
        Generate a response based on the current state of the conversation and turn context.

        This method should be implemented by any concrete agent. It receives the full conversation
        history and the current turn index, allowing the agent to reason about the dialogue's progress
        and adapt its behavior accordingly (e.g., start closing the conversation in later turns).

        Args:
            conversation (Conversation): The shared conversation object containing all prior messages,
                                         with semantic roles (e.g., 'medico', 'chatbot').
            turn (int): The current turn number (starting from 0).
            total_turns (int): The total number of expected turns in the conversation.

        Returns:
            str: The content of the agent's response to be appended to the conversation.
        """
        pass