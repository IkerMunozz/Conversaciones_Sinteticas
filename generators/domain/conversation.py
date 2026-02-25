from typing import List, Dict

class Message:
    def __init__(self, role: str, content: str):
        """
        role: the real-world semantic role, e.g., 'medico', 'chatbot_atencion_primaria'
        """
        self.role = role
        self.content = content

class Conversation:
    """
    A conversation object shared across agents, storing a list of messages
    with semantic roles (not OpenAI roles).
    """
    def __init__(self):
        self.messages: List[Message] = []

    def add(self, role: str, content: str):
        self.messages.append(Message(role, content))

    def get_messages_for_agent(self, agent_role: str, other_role: str) -> List[Dict[str, str]]:
        """
        Transforms the message history into OpenAI-style role mapping
        from the perspective of a given agent.

        The agent's role is mapped to 'assistant', the other's to 'user'.
        """
        mapped = []
        for msg in self.messages:
            if msg.role == agent_role:
                role = "assistant"
            elif msg.role == other_role:
                role = "user"
            else:
                raise ValueError(f"Unknown role in conversation: {msg.role}")
            mapped.append({"role": role, "content": msg.content})
        return mapped
