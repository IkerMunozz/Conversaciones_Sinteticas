# OpenAIAgent

The `OpenAIAgent` is a concrete implementation of the `AgentInterface` designed to interact with OpenAI's Chat Completion API (e.g., GPT-4o, GPT-4, GPT-3.5-turbo).

It allows you to easily integrate OpenAI models into multi-agent conversational simulations.

---

## ✨ Key Features

- Supports any OpenAI chat-based model (default: `gpt-4o`).
- Configurable temperature for controlling response randomness.
- Plug-and-play with the ConversationOrchestrator.
- Error handling to prevent pipeline interruption.

---

## 📜 Usage Example

```python
from synthetic_data_generator.infrastructure.openai_agent import OpenAIAgent
from synthetic_data_generator.application.conversation_orchestrator import ConversationOrchestrator

HF_TOKEN = "your_huggingface_token_here"

# Initialize the agent
openai_agent = OpenAIAgent(
    api_key="your_openai_api_key",
    model="gpt-4o",
    temperature=0.7
)

# Initialize the orchestrator
orchestrator = ConversationOrchestrator(
    agents=openai_agent,
    hf_repo="your_username/your_dataset_repo",
    hf_token=HF_TOKEN,
    local_dir="./saved_datasets/your_dataset",
    examples_per_split=100
)

# Generate and push 300 conversations
orchestrator.generate_and_push(num_conversations=300, turns_per_conversation=6)
```

---

## 🔧 Initialization Parameters

| Parameter | Description | Default |
|:----------|:-------------|:--------|
| `api_key` | Your OpenAI API Key | **Required** |
| `model` | OpenAI chat model to use (e.g., "gpt-4", "gpt-3.5-turbo") | `"gpt-4o"` |
| `temperature` | Sampling temperature (higher = more random) | `0.7` |

---

## ⚡ Requirements

Install the OpenAI Python package:

```bash
pip install openai
```

Ensure you have a valid OpenAI API Key and sufficient quota.

---

## 📚 Notes

- OpenAI may apply rate limits depending on the API usage.
- The agent currently does not maintain multi-turn memory (each response is based only on the last message).
- For production-grade robustness, consider implementing retry logic with exponential backoff.

---

## 📜 License

This agent implementation is released under the MIT License.
