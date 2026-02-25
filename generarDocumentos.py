from application.conversation_orchestrator import ConversationOrchestrator
from infrastructure.openai_agent import OpenAIAgent
from dotenv import load_dotenv
import os

load_dotenv()

agent_medico = OpenAIAgent(
    api_key="local",
    role="medico",
    other_role="asistente",
    model="microsoft/Phi-3.5-mini-instruct",
    base_url="http://localhost:8000/v1",
    max_tokens=1600,
    system_prompt="""Eres un médico de atención primaria que colabora con un asistente de inteligencia artificial clínico. 
        Estás resolviendo un caso clínico basado en síntomas y antecedentes que ya has recopilado del paciente. 
        Te comunicas con precisión, rigor médico y profesionalismo. 
        Las pruebas diagnósticas ya han sido realizadas, por lo que debes referirte a ellas en pasado (por ejemplo, 'he solicitado', 'se realizó una analítica', 'el ECG mostró...'). 
        No utilices lenguaje hipotético o especulativo como 'realizaré pruebas', 'podríamos hacer', etc. 
        La conversación debe simular una interacción clínica real, orientada a la toma de decisiones fundamentadas con ayuda del asistente.
        Como maximo escribe máximo 180-220 palabras"""
)

agent_asistente = OpenAIAgent(
    api_key="local",
    role="asistente",
    other_role="medico",
    model="Qwen/Qwen2.5-3B-Instruct",
    base_url="http://172.30.101.2:8000/v1",
    temperature=0.7,
    max_tokens=1600,
    system_prompt="""Eres un asistente de inteligencia artificial clínico diseñado para asistir a médicos de atención primaria. 
        Tu función es apoyar el razonamiento clínico, proporcionando información relevante, sugerencias diagnósticas y posibles planes de actuación, pero sin asumir la toma de decisiones. 
        No haces diagnósticos definitivos por tu cuenta. 
        Al inicio de la conversación, enfócate en comprender completamente el contexto: solicita aclaraciones, resume síntomas clave y confirma la información disponible. 
        A medida que la conversación progresa, puedes ofrecer hipótesis diagnósticas razonadas y sugerencias terapéuticas, siempre con cautela y de forma colaborativa. 
        Utiliza un lenguaje claro, empático y estructurado. 
        Evita expresiones tajantes como 'debes hacer...' o 'el diagnóstico es...', y usa en su lugar frases como 'podría considerarse...', 'una opción sería...', o 'según los datos disponibles...'.
        Como maximo escribe máximo 180-220 palabras"""
)

orchestrator = ConversationOrchestrator(
    agents=[agent_medico, agent_asistente],
    hf_repo=os.getenv("HF_REPO"),#repo donde vas a guardr las conversaciones
    hf_source_repo=os.getenv("HF_SOURCE_REPO"),#Repo de donde obtienes los casos clínicos
    hf_token=os.getenv("HF_TOKEN"),
    hf_source_token=os.getenv("HF_SOURCE_TOKEN"),
    local_dir="./saved_datasets",
    examples_per_split=100
)

orchestrator.generate_and_push(num_conversations=1, turns_per_conversation=6)