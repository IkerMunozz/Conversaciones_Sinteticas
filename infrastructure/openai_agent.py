from openai import OpenAI
from generators.domain.agent_interface import AgentInterface
from generators.domain.conversation import Conversation


class OpenAIAgent(AgentInterface):
    """
    Implementación concreta de un agente conversacional que usa
    una API compatible con OpenAI (oficial o servidor local).

    Este agente:
    - Mantiene su rol dentro de la conversación
    - Construye el system prompt dinámicamente
    - Inyecta contexto clínico (RAG)
    - Genera respuestas vía chat.completions
    """

    def __init__(self, api_key: str, role: str, other_role: str, model: str = "gpt-4o-2024-08-06",
                 temperature: float = 0.7, system_prompt: str = "",
                 base_url: str = None,
                 max_tokens: int = 512,
                 system_prompt_template: str = (
                         "Estás participando en una conversación simulada. {system_prompt}"
                         "{phase}"
                 )
                 ):
        """
        Inicializa el agente.

        Parámetros principales:
        - api_key → clave de acceso API
        - role → rol del agente ("medico", "asistente", etc.)
        - other_role → rol del interlocutor
        - model → modelo LLM a usar
        - temperature → creatividad de respuesta
        - system_prompt → instrucciones base del agente
        - base_url → endpoint alternativo (para servidores locales OpenAI-compatible)
        - max_tokens → límite máximo de tokens de salida
        - system_prompt_template → plantilla que permite añadir instrucciones dinámicas
        """

        # Crea cliente OpenAI. Si hay base_url usa servidor alternativo.
        self.client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)

        # Guarda configuración interna
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.system_prompt_template = system_prompt_template
        self.role = role
        self.other_role = other_role
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Guarda el system prompt real enviado (útil para logging/debug)
        self.system_prompt_sent = ""

    def _determine_phase(self, turn: int, total_turns: int) -> str:
        """
        Determina en qué fase de la conversación estamos.

        Esto permite modificar el comportamiento del modelo según progreso:
        - inicio → conversación natural
        - mitad → empezar a cerrar
        - final → concluir caso

        Se basa en porcentaje de turnos completados.
        """

        progress = turn / total_turns

        if progress < 0.5:
            return "Céntrate en desarrollar la conversación naturalmente."
        elif progress < 0.8:
            return "Comienza a resumir y a terminar la resolución."
        else:
            return "Este es el turno final. Concluye el caso de forma clara."

    def respond(
            self,
            conversation: Conversation,
            turn: int,
            total_turns: int,
            caso_clinico: str = "",   # contexto RAG persistente
            initial_prompt: str = ""  # solo usado en turno inicial
    ) -> str:
        """
        Genera la respuesta del agente para un turno concreto.

        Flujo:

        1. Calcula la fase de conversación
        2. Construye system prompt dinámico
        3. Inyecta el caso clínico como contexto RAG
        4. Construye lista de mensajes
        5. Llama a la API del modelo
        6. Devuelve el texto generado
        """

        # Obtener instrucción dinámica según progreso de conversación
        phase_instruction = self._determine_phase(turn, total_turns)

        # -------- RAG CONTEXT --------
        # Inserta el caso clínico como bloque permanente en el system prompt.
        # Esto garantiza que el modelo tenga siempre el contexto disponible.
        rag_context = (
            f"\n\n[CONTEXTO CLÍNICO - usa esta información en cada respuesta]\n"
            f"{caso_clinico}\n"
            f"[/CONTEXTO CLÍNICO]"
        ) if caso_clinico else ""

        # Construye el system prompt final combinando:
        # - plantilla base
        # - instrucciones del agente
        # - fase conversacional
        # - contexto clínico RAG
        self.system_prompt_sent = self.system_prompt_template.format(
            system_prompt=self.system_prompt,
            phase=phase_instruction
        ) + rag_context

        # Lista de mensajes para la API
        messages = [{"role": "system", "content": self.system_prompt_sent}]

        # -------- TURNO INICIAL --------
        if turn == 0:
            # En el primer turno no hay historial.
            # Se le pide explícitamente que genere la primera pregunta.
            messages.append({
                "role": "user",
                "content": initial_prompt
            })

        # -------- TURNOS NORMALES --------
        else:
            # Para turnos posteriores se usa historial real de conversación.
            messages += conversation.get_messages_for_agent(
                self.role,
                self.other_role
            )

        # -------- LLAMADA AL MODELO --------
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens
            )

            # Devuelve texto generado
            return completion.choices[0].message.content

        # Manejo básico de errores
        except Exception as e:
            print(f"OpenAIAgent encountered an error: {e}")
            return "Error generating response."