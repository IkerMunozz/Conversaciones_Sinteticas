import os
import random
from tqdm import tqdm, trange
import json
from typing import List, Union
import pandas as pd
from datasets import Dataset, load_dataset, get_dataset_split_names
from huggingface_hub import HfApi, CommitOperationDelete

from generators.domain.agent_interface import AgentInterface
from generators.domain.conversation import Conversation


def get_next_split(repo_id: str, hf_token: str = None) -> str:
    """
    Obtiene el nombre del siguiente split disponible en un dataset de HuggingFace.
    Busca splits con formato 'part_00000', 'part_00001', etc.
    Devuelve el siguiente número libre.
    """
    try:
        splits = get_dataset_split_names(repo_id, token=hf_token)
        numbered_splits = sorted(s for s in splits if s.startswith("part_") and s[5:].isdigit())
        if numbered_splits:
            last_split = numbered_splits[-1]
            next_number = int(last_split.replace("part_", "")) + 1
        else:
            next_number = 0
    except:
        # Si falla (repo vacío o error), empezamos desde 0
        next_number = 0
    return f"part_{next_number:05d}"


class ConversationOrchestrator:
    """
    Clase principal encargada de:

    - Cargar casos clínicos desde HuggingFace
    - Generar conversaciones artificiales entre agentes
    - Convertirlas a formato JSON/dataset
    - Guardarlas localmente y subirlas al Hub
    """

    def __init__(
        self,
        agents: Union[AgentInterface, List[AgentInterface]],
        hf_repo: str,
        hf_source_repo: str,
        hf_source_token: str,
        hf_token: str,
        local_dir: str = "./saved_datasets",
        examples_per_split: int = 100,
        strategy: str = "multi-agent"
    ):
        """
        Inicializa el orquestador.

        - Acepta uno o varios agentes
        - Configura repositorios HF origen/destino
        - Carga todos los casos clínicos en memoria
        """

        # Permite pasar un único agente o una lista
        if isinstance(agents, AgentInterface):
            self.agents = [agents]
        elif isinstance(agents, list) and all(isinstance(a, AgentInterface) for a in agents):
            self.agents = agents
        else:
            raise ValueError("You must provide a single agent or a list of AgentInterface instances.")

        # Configuración HF
        self.hf_repo = hf_repo
        self.hf_source_repo = hf_source_repo
        self.hf_source_token = hf_source_token
        self.hf_token = hf_token

        # Configuración local y generación
        self.local_dir = local_dir
        self.examples_per_split = examples_per_split
        self.strategy = strategy

        # Buffers de almacenamiento temporal
        self.data_buffer = []
        self.json_buffer = []
        self.example_counter = 0
        self.split_counter = 0
        self.split_name = get_next_split(self.hf_repo, hf_token)
        self.conversation_id_counter = 0

        os.makedirs(self.local_dir, exist_ok=True)
        self.api = HfApi()

        # ---- Cargar dataset fuente ----
        print(f"📥 Cargando casos clínicos desde {hf_source_repo}...")
        source_dataset = load_dataset(hf_source_repo, token=hf_source_token)

        self.cases = []
        for split in source_dataset.keys():
            df = source_dataset[split].to_pandas()
            self.cases += df.to_dict(orient="records")

        print(f"✅ {len(self.cases)} casos clínicos cargados.")

    @staticmethod
    def _truncate(text: str, max_chars: int = 150) -> str:
        """
        Recorta un texto si supera max_chars.
        Evita prompts demasiado largos (control tokens).
        """
        text = str(text).strip()
        return text if len(text) <= max_chars else text[:max_chars] + "..."

    def _generate_initial_prompt(self) -> tuple[str, str]:
        """
        Selecciona un caso clínico aleatorio y construye:

        - El texto completo del caso
        - El prompt inicial que pedirá al modelo generar la primera pregunta

        Devuelve:
        (trigger_prompt, caso_clinico)
        """

        case = random.choice(self.cases)
        t = self._truncate

        # Construcción del texto clínico con truncado
        caso_clinico = f"""Caso clínico:
                        - Paciente: {case.get('sexo', '')} de {case.get('edad', '')} años
                        - Motivo de consulta: {t(case.get('motivo', ''))}
                        - Síntomas: {t(case.get('sintomas', ''))}
                        - Antecedentes médicos: {t(case.get('antecedentes_medicos', ''))}
                        - Antecedentes quirúrgicos: {t(case.get('antecedentes_quirurgicos', ''))}
                        - Hábitos: {t(case.get('habitos', ''))}
                        - Medicación actual: {t(case.get('medicacion_actual', ''))}
                        - Alergias: {t(case.get('alergias', ''))}
                        - Exploración general: {t(case.get('exploracion_general', ''))}
                        - Signos: {t(case.get('signos', ''))}
                        - Resultados de pruebas: {t(case.get('resultados_pruebas', ''))}
                        - Diagnóstico final: {t(case.get('diagnostico_final', ''))}
                        - Tratamiento farmacológico: {t(case.get('tratamiento_farmacologico', ''))}
                        - Tratamiento no farmacológico: {t(case.get('tratamiento_no_farmacologico', ''))}"""

        # Prompt que fuerza al modelo a generar la primera pregunta
        trigger_prompt = (
            "Estas generando conversaciones artificiales. "
            "A continuación se te presenta un caso clínico. "
            "Formula una pregunta clínica relevante sobre este caso.\n\n"
            f"{caso_clinico}"
        )

        return trigger_prompt, caso_clinico

    def conduct_conversation(
            self,
            initial_prompt: str,
            caso_clinico: str,
            turns: int,
            conversation_id: str,
            log_path: str = None
    ) -> List[dict]:

        """
        Ejecuta una conversación completa entre los agentes.

        Flujo:
        1. El primer agente genera la primera pregunta
        2. Los siguientes turnos alternan agentes
        3. Se guarda el historial estructurado
        """

        conversation = Conversation()
        history = []
        log_data = []

        # ---- Turno 0 → primera pregunta ----
        first_agent = self.agents[0]
        first_question = first_agent.respond(
            conversation=conversation,
            turn=0,
            total_turns=turns,
            caso_clinico=caso_clinico,
            initial_prompt=initial_prompt
        )

        conversation.add(role=first_agent.role, content=first_question)

        initial_turn = {
            "conversation_id": conversation_id,
            "turn": 0,
            "agent_id": 0,
            "role": first_agent.role,
            "message": first_question,
            "system_prompt": first_agent.system_prompt_sent
        }

        history.append(initial_turn)
        log_data.append(initial_turn)

        # ---- Turnos restantes ----
        for turn in trange(1, turns, desc="🔄 Turns", leave=False, ncols=70):

            current_agent = self.agents[turn % len(self.agents)]

            response = current_agent.respond(
                conversation=conversation,
                turn=turn,
                total_turns=turns,
                caso_clinico=caso_clinico
            )

            conversation.add(role=current_agent.role, content=response)

            record = {
                "conversation_id": conversation_id,
                "turn": turn,
                "agent_id": turn % len(self.agents),
                "role": current_agent.role,
                "message": response,
                "system_prompt": current_agent.system_prompt_sent
            }

            history.append(record)
            log_data.append(record)

        # Guardar log opcional
        if log_path:
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(log_data, f, ensure_ascii=False, indent=2)

        return history

    def _conversation_to_json(self, conversation_id: str, rows: list) -> dict:
        """
        Convierte una conversación interna al formato final:

        {
            conversation_id,
            messages: [{role, content}]
        }

        También:
        - Inserta system prompt inicial
        - Mapea roles medico→user, asistente→assistant
        """

        system_prompt = ""
        for row in rows:
            if row["agent_id"] != 0:
                system_prompt = row.get("system_prompt", "")
                break

        if not system_prompt and rows:
            system_prompt = rows[0].get("system_prompt", "")

        messages = [{"role": "system", "content": " ".join(system_prompt.split())}]

        for row in rows:
            role = row["role"].strip().lower()
            content = " ".join(row["message"].strip().split())

            if role == "medico":
                mapped_role = "user"
            elif role == "asistente":
                mapped_role = "assistant"
            else:
                mapped_role = role

            messages.append({"role": mapped_role, "content": content})

        return {"conversation_id": conversation_id, "messages": messages}

    def generate_and_push(self, num_conversations: int, turns_per_conversation: int = 6, log_path: str = None):
        """
        Genera múltiples conversaciones completas.

        - Construye cada conversación
        - La convierte a JSON
        - La guarda en buffer
        - Cuando el buffer alcanza el tamaño → guarda split
        """

        for i in tqdm(range(num_conversations), desc="🧠 Generating conversations", ncols=80):

            self.conversation_id_counter += 1
            conversation_id = f"{self.split_name}_{self.conversation_id_counter:04d}"

            initial_prompt, caso_clinico = self._generate_initial_prompt()

            conversation_history = self.conduct_conversation(
                initial_prompt=initial_prompt,
                caso_clinico=caso_clinico,
                turns=turns_per_conversation,
                conversation_id=conversation_id,
                log_path=log_path
            )

            conv_rows = []
            for msg in conversation_history:
                agent_id = msg["agent_id"]
                agent = self.agents[agent_id % len(self.agents)]
                conv_rows.append({
                    "turn": msg["turn"],
                    "agent_id": agent_id,
                    "role": msg["role"],
                    "message": msg["message"],
                    "system_prompt": agent.system_prompt,
                })

            self.example_counter += 1
            conv_json = self._conversation_to_json(conversation_id, conv_rows)

            self.data_buffer.append({
                "id": self.example_counter,
                "conversation_id": conversation_id,
                "messages": conv_json["messages"],
                "strategy": self.strategy
            })

            self.json_buffer.append(conv_json)

            # Si alcanzamos el límite → guardar split
            if len(self.data_buffer) >= self.examples_per_split:
                self._save_and_push_split()

        # Guardar resto
        if self.data_buffer:
            self._save_and_push_split(final=True)

    def _save_and_push_split(self, final: bool = False):
        """
        Guarda el split actual:

        1. Dataset HuggingFace
        2. JSON local

        Luego limpia buffers y prepara siguiente split.
        """

        print(f"Saving split {self.split_name} with {len(self.data_buffer)} conversations...")

        dataset = Dataset.from_pandas(pd.DataFrame(self.data_buffer))
        local_path = os.path.join(self.local_dir, self.split_name)

        dataset.save_to_disk(local_path)

        dataset.push_to_hub(
            repo_id=self.hf_repo,
            split=self.split_name,
            token=self.hf_token
        )

        print(f"✅ Split '{self.split_name}' uploaded to HuggingFace.")

        json_path = os.path.join(self.local_dir, f"{self.split_name}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.json_buffer, f, ensure_ascii=False, indent=2)

        print(f"📄 JSON guardado en: {json_path}")

        # limpiar buffers
        self.data_buffer = []
        self.json_buffer = []

        if not final:
            self.split_counter += 1
            self.split_name = get_next_split(self.hf_repo, self.hf_token)