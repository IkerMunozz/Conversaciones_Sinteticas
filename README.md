# PrimarIA — Generador de Conversaciones Clínicas Sintéticas

> Sistema de generación automática de conversaciones médico-asistente IA para el entrenamiento de modelos de lenguaje en atención primaria.

---

## Descripción

Es un pipeline de generación de datos sintéticos que simula conversaciones entre un **médico de atención primaria** y un **asistente clínico basado en IA**. Las conversaciones se generan a partir de casos clínicos reales anonimizados y se almacenan en HuggingFace Hub para su uso en fine-tuning de modelos de lenguaje.

El sistema utiliza una arquitectura **multi-agente** donde cada agente tiene un rol diferenciado, y el caso clínico se inyecta en cada turno como contexto RAG (Retrieval-Augmented Generation), garantizando que el modelo siempre tenga acceso a la información relevante del paciente.


---

## Formato de salida

Cada conversación se almacena en el siguiente formato (compatible con fine-tuning estándar):

```json
{
  "conversation_id": "part_00000_0001",
  "messages": [
    {
      "role": "system",
      "content": "Eres un asistente clínico... [CONTEXTO CLÍNICO] Caso clínico: ..."
    },
    {
      "role": "user",
      "content": "¿Cómo ha evolucionado el estado de ánimo del paciente desde...?"
    },
    {
      "role": "assistant",
      "content": "Gracias por compartir esa información. Según los datos disponibles..."
    }
  ]
}
```

El caso clínico viaja en el **system prompt** (no en el historial), simulando un RAG real: el modelo siempre tiene la información disponible como referencia sin que ocupe turnos de conversación.

---

## Configuración

### Parámetros del orquestador (`ConversationOrchestrator`)

| Parámetro | Descripción | Default |
|---|---|---|
| `agents` | Lista de agentes participantes | — |
| `hf_repo` | Repo destino en HuggingFace | — |
| `hf_source_repo` | Repo con los casos clínicos fuente | — |
| `examples_per_split` | Conversaciones por split | `100` |
| `strategy` | Estrategia de generación | `"multi-agent"` |
| `local_dir` | Directorio local de guardado | `"./saved_datasets"` |

### Parámetros del agente (`OpenAIAgent`)

| Parámetro | Descripción | Default |
|---|---|---|
| `model` | Modelo LLM a usar | `"gpt-4o-2024-08-06"` |
| `temperature` | Temperatura de sampleo | `0.7` |
| `max_tokens` | Tokens máximos por respuesta | `512` |
| `role` | Rol semántico del agente (`medico`, `asistente`) | — |
| `system_prompt` | Instrucciones base del agente | — |


---

## Dependencias principales

```
openai
datasets
huggingface_hub
pandas
tqdm
```

---

## Dataset generado

Los datos se publican automáticamente en HuggingFace Hub organizados en splits nombrados `part_00000`, `part_00001`, etc. Cada split contiene hasta `examples_per_split` conversaciones completas.

---

## Notas

- Los casos clínicos se truncan a 150 caracteres por campo para no superar el límite de contexto del modelo
- El sistema detecta automáticamente el siguiente split disponible en el repo destino para no sobreescribir datos existentes
- Cada conversación genera también un log detallado con los system prompts enviados en cada turno, útil para auditoría y debugging