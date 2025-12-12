from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime

# Romero Martín Alejandro - 41815210

# para ejecutar: uvicorn main:app --reload

app = FastAPI(title="Gestor de Tareas - FastAPI")
# BBDD en memoria 
Task_DB= [
    {
        "id": 1,
        "title": "Configurar Entorno de Desarrollo",
        "description": "Instalar Python, FastAPI, Uvicorn y configurar el IDE.",
        "completed": False,
        "priority": 5,
        "due_date": "2025-12-15T10:00:00Z",
        "category": "Trabajo",
        "subtasks": [
            {"id": 101, "title": "Instalar dependencias con pip", "completed": True},
            {"id": 102, "title": "Crear proyecto base de FastAPI", "completed": False}
        ]
    },
    {
        "id": 2,
        "title": "Preparar Cena Familiar",
        "description": "Comprar ingredientes y cocinar lasaña para la reunión del domingo.",
        "completed": True,
        "priority": 3,
        "due_date": "2025-12-14T18:30:00Z",
        "category": "Personal",
        "subtasks": [
            {"id": 201, "title": "Ir al supermercado", "completed": True},
            {"id": 202, "title": "Cocinar el plato principal", "completed": True},
            {"id": 203, "title": "Poner la mesa", "completed": True}
        ]
    },
    {
        "id": 3,
        "title": "Revisión Mensual de Presupuesto",
        "description": "Analizar gastos de noviembre y planificar ahorros para diciembre.",
        "completed": False,
        "priority": 4,
        "due_date": "2025-12-20T09:00:00Z",
        "category": "Finanzas",
        "subtasks": []
    },
    {
        "id": 4,
        "title": "Llamar al Dentista",
        "description": "Agendar una cita para la revisión semestral.",
        "completed": False,
        "priority": 2,
        "due_date": None,
        "category": "Salud",
        "subtasks": [
            {"id": 401, "title": "Buscar el teléfono de la clínica", "completed": True},
            {"id": 402, "title": "Confirmar horario", "completed": False}
        ]
    },
    {
        "id": 5,
        "title": "Leer Artículo sobre Async/Await",
        "description": "Estudiar el uso de async/await en Python moderno para optimización de I/O.",
        "completed": True,
        "priority": 1,
        "due_date": "2025-12-12T23:59:59Z",
        "category": "Estudio",
        "subtasks": []
    }
]

# Modelo de datos para una publicación
class SubTask(BaseModel): # ponerle de nombre Subtask
    id: int
    title: str
    completed: bool = False


class Task(BaseModel):
    id: int
    title: str = Field(..., example="Organizar un cumpleaños")
    description: str = Field(..., example="Organizar la fiesta de cumpleaños de Ana")
    completed: bool = False
    priority: Optional[int] = Field(None, ge=1, le=5, description="prioridad entre 1 y 5") # prioridad entre 1 y 5
    due_date: Optional[datetime] = None # datetime.now() 
    category: Optional[str] = None
    subtasks: Optional[List[SubTask]] = Field(default_factory=list)

# endpoint para crear una nueva publicación

# modelo de prueba para que funcione
@app.get("/")
def read_root():
    return {"message": "Bienvenido al Gestor de Tareas"}

# endpoint para obtener todas las Task_DB
@app.get("/tareas", response_model=List[Task])
def get_tareas():
    return Task_DB

# endpoint para obtener una publicación por su ID
@app.get("/tareas/{tarea_id}", response_model=Task)
def get_tarea(tarea_id: int):
    for tarea in Task_DB:
        if tarea['id'] == tarea_id:
            return tarea
    raise HTTPException(status_code=404, detail=f"Tarea con ID {tarea_id} no encontrada")

# endpoint para crear una nueva publicación y verificar que ya existe una tarea con el mismo ID
@app.post("/tareas", response_model=Task, status_code=201)
def create_tarea(tarea: Task):
    if Task_DB:
        new_id = max(t["id"] for t in Task_DB) + 1
    else:
        new_id = 1

    tarea_dict = tarea.model_dump()
    tarea_dict["id"] = new_id  # asignamos el nuevo ID generado

    Task_DB.append(tarea_dict)
    return tarea_dict

# endpoint para actualizar una publicación existente
@app.put("/tareas/{tarea_id}", response_model=Task)
def update_tarea(tarea_id: int, tarea: Task):
    for index, existing_tarea in enumerate(Task_DB):
        if existing_tarea['id'] == tarea_id:
            tarea.id = tarea_id
            Task_DB[index] = tarea.model_dump() 
            return tarea
    raise HTTPException(status_code=404, detail=f"Tarea con ID {tarea_id} no encontrada")

# endpoint para eliminar una publicación
@app.delete("/tareas/{tarea_id}", status_code=204)
def delete_tarea(tarea_id: int):
    for index, existing_tarea in enumerate(Task_DB):
        if existing_tarea['id'] == tarea_id:
            del Task_DB[index]
            return {}
    raise HTTPException(status_code=404, detail=f"Tarea con ID {tarea_id} no encontrada")


# Ejecutar la aplicación en entorno de desarrollo funciona corriendo python main.py
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)