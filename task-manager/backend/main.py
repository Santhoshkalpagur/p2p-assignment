from fastapi import FastAPI, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session
from database import SessionLocal, Base, engine
import models

app= FastAPI()

Base.metadata.create_all(bind=engine)

# Get a database session for each request
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

class TaskCreate(BaseModel):
    title: str
    completed: bool = False

@app.get("/hello")
def home():
    return {"message": "Task Manager API is running"}

# @app.get("/tasks/{task_id}")
# def get_task(task_id: int):
#     return {"task_id": task_id}

@app.post("/tasks")
def create_task(task: TaskCreate, db: Session = Depends(get_db)):
        new_task = models.Task(
            title=task.title,
            completed=task.completed
        )

        db.add(new_task)
        db.commit()
        db.refresh(new_task)

        return {  
        "id": new_task.id,
        "title": new_task.title,
        "completed": new_task.completed
        }