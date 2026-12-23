"""Training references only. The decoder never imports these examples."""

RESOURCES = {
    "users": (
        "user|app user|application user|users|app users|user management",
        "email: EmailStr\n    active: bool = True",
        "email",
    ),
    "employees": (
        "employee|employees|staff|company employees",
        "email: EmailStr\n    department: str = Field(min_length=1, max_length=80)",
        "email",
    ),
    "customers": (
        "customers|customer|client|clients",
        "email: EmailStr\n    city: str = Field(min_length=1, max_length=80)",
        "email",
    ),
    "products": (
        "product|products|inventory|store products",
        "sku: str = Field(min_length=1, max_length=40)\n    price_cents: int = Field(ge=0)",
        "sku",
    ),
    "books": (
        "books|book|library books|library book",
        "isbn: str = Field(min_length=1, max_length=20)\n    author: str = Field(min_length=1, max_length=100)",
        "isbn",
    ),
    "tasks": ("tasks|todo|task|todos|to do list", "done: bool = False", "name"),
    "projects": (
        "project|projects|team projects",
        "description: str = Field(max_length=500)",
        "name",
    ),
}
API = """# Local demo only. Install fastapi, uvicorn and email-validator.
# Save as main.py and run python -m uvicorn main:app
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, EmailStr, Field

RESOURCE = "@resource"
DB = Path(__file__).with_name(RESOURCE + ".sqlite3")
app = FastAPI(title=RESOURCE.title() + " API")


class Input(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    @fields


class Record(Input):
    id: int


def unique_value(data: Input):
    return data.@key.casefold()


@contextmanager
def database():
    db = sqlite3.connect(DB)
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS records (id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT UNIQUE NOT NULL, body TEXT NOT NULL)")
            yield db
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, "Duplicate @key") from exc
    finally:
        db.close()


def read_record(row):
    if row is None:
        raise HTTPException(404, "Record not found")
    return Record(id=row[0], **Input.model_validate_json(row[1]).model_dump())


@app.post("/" + RESOURCE, status_code=201)
def create(data: Input) -> Record:
    with database() as db:
        cursor = db.execute("INSERT INTO records(label, body) VALUES (?, ?)",
                            (unique_value(data), data.model_dump_json()))
        return Record(id=cursor.lastrowid, **data.model_dump())


@app.get("/" + RESOURCE)
def list_records(offset: int = Query(0, ge=0), limit: int = Query(25, ge=1, le=100)) -> list[Record]:
    with database() as db:
        rows = db.execute("SELECT id, body FROM records ORDER BY id LIMIT ? OFFSET ?", (limit, offset))
        return [read_record(row) for row in rows]


@app.get("/" + RESOURCE + "/{record_id}")
def get(record_id: int) -> Record:
    with database() as db:
        row = db.execute("SELECT id, body FROM records WHERE id=?", (record_id,)).fetchone()
        return read_record(row)


@app.put("/" + RESOURCE + "/{record_id}")
def replace(record_id: int, data: Input) -> Record:
    with database() as db:
        cursor = db.execute("UPDATE records SET label=?, body=? WHERE id=?",
                            (unique_value(data), data.model_dump_json(), record_id))
        if not cursor.rowcount:
            raise HTTPException(404, "Record not found")
        return Record(id=record_id, **data.model_dump())


@app.delete("/" + RESOURCE + "/{record_id}", status_code=204)
def delete(record_id: int):
    with database() as db:
        if not db.execute("DELETE FROM records WHERE id=?", (record_id,)).rowcount:
            raise HTTPException(404, "Record not found")"""


def api(resource):
    _, fields, key = RESOURCES[resource]
    return API.replace("@resource", resource).replace("@fields", fields).replace("@key", key)
