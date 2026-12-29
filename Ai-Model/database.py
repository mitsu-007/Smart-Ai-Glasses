import sqlite3
import json
from pathlib import Path


# ============================================================
# DATABASE PATH
# ============================================================

# Always use the database located in the same folder
# as this Python file.
BASE_DIR = Path(__file__).resolve().parent

DB_NAME = BASE_DIR / "people.db"


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_connection():
    """
    Create a SQLite connection using the absolute database path.
    """

    return sqlite3.connect(str(DB_NAME))


# ============================================================
# CREATE DATABASE
# ============================================================

def create_database():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS people (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            relation TEXT,
            image_path TEXT NOT NULL,
            embedding TEXT NOT NULL,
            UNIQUE(name, image_path)
        )
    """)

    conn.commit()
    conn.close()


# ============================================================
# ADD PERSON
# ============================================================

def add_person(
    name,
    relation,
    image_path,
    embedding
):

    conn = get_connection()
    cursor = conn.cursor()

    # Convert path to an absolute path.
    image_path = str(
        Path(image_path).resolve()
    )

    embedding_json = json.dumps(
        embedding
    )

    cursor.execute("""
        SELECT id
        FROM people
        WHERE name = ?
        AND image_path = ?
    """, (
        name,
        image_path
    ))

    existing = cursor.fetchone()

    if existing:

        cursor.execute("""
            UPDATE people
            SET relation = ?,
                embedding = ?
            WHERE name = ?
            AND image_path = ?
        """, (
            relation,
            embedding_json,
            name,
            image_path
        ))

        print()
        print("==============================")
        print(" PHOTO EMBEDDING UPDATED")
        print("==============================")
        print("Name:", name)
        print("Relation:", relation)
        print("Image:", image_path)

    else:

        cursor.execute("""
            INSERT INTO people
            (
                name,
                relation,
                image_path,
                embedding
            )
            VALUES (?, ?, ?, ?)
        """, (
            name,
            relation,
            image_path,
            embedding_json
        ))

        print()
        print("==============================")
        print(" PHOTO EMBEDDING ADDED")
        print("==============================")
        print("Name:", name)
        print("Relation:", relation)
        print("Image:", image_path)

    conn.commit()
    conn.close()


# ============================================================
# GET ALL PEOPLE
# ============================================================

def get_all_people():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            name,
            relation,
            image_path,
            embedding
        FROM people
        ORDER BY name, id
    """)

    rows = cursor.fetchall()

    conn.close()

    people = []

    for row in rows:

        try:

            embedding = json.loads(
                row[4]
            )

        except Exception:

            embedding = []

        people.append({
            "id": row[0],
            "name": row[1],
            "relation": row[2],
            "image_path": row[3],
            "embedding": embedding
        })

    return people


# ============================================================
# GET PERSON BY NAME
# ============================================================

def get_person_by_name(name):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            name,
            relation,
            image_path,
            embedding
        FROM people
        WHERE name = ?
        ORDER BY id
        LIMIT 1
    """, (
        name,
    ))

    row = cursor.fetchone()

    conn.close()

    if row is None:

        return None

    try:

        embedding = json.loads(
            row[4]
        )

    except Exception:

        embedding = []

    return {
        "id": row[0],
        "name": row[1],
        "relation": row[2],
        "image_path": row[3],
        "embedding": embedding
    }


# ============================================================
# GET PERSON EMBEDDINGS
# ============================================================

def get_person_embeddings(name):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            name,
            relation,
            image_path,
            embedding
        FROM people
        WHERE name = ?
        ORDER BY id
    """, (
        name,
    ))

    rows = cursor.fetchall()

    conn.close()

    result = []

    for row in rows:

        try:

            embedding = json.loads(
                row[4]
            )

        except Exception:

            embedding = []

        result.append({
            "id": row[0],
            "name": row[1],
            "relation": row[2],
            "image_path": row[3],
            "embedding": embedding
        })

    return result


# ============================================================
# DELETE PERSON BY ID
# ============================================================

def delete_person(person_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT name, image_path
        FROM people
        WHERE id = ?
        """,
        (
            person_id,
        )
    )

    person = cursor.fetchone()

    if person is None:

        print("Record not found.")

        conn.close()

        return False

    cursor.execute(
        """
        DELETE FROM people
        WHERE id = ?
        """,
        (
            person_id,
        )
    )

    conn.commit()
    conn.close()

    print(
        f"{person[0]} - "
        f"{person[1]} deleted successfully."
    )

    return True


# ============================================================
# DELETE PERSON BY NAME
# ============================================================

def delete_person_by_name(name):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM people
        WHERE name = ?
        """,
        (
            name,
        )
    )

    count = cursor.fetchone()[0]

    if count == 0:

        print(
            f"{name} not found."
        )

        conn.close()

        return False

    cursor.execute(
        """
        DELETE FROM people
        WHERE name = ?
        """,
        (
            name,
        )
    )

    conn.commit()
    conn.close()

    print(
        f"{name}: "
        f"{count} embeddings deleted successfully."
    )

    return True


# ============================================================
# DELETE ALL PEOPLE
# ============================================================

def delete_all_people():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM people"
    )

    conn.commit()
    conn.close()

    print(
        "All people deleted."
    )


# ============================================================
# SHOW PEOPLE
# ============================================================

def show_people():

    people = get_all_people()

    print()
    print("==============================")
    print(" SAVED FACE EMBEDDINGS")
    print("==============================")

    print(
        "Database:",
        DB_NAME
    )

    if not people:

        print(
            "No people saved."
        )

        return

    counts = {}

    for person in people:

        name = person["name"]

        counts[name] = (
            counts.get(
                name,
                0
            )
            + 1
        )

    for name, count in counts.items():

        print()
        print(
            name,
            "->",
            count,
            "embeddings"
        )

    print()
    print(
        "Detailed records:"
    )

    print(
        "------------------------------"
    )

    for person in people:

        print(
            "ID:",
            person["id"],
            "| Name:",
            person["name"],
            "| Relation:",
            person["relation"],
            "| Image:",
            person["image_path"]
        )


# ============================================================
# CREATE DATABASE WHEN MODULE LOADS
# ============================================================

create_database()


# ============================================================
# DIRECT EXECUTION
# ============================================================

if __name__ == "__main__":

    show_people()
