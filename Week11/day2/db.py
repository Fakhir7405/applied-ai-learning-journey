import sqlite3


DATABASE_NAME = "agent_data.db"


def initialize_database():
    connection = sqlite3.connect(DATABASE_NAME)

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS knowledge (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT NOT NULL,
            information TEXT NOT NULL
        )
    """)

    cursor.execute(
        "SELECT COUNT(*) FROM knowledge"
    )

    count = cursor.fetchone()[0]

    if count == 0:

        data = [

            (
                "Python",
                "Python is a high-level programming language widely used for AI, automation, and data science."
            ),

            (
                "React",
                "React is a JavaScript library commonly used to build component-based user interfaces."
            ),

            (
                "Machine Learning",
                "Machine learning enables systems to learn patterns from data and make predictions."
            ),

            (
                "RAG",
                "Retrieval-Augmented Generation combines information retrieval with language-model generation."
            ),

            (
                "AI Agents",
                "AI agents use language models, tools, memory, and iterative decision loops to accomplish tasks."
            )

        ]

        cursor.executemany(
            """
            INSERT INTO knowledge
            (topic, information)
            VALUES (?, ?)
            """,
            data
        )

    connection.commit()

    connection.close()


def search_database(query):

    connection = sqlite3.connect(
        DATABASE_NAME
    )

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT topic, information
        FROM knowledge
        WHERE topic LIKE ?
        OR information LIKE ?
        """,
        (
            f"%{query}%",
            f"%{query}%"
        )
    )

    results = cursor.fetchall()

    connection.close()

    if not results:

        return "No matching information found."

    output = []

    for topic, information in results:

        output.append(
            f"{topic}: {information}"
        )

    return "\n".join(output)