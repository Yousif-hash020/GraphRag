
from google.genai import types

from github_graphrag.config import get_settings
from github_graphrag.clients.gemini import get_gemini_client


def main():

    settings = get_settings()
    client = get_gemini_client()

    # --------------------------------
    # TEST 1: GEMINI TEXT GENERATION
    # --------------------------------

    print("\nTesting Gemini generation...")

    interaction = client.interactions.create(
        model=settings.gemini_generation_model,
        input="Reply with exactly: Gemini connection successful."
    )

    print("Generation response:")
    print(interaction.output_text)

    # --------------------------------
    # TEST 2: GEMINI EMBEDDINGS
    # --------------------------------

    print("\nTesting Gemini embeddings...")

    code_sample = """
    title: math_utils.py |
    text: def add(a, b):
        return a + b
    """

    result = client.models.embed_content(
        model=settings.gemini_embedding_model,
        contents=code_sample,
        config=types.EmbedContentConfig(
            output_dimensionality=settings.embedding_dimension
        )
    )

    if not result.embeddings:
        raise RuntimeError("No embeddings returned!")

    embedding = result.embeddings[0].values

    print("Embedding generated successfully!")
    print("Vector dimensions:", len(embedding))

    if len(embedding) != settings.embedding_dimension:
        raise RuntimeError("Unexpected embedding dimensions!")

    print("\nAll Gemini tests passed!")


if __name__ == "__main__":
    main()
